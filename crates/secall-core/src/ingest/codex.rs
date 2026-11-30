use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use serde::Deserialize;

use super::types::{Action, AgentKind, Launch, Role, Session, Turn};
use super::{truncate_str, SessionParser, TOOL_OUTPUT_MAX_CHARS};

pub struct CodexParser;

/// A rollout with nothing to index yet. Ingest records its fingerprint and
/// skips it until the file or this parser changes.
#[derive(Debug, thiserror::Error)]
pub enum DeferredRollout {
    #[error("incomplete Codex review: event records preserved, no response items yet")]
    IncompleteReview,
    #[error("empty Codex rollout: no conversation records")]
    Empty,
}

impl DeferredRollout {
    pub fn reason(&self) -> &'static str {
        match self {
            Self::IncompleteReview => "incomplete_codex_review",
            Self::Empty => "empty_codex_rollout",
        }
    }
}

/// Content-derived revision invalidates receipts whenever this parser changes.
pub fn parser_revision() -> &'static str {
    use sha2::{Digest, Sha256};
    static REVISION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    REVISION.get_or_init(|| format!("{:x}", Sha256::digest(include_bytes!("codex.rs"))))
}

impl SessionParser for CodexParser {
    fn can_parse(&self, path: &Path) -> bool {
        let path_str = path.to_string_lossy();
        (path_str.contains("/.codex/sessions/") || path_str.contains("\\.codex\\sessions\\"))
            && path.extension().map(|e| e == "jsonl").unwrap_or(false)
    }

    fn parse(&self, path: &Path) -> crate::error::Result<Session> {
        parse_codex_jsonl(path).map_err(|e| crate::error::SecallError::Parse {
            path: path.to_string_lossy().into_owned(),
            source: e,
        })
    }

    fn agent_kind(&self) -> AgentKind {
        AgentKind::Codex
    }
}

/// 최상위 JSONL 라인 — type + payload
#[derive(Deserialize)]
struct JsonlLine {
    #[serde(rename = "type")]
    line_type: String,
    #[serde(default)]
    payload: serde_json::Value,
    #[serde(default)]
    timestamp: Option<String>,
}

/// session_meta payload
#[derive(Deserialize)]
struct SessionMeta {
    id: String,
    #[serde(default)]
    timestamp: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[allow(dead_code)]
    #[serde(default)]
    model_provider: Option<String>,
    /// How Codex started the session: `cli`, `vscode`, `exec`, or a
    /// `{"subagent": …}` object.
    #[serde(default)]
    source: serde_json::Value,
    /// The client that started the session, such as `codex-tui`, or the name
    /// an app-server client gave itself.
    #[serde(default)]
    originator: Option<String>,
}

impl SessionMeta {
    fn launch(&self) -> Launch {
        Launch {
            source: source_label(&self.source),
            client: self
                .originator
                .as_deref()
                .map(str::trim)
                .filter(|client| !client.is_empty())
                .map(str::to_string),
        }
    }
}

/// `source` as one string. Codex writes a variant as its name, or as a
/// one-key object holding the variant's payload, so `{"subagent":
/// {"thread_spawn": {…}}}` reads `subagent:thread_spawn` and `{"subagent":
/// {"other": "guardian"}}` reads `subagent:other:guardian`. A payload of
/// several fields ends the name.
fn source_label(source: &serde_json::Value) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    let mut current = source;
    loop {
        match current {
            serde_json::Value::String(name) if !name.trim().is_empty() => {
                parts.push(name.trim());
                break;
            }
            serde_json::Value::Object(variant) if variant.len() == 1 => {
                let Some((name, payload)) = variant.iter().next() else {
                    break;
                };
                parts.push(name);
                current = payload;
            }
            _ => break,
        }
    }
    (!parts.is_empty()).then(|| parts.join(":"))
}

/// response_item payload (untagged — type 필드로 수동 분기)
#[derive(Deserialize)]
struct ResponsePayload {
    #[serde(rename = "type")]
    item_type: String,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    arguments: serde_json::Value,
    /// Free-form input of a `custom_tool_call`, such as the script an `exec` call runs.
    #[serde(default)]
    input: serde_json::Value,
    #[serde(default)]
    output: serde_json::Value,
}

pub fn parse_codex_jsonl(path: &Path) -> Result<Session> {
    let file_ids = rollout_file_ids(path);
    // Extract session ID from filename: rollout-<uuid>.jsonl → uuid
    let session_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.strip_prefix("rollout-").unwrap_or(s).to_string())
        .ok_or_else(|| anyhow!("invalid codex session filename: {}", path.display()))?;

    let file = std::fs::File::open(path)?;
    let file_mtime = file
        .metadata()
        .and_then(|m| m.modified())
        .ok()
        .and_then(|st| {
            let duration = st.duration_since(std::time::UNIX_EPOCH).ok()?;
            DateTime::from_timestamp(duration.as_secs() as i64, duration.subsec_nanos())
        });
    let reader = std::io::BufReader::new(file);

    let mut turns: Vec<Turn> = Vec::new();
    let mut pending_calls: HashMap<String, (usize, usize)> = HashMap::new();
    let mut turn_idx: u32 = 0;
    // Max wrapper timestamp across ALL records (messages + tool calls/outputs) —
    // the session's last activity, used for end_time. Tracking only message turns
    // would understate it whenever the rollout ends on a tool call/output.
    let mut last_ts: Option<DateTime<Utc>> = None;

    // session_meta에서 추출
    let mut meta_id: Option<String> = None;
    let mut meta_timestamp: Option<DateTime<Utc>> = None;
    let mut meta_cwd: Option<String> = None;
    let mut meta_launch = Launch::default();
    let mut review_started = false;
    let mut review_events_only = true;
    let mut conversation_free = true;

    for line_result in reader.lines() {
        let line = line_result?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let jl: JsonlLine = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => {
                review_events_only = false;
                conversation_free = false;
                continue;
            }
        };
        conversation_free = conversation_free && is_conversation_free(&jl.line_type, &jl.payload);

        // Fold every record's wrapper timestamp into the last-activity high-water
        // mark, regardless of record type (message / function_call / output).
        let wrapper_ts = jl
            .timestamp
            .as_deref()
            .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
            .map(|dt| dt.with_timezone(&Utc));
        if let Some(ts) = wrapper_ts {
            last_ts = Some(last_ts.map_or(ts, |cur| cur.max(ts)));
        }

        match jl.line_type.as_str() {
            "session_meta" => {
                if let Ok(meta) = serde_json::from_value::<SessionMeta>(jl.payload) {
                    // A fork can carry its parent's metadata later in the copied
                    // history. Only the opening header owns this rollout.
                    if meta_id.is_some() {
                        continue;
                    }
                    check_header_identity(&meta.id, file_ids, path)?;
                    meta_launch = meta.launch();
                    meta_id = Some(meta.id);
                    meta_cwd = meta.cwd;
                    meta_timestamp = meta
                        .timestamp
                        .and_then(|t| DateTime::parse_from_rfc3339(&t).ok())
                        .map(|dt| dt.with_timezone(&Utc));
                } else {
                    review_events_only = false;
                    conversation_free = false;
                }
            }
            "response_item" => {
                review_events_only = false;
                let rp: ResponsePayload = match serde_json::from_value(jl.payload) {
                    Ok(v) => v,
                    Err(_) => continue,
                };

                match rp.item_type.as_str() {
                    "message" => {
                        let role_str = rp.role.as_deref().unwrap_or("");
                        // developer = 시스템 프롬프트 → skip
                        if role_str == "developer" {
                            continue;
                        }

                        let role = match role_str {
                            "user" => Role::User,
                            "assistant" => Role::Assistant,
                            _ => continue,
                        };

                        let content = extract_content(&rp.content);
                        if role == Role::User && content.is_empty() {
                            continue;
                        }

                        // Codex injects the repo's AGENTS.md as the first *user*
                        // message (not a developer/system turn), so it lands as
                        // turn 1 and shadows the real task for every consumer
                        // keyed on the first user turn — classification, session
                        // summary, recall first-content. Skip it like the
                        // developer turn: it's injected environment context, not
                        // a user utterance. Brittle to codex renaming the header,
                        // but benign — falls back to prior behaviour.
                        if role == Role::User
                            && content
                                .trim_start()
                                .starts_with(super::AGENTS_MD_TURN_PREFIX)
                        {
                            continue;
                        }

                        // Every message opens its own turn, including assistant
                        // text that follows a turn opened by a tool call. Folding
                        // the text into that turn would leave the turn count
                        // unchanged, and re-ingest treats an unchanged count as
                        // nothing new: a response's final answer would never be
                        // indexed or rendered.
                        turns.push(Turn {
                            index: turn_idx,
                            role,
                            timestamp: wrapper_ts,
                            content,
                            actions: Vec::new(),
                            tokens: None,
                            thinking: None,
                            is_sidechain: false,
                        });
                        turn_idx += 1;
                    }
                    // `function_call` carries JSON `arguments`; `custom_tool_call`
                    // (`exec`, `apply_patch`) carries free-form `input`.
                    "function_call" | "custom_tool_call" => {
                        let input = if rp.item_type == "custom_tool_call" {
                            rp.input
                        } else {
                            rp.arguments
                        };
                        let call_id = rp.call_id.unwrap_or_default();
                        let turn_pos = assistant_turn(&mut turns, &mut turn_idx, wrapper_ts);
                        let actions = &mut turns[turn_pos].actions;
                        let action_idx = actions.len();
                        actions.push(Action::ToolUse {
                            name: rp.name.unwrap_or_else(|| "unknown".to_string()),
                            input_summary: drop_patch_bodies(value_to_string(input)),
                            output_summary: String::new(),
                            tool_use_id: Some(call_id.clone()),
                        });
                        if !call_id.is_empty() {
                            pending_calls.insert(call_id, (turn_pos, action_idx));
                        }
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        let call_id = rp.call_id.unwrap_or_default();
                        if let Some((turn_pos, action_idx)) = pending_calls.remove(&call_id) {
                            if let Some(Action::ToolUse { output_summary, .. }) = turns
                                .get_mut(turn_pos)
                                .and_then(|turn| turn.actions.get_mut(action_idx))
                            {
                                *output_summary = truncate_str(
                                    &tool_output_text(rp.output),
                                    TOOL_OUTPUT_MAX_CHARS,
                                );
                            }
                        }
                    }
                    // "reasoning" 등 → skip
                    _ => {}
                }
            }
            "event_msg" => match jl.payload.get("type").and_then(|v| v.as_str()) {
                Some("entered_review_mode") => review_started = true,
                Some("task_started" | "user_message" | "mcp_tool_call_end") => {}
                // Older CLIs record the review request as completed items.
                Some("item_completed") => {
                    match jl.payload.pointer("/item/type").and_then(|v| v.as_str()) {
                        Some("EnteredReviewMode") => review_started = true,
                        Some("UserMessage") => {}
                        _ => review_events_only = false,
                    }
                }
                // A task that ended without an answer.
                Some("task_complete")
                    if jl.payload["last_agent_message"].is_null()
                        || jl.payload["last_agent_message"] == "" => {}
                _ => review_events_only = false,
            },
            // Unknown records may contain an answer we cannot parse. Do not
            // classify them as a safely deferred, incomplete review.
            _ => review_events_only = false,
        }
    }

    if turns.is_empty() {
        if review_started && review_events_only && meta_id.is_some() {
            return Err(DeferredRollout::IncompleteReview.into());
        }
        if conversation_free {
            return Err(DeferredRollout::Empty.into());
        }
        return Err(anyhow!(
            "codex session has no parseable turns: {}",
            path.display()
        ));
    }

    let final_id = indexed_session_id(file_ids, meta_id).unwrap_or(session_id);

    // cwd에서 프로젝트명 추출: "/Users/d9ng/proj/seCall" → "seCall"
    let project = meta_cwd
        .as_deref()
        .and_then(|p| Path::new(p).file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_string());

    // start_time 우선순위: session_meta.timestamp > file mtime > Utc::now()
    let start_time = meta_timestamp.or(file_mtime).unwrap_or_else(Utc::now);
    // end_time = last-activity timestamp (mirrors the claude parser). Leaving this
    // None made every codex session look perpetually "open", which silently
    // excluded them from downstream settle-gated consumers.
    let end_time = last_ts;

    Ok(Session {
        id: final_id,
        agent: AgentKind::Codex,
        model: None,
        project,
        cwd: meta_cwd.map(|s| s.into()),
        git_branch: None,
        host: Some(gethostname::gethostname().to_string_lossy().to_string()),
        start_time,
        end_time,
        turns,
        total_tokens: Default::default(),
        session_type: "interactive".to_string(),
        archived: false,
        archived_at: None,
        launch: meta_launch,
    })
}

/// Whether a record holds no conversation, so that a rollout without turns made
/// only of such records is empty rather than unparsed. Anything unrecognized
/// counts as conversation: an error keeps it visible until the parser learns it.
fn is_conversation_free(line_type: &str, payload: &serde_json::Value) -> bool {
    let kind = payload.get("type").and_then(|v| v.as_str());
    match (line_type, kind) {
        // The parser clears this when a header fails to deserialize.
        ("session_meta", _) => true,
        ("response_item", Some("message")) => match payload.get("role").and_then(|v| v.as_str()) {
            Some("developer") => true,
            Some("user") => is_blank_or_injected(&payload["content"]),
            _ => false,
        },
        // Compacted context is stored encrypted.
        ("response_item", Some("compaction" | "compaction_summary")) => true,
        ("event_msg", Some("thread_settings_applied" | "task_started" | "turn_aborted")) => true,
        // A voice chat opened and closed without a transcript.
        ("realtime_item", Some("realtime_session_started" | "realtime_session_closed")) => true,
        _ => false,
    }
}

/// Whether the parser drops this user message for holding no words of its own:
/// blank text, or the AGENTS.md context Codex injects. An image or an unknown
/// content part is conversation the parser cannot read yet.
fn is_blank_or_injected(content: &serde_json::Value) -> bool {
    let blank_text = |part: &serde_json::Value| {
        matches!(
            part.get("type").and_then(|t| t.as_str()),
            Some("input_text" | "output_text")
        ) && part["text"] == ""
    };
    let blank = match content {
        serde_json::Value::Null => true,
        serde_json::Value::String(text) => text.is_empty(),
        serde_json::Value::Array(parts) => parts.iter().all(blank_text),
        _ => false,
    };
    blank
        || extract_content(content)
            .trim_start()
            .starts_with(super::AGENTS_MD_TURN_PREFIX)
}

/// IDs encoded in a Codex rollout filename.
///
/// An ordinary rollout is `rollout-[TIMESTAMP-]THREAD.jsonl`, and its thread
/// and rollout share one ID. `thread/revert` keeps the thread ID and writes a
/// replacement `rollout-TIMESTAMP-THREAD_ROLLOUT.jsonl`, which references the
/// retained prefix in the older rollout instead of copying it and holds only
/// the turns written after the revert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RolloutFileIds {
    /// The thread named by the rollout's opening `session_meta` header.
    pub thread_id: uuid::Uuid,
    /// The session this file is indexed as.
    pub rollout_id: uuid::Uuid,
}

impl RolloutFileIds {
    fn is_revert(self) -> bool {
        self.thread_id != self.rollout_id
    }
}

/// Other names (copied exports, custom homes) continue to use the opening
/// metadata. The parser rejects a rollout whose header names another thread,
/// so a parsed rollout is always the session its rollout ID names.
pub fn rollout_file_ids(path: &Path) -> Option<RolloutFileIds> {
    let name = path.file_stem()?.to_str()?.strip_prefix("rollout-")?;
    let split = name.len().checked_sub(36)?;
    let rollout_id = uuid::Uuid::parse_str(name.get(split..)?).ok()?;
    let thread_id = name
        .get(..split)
        .and_then(|head| head.strip_suffix('_'))
        .and_then(|head| head.get(head.len().checked_sub(36)?..))
        .and_then(|id| uuid::Uuid::parse_str(id).ok())
        .unwrap_or(rollout_id);
    Some(RolloutFileIds {
        thread_id,
        rollout_id,
    })
}

/// Refuse an opening header whose session ID is empty or names another thread
/// than the rollout's filename.
fn check_header_identity(
    header_id: &str,
    file_ids: Option<RolloutFileIds>,
    path: &Path,
) -> Result<()> {
    if header_id.trim().is_empty() {
        return Err(anyhow!("empty Codex session identity: {}", path.display()));
    }
    if let Some(ids) = file_ids {
        if uuid::Uuid::parse_str(header_id).ok() != Some(ids.thread_id) {
            return Err(anyhow!(
                "Codex rollout identity conflict: filename={}, header={}",
                ids.thread_id,
                header_id
            ));
        }
    }
    Ok(())
}

/// The session a rollout is indexed as, given the ID its header names.
///
/// A reverted thread's replacement rollout carries the thread's header ID,
/// but its turns are not the original rollout's: indexing it under the
/// header ID would overwrite that session.
fn indexed_session_id(
    file_ids: Option<RolloutFileIds>,
    header_id: Option<String>,
) -> Option<String> {
    match file_ids {
        Some(ids) if ids.is_revert() => Some(ids.rollout_id.to_string()),
        _ => header_id.or_else(|| file_ids.map(|ids| ids.rollout_id.to_string())),
    }
}

/// The session a rollout is indexed as and how it was launched, read from the
/// opening `session_meta` header alone. `None` when the rollout does not open
/// with a header the parser would accept.
pub fn read_rollout_launch(path: &Path) -> Result<Option<(String, Launch)>> {
    let file = std::fs::File::open(path)?;
    let mut lines = std::io::BufReader::new(file).lines();
    let first = loop {
        match lines.next() {
            Some(line) => {
                let line = line?;
                if !line.trim().is_empty() {
                    break line;
                }
            }
            None => return Ok(None),
        }
    };
    let Ok(record) = serde_json::from_str::<JsonlLine>(first.trim()) else {
        return Ok(None);
    };
    if record.line_type != "session_meta" {
        return Ok(None);
    }
    let Ok(meta) = serde_json::from_value::<SessionMeta>(record.payload) else {
        return Ok(None);
    };
    let file_ids = rollout_file_ids(path);
    if check_header_identity(&meta.id, file_ids, path).is_err() {
        return Ok(None);
    }
    let launch = meta.launch();
    Ok(indexed_session_id(file_ids, Some(meta.id)).map(|id| (id, launch)))
}

/// Position of the assistant turn a tool call belongs to. Codex can call a tool
/// before any assistant text, when the last turn is still the user's; attaching
/// the call there would credit the user with it.
fn assistant_turn(turns: &mut Vec<Turn>, turn_idx: &mut u32, ts: Option<DateTime<Utc>>) -> usize {
    if turns.last().map(|turn| turn.role) != Some(Role::Assistant) {
        turns.push(Turn {
            index: *turn_idx,
            role: Role::Assistant,
            timestamp: ts,
            content: String::new(),
            actions: Vec::new(),
            tokens: None,
            thinking: None,
            is_sidechain: false,
        });
        *turn_idx += 1;
    }
    turns.len() - 1
}

/// Tool output is a string or a list of typed content parts. A part list keeps
/// only its text parts; image parts would store base64 data.
fn tool_output_text(output: serde_json::Value) -> String {
    let content_parts = output
        .as_array()
        .is_some_and(|items| items.iter().all(|item| item.get("type").is_some()));
    if content_parts {
        extract_content(&output)
    } else {
        value_to_string(output)
    }
}

const PATCH_BEGIN: &str = "*** Begin Patch";
const PATCH_END: &str = "*** End Patch";
const PATCH_FILE_HEADERS: [&str; 4] = [
    "*** Add File: ",
    "*** Update File: ",
    "*** Delete File: ",
    "*** Move to: ",
];

/// `input` with each `apply_patch` envelope reduced to its file header lines,
/// as Claude Code's Edit and Write keep only the path: code a patch writes is
/// not indexed. An envelope may sit anywhere in the input, such as a string
/// literal in a code-mode `exec` script, where its line breaks can be `\n`
/// escapes. It counts only when a line break follows `*** Begin Patch`, the
/// next line is a file header, and a later line is `*** End Patch`, with no
/// `*** Begin Patch` line between. When a quote opens the literal right before
/// `*** Begin Patch`, the envelope must also end before that literal closes.
/// So a mention of the markers, a patch quoted inside a patched file, or a
/// patch built by concatenating literals is left alone.
fn drop_patch_bodies(input: String) -> String {
    if !input.contains(PATCH_BEGIN) {
        return input;
    }
    let mut out = String::new();
    let mut rest = input.as_str();
    let mut from = 0;
    while let Some(found) = rest[from..].find(PATCH_BEGIN) {
        let begin = from + found;
        let body_at = begin + PATCH_BEGIN.len();
        let quote = rest[..begin]
            .chars()
            .next_back()
            .filter(|c| matches!(c, '"' | '\'' | '`'));
        let Some((headers, len)) = patch_envelope(&rest[body_at..], quote) else {
            from = body_at;
            continue;
        };
        out.push_str(&rest[..body_at]);
        for header in headers {
            out.push('\n');
            out.push_str(header);
        }
        out.push('\n');
        out.push_str(PATCH_END);
        rest = &rest[body_at + len..];
        from = 0;
    }
    out.push_str(rest);
    out
}

/// For the text right after a `*** Begin Patch`: the envelope's file headers
/// and its length through `*** End Patch`, or `None` when it is no envelope.
/// The break that opens the text decides whether the envelope's breaks are
/// real or `\n` escapes. `quote` is the quote of the literal the envelope
/// opens, if any; a line where it closes ends the search.
fn patch_envelope(body: &str, quote: Option<char>) -> Option<(Vec<&str>, usize)> {
    let escaped = if body.starts_with('\n') || body.starts_with("\r\n") {
        false
    } else if body.starts_with("\\n") || body.starts_with("\\r\\n") {
        true
    } else {
        return None;
    };
    let mut headers = Vec::new();
    for (i, (line_at, line)) in patch_lines(body, escaped).enumerate() {
        if i > 0 && line.starts_with(PATCH_END) {
            return Some((headers, line_at + PATCH_END.len()));
        }
        let closes =
            quote.is_some_and(|q| line.match_indices(q).any(|(at, _)| !is_escaped(line, at)));
        if closes || line.starts_with(PATCH_BEGIN) {
            return None;
        }
        if is_patch_file_header(line) {
            headers.push(line);
        } else if i == 0 {
            return None;
        }
    }
    None
}

/// Each line of `text` that follows a line break, with where it starts.
/// Breaks are real, or `\n` escapes when `escaped`, and take a `\r` right
/// before them along; an escape whose backslash is itself escaped is none.
fn patch_lines(text: &str, escaped: bool) -> impl Iterator<Item = (usize, &str)> {
    let (newline, carriage) = if escaped {
        ("\\n", "\\r")
    } else {
        ("\n", "\r")
    };
    let mut breaks = text
        .match_indices(newline)
        .map(|(at, _)| at)
        .filter(move |&at| !escaped || !is_escaped(text, at))
        .map(move |at| {
            let carried = text[..at].ends_with(carriage)
                && !(escaped && is_escaped(text, at - carriage.len()));
            let start = if carried { at - carriage.len() } else { at };
            (start, at + newline.len())
        })
        .peekable();
    std::iter::from_fn(move || {
        let (_, line_at) = breaks.next()?;
        let line_end = breaks.peek().map_or(text.len(), |&(next, _)| next);
        Some((line_at, &text[line_at..line_end]))
    })
}

/// Whether the char at `at` is escaped: an odd run of backslashes precedes it.
fn is_escaped(text: &str, at: usize) -> bool {
    text[..at].bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1
}

fn is_patch_file_header(line: &str) -> bool {
    PATCH_FILE_HEADERS.iter().any(|h| line.starts_with(h))
}

/// Convert a serde_json::Value to String — strings pass through, others serialize to JSON.
fn value_to_string(v: serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s,
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Extract plain text from Codex message content (string or parts array)
fn extract_content(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|v| {
                let t = v.get("type").and_then(|t| t.as_str())?;
                // input_text (user), output_text (assistant) 모두 처리
                if t == "input_text" || t == "output_text" {
                    v.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::Builder;

    fn make_codex_file(lines: &[&str]) -> tempfile::NamedTempFile {
        let mut f = Builder::new()
            .prefix("rollout-test-uuid-")
            .suffix(".jsonl")
            .tempfile()
            .unwrap();
        for line in lines {
            writeln!(f, "{line}").unwrap();
        }
        f
    }

    #[test]
    fn test_codex_parse_basic() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"test-uuid","timestamp":"2026-04-05T10:00:00Z","cwd":"/Users/test/proj/myapp"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"검색 기능 구현해줘"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"구현하겠습니다"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        assert_eq!(session.turns.len(), 2);
        assert_eq!(session.turns[0].role, Role::User);
        assert_eq!(session.turns[1].role, Role::Assistant);
        assert!(session.turns[0].content.contains("검색"));
        assert_eq!(session.agent, AgentKind::Codex);
        // end_time = latest turn timestamp (previously always None, which made
        // codex sessions look perpetually open to settle-gated consumers).
        assert_eq!(
            session.end_time.expect("end_time set").to_rfc3339(),
            "2026-04-05T10:00:02+00:00"
        );
    }

    #[test]
    fn test_codex_skips_agents_md_injection_turn() {
        // Codex sends the repo AGENTS.md as the first user message and the real
        // task as the second. The injection turn must be dropped so the first
        // user turn is the task (what classification / summary / recall key on).
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"test-uuid","timestamp":"2026-04-05T10:00:00Z","cwd":"/proj"}}"#,
            r##"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"# AGENTS.md instructions for /proj\n<INSTRUCTIONS>repo conventions</INSTRUCTIONS>"}]}}"##,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Review the code changes against the base branch 'main'."}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:03Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        let first_user = session
            .turns
            .iter()
            .find(|t| t.role == Role::User)
            .expect("a user turn");
        assert!(
            first_user.content.starts_with("Review the code changes"),
            "first user turn should be the task, got: {:?}",
            &first_user.content[..first_user.content.len().min(40)]
        );
        assert!(
            !session
                .turns
                .iter()
                .any(|t| t.content.starts_with("# AGENTS.md")),
            "AGENTS.md injection turn must be dropped"
        );
    }

    #[test]
    fn test_codex_function_call_matching() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"test-uuid"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"ls 실행"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"실행합니다"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:03Z","type":"response_item","payload":{"type":"function_call","name":"shell","call_id":"call-1","arguments":"{\"command\":\"ls\"}"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:04Z","type":"response_item","payload":{"type":"function_call_output","call_id":"call-1","output":"file1.rs\nfile2.rs"}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        let assistant = session
            .turns
            .iter()
            .find(|t| t.role == Role::Assistant)
            .unwrap();
        assert_eq!(assistant.actions.len(), 1);
        match &assistant.actions[0] {
            Action::ToolUse {
                name,
                output_summary,
                ..
            } => {
                assert_eq!(name, "shell");
                assert!(output_summary.contains("file1.rs"));
            }
            _ => panic!("expected ToolUse"),
        }
        // end_time tracks the last activity across ALL records — here the tool
        // output at 10:00:04, not the preceding assistant message at 10:00:02.
        assert_eq!(
            session.end_time.expect("end_time set").to_rfc3339(),
            "2026-04-05T10:00:04+00:00"
        );
    }

    #[test]
    fn test_codex_detect_path() {
        let parser = CodexParser;
        let p = Path::new("/Users/user/.codex/sessions/2026/04/06/rollout-abc.jsonl");
        assert!(parser.can_parse(p));
        let p2 = Path::new("/Users/user/.claude/projects/proj/session.jsonl");
        assert!(!parser.can_parse(p2));
        // non-jsonl extension should not match
        let p3 = Path::new("/Users/user/.codex/sessions/2026/04/06/rollout-abc.json");
        assert!(!parser.can_parse(p3));
    }

    fn deferral(lines: &[&str]) -> Option<&'static str> {
        let f = make_codex_file(lines);
        let err = parse_codex_jsonl(f.path()).expect_err("no turns");
        err.downcast_ref::<DeferredRollout>()
            .map(DeferredRollout::reason)
    }

    #[test]
    fn test_codex_rollout_without_conversation_is_empty() {
        const META: &str = r#"{"type":"session_meta","payload":{"id":"test-uuid"}}"#;
        for extra in [
            &[][..],
            &[r#"{"type":"event_msg","payload":{"type":"thread_settings_applied"}}"#],
            &[
                r#"{"type":"response_item","payload":{"type":"compaction","encrypted_content":"gAAAA"}}"#,
                r#"{"type":"event_msg","payload":{"type":"thread_settings_applied"}}"#,
            ],
            &[
                r#"{"type":"realtime_item","payload":{"type":"realtime_session_started"}}"#,
                r#"{"type":"realtime_item","payload":{"type":"realtime_session_closed"}}"#,
            ],
            &[
                r#"{"type":"response_item","payload":{"type":"message","role":"developer","content":[{"type":"input_text","text":"system prompt"}]}}"#,
                r#"{"type":"event_msg","payload":{"type":"turn_aborted","reason":"interrupted"}}"#,
            ],
            &[
                r##"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"# AGENTS.md instructions for /proj"}]}}"##,
            ],
        ] {
            let lines: Vec<&str> = [META].iter().chain(extra).copied().collect();
            assert_eq!(deferral(&lines), Some("empty_codex_rollout"), "{extra:?}");
        }
    }

    #[test]
    fn test_codex_rollout_with_unparsed_content_is_not_empty() {
        const META: &str = r#"{"type":"session_meta","payload":{"id":"test-uuid"}}"#;
        for extra in [
            "{broken",
            r#"{"type":"response_item","payload":{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}]}}"#,
            r#"{"type":"response_item","payload":{"type":"agent_message","content":"hello from a peer"}}"#,
            r#"{"type":"event_msg","payload":{"type":"agent_message","message":"Real answer"}}"#,
            r#"{"type":"realtime_item","payload":{"type":"transcript","text":"spoken words"}}"#,
            r#"{"type":"unknown_record","payload":{}}"#,
            r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}}"#,
            r#"{"type":"session_meta","payload":{"id":42}}"#,
        ] {
            assert_eq!(deferral(&[META, extra]), None, "{extra}");
        }
    }

    #[test]
    fn test_codex_review_recorded_as_items_without_answer_is_deferred() {
        // The record order older `codex exec` reviews leave behind.
        let review = |complete: &str, extra: &[&str]| {
            let mut lines = vec![
                r#"{"type":"session_meta","payload":{"id":"test-uuid"}}"#,
                r#"{"type":"event_msg","payload":{"type":"task_started"}}"#,
                r#"{"type":"event_msg","payload":{"type":"item_completed","item":{"type":"EnteredReviewMode","id":"r1"}}}"#,
                complete,
                r#"{"type":"event_msg","payload":{"type":"task_started"}}"#,
                r#"{"type":"event_msg","payload":{"type":"item_completed","item":{"type":"UserMessage","id":"u1","content":[{"type":"text","text":"Review the code changes"}]}}}"#,
            ];
            lines.extend_from_slice(extra);
            deferral(&lines)
        };
        const NO_ANSWER: &str =
            r#"{"type":"event_msg","payload":{"type":"task_complete","last_agent_message":null}}"#;
        assert_eq!(review(NO_ANSWER, &[]), Some("incomplete_codex_review"));
        let answered = r#"{"type":"event_msg","payload":{"type":"task_complete","last_agent_message":"LGTM"}}"#;
        assert_eq!(review(answered, &[]), None);
        let unknown_answer = r#"{"type":"event_msg","payload":{"type":"task_complete","last_agent_message":{"text":"LGTM"}}}"#;
        assert_eq!(review(unknown_answer, &[]), None);
        let agent_item = r#"{"type":"event_msg","payload":{"type":"item_completed","item":{"type":"AgentMessage","id":"a1","text":"LGTM"}}}"#;
        assert_eq!(review(NO_ANSWER, &[agent_item]), None);
    }

    #[test]
    fn test_rollout_file_ids() {
        const THREAD: &str = "01a11b1e-a266-77d2-8b52-e0ccbc77acee";
        const ROLLOUT: &str = "01a12c3d-0000-7000-8000-000000000001";
        let ids = |name: &str| rollout_file_ids(Path::new(name));
        let id = |s: &str| uuid::Uuid::parse_str(s).unwrap();
        let ordinary = RolloutFileIds {
            thread_id: id(THREAD),
            rollout_id: id(THREAD),
        };
        assert_eq!(
            ids(&format!("rollout-2026-10-08T19-45-54-{THREAD}.jsonl")),
            Some(ordinary)
        );
        assert_eq!(ids(&format!("rollout-{THREAD}.jsonl")), Some(ordinary));
        assert_eq!(
            ids(&format!(
                "rollout-2026-10-08T19-45-54-{THREAD}_{ROLLOUT}.jsonl"
            )),
            Some(RolloutFileIds {
                thread_id: id(THREAD),
                rollout_id: id(ROLLOUT),
            })
        );
        assert_eq!(ids("rollout-test-uuid-abc.jsonl"), None);
    }

    #[test]
    fn source_label_names_the_variant_path() {
        let label = |json: &str| source_label(&serde_json::from_str(json).unwrap());
        assert_eq!(label(r#""exec""#).as_deref(), Some("exec"));
        assert_eq!(
            label(r#"{"subagent":"review"}"#).as_deref(),
            Some("subagent:review")
        );
        assert_eq!(
            label(r#"{"subagent":{"thread_spawn":{"parent_thread_id":"p","depth":1}}}"#).as_deref(),
            Some("subagent:thread_spawn")
        );
        assert_eq!(
            label(r#"{"subagent":{"other":"guardian"}}"#).as_deref(),
            Some("subagent:other:guardian")
        );
        assert_eq!(label("null"), None);
        assert_eq!(label(r#""""#), None);
        assert_eq!(label(r#"{"a":1,"b":2}"#), None);
    }

    #[test]
    fn test_codex_records_how_the_session_was_launched() {
        let user = r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}"#;
        let launched = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"test-uuid","source":{"subagent":{"thread_spawn":{"parent_thread_id":"p","depth":1}}},"originator":"codex_exec"}}"#,
            user,
        ]);
        assert_eq!(
            parse_codex_jsonl(launched.path()).unwrap().launch,
            Launch {
                source: Some("subagent:thread_spawn".to_string()),
                client: Some("codex_exec".to_string()),
            }
        );

        // Older rollouts record neither.
        let older = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"test-uuid"}}"#,
            user,
        ]);
        assert_eq!(
            parse_codex_jsonl(older.path()).unwrap().launch,
            Launch::default()
        );
    }

    #[test]
    fn test_read_rollout_launch_reads_the_session_the_parser_indexes() {
        const THREAD: &str = "01a11b1e-a266-77d2-8b52-e0ccbc77acee";
        const ROLLOUT: &str = "01a12c3d-0000-7000-8000-000000000001";
        let dir = tempfile::tempdir().unwrap();
        let rollout = |name: &str, header_id: &str| {
            let path = dir.path().join(name);
            std::fs::write(
                &path,
                format!(
                    "\n{{\"type\":\"session_meta\",\"payload\":{{\"id\":\"{header_id}\",\"source\":\"exec\",\"originator\":\"Claude Code\"}}}}\n\
                     {{\"type\":\"response_item\",\"payload\":{{\"type\":\"message\",\"role\":\"user\",\"content\":[]}}}}\n"
                ),
            )
            .unwrap();
            read_rollout_launch(&path).unwrap()
        };
        let launch = Launch {
            source: Some("exec".to_string()),
            client: Some("Claude Code".to_string()),
        };

        assert_eq!(
            rollout(
                &format!("rollout-2026-10-08T19-45-54-{THREAD}.jsonl"),
                THREAD
            ),
            Some((THREAD.to_string(), launch.clone()))
        );
        // A reverted thread's replacement rollout is indexed under its own ID.
        assert_eq!(
            rollout(
                &format!("rollout-2026-10-08T19-45-54-{THREAD}_{ROLLOUT}.jsonl"),
                THREAD
            ),
            Some((ROLLOUT.to_string(), launch))
        );
        // The parser refuses a header naming another thread.
        assert_eq!(rollout(&format!("rollout-{ROLLOUT}.jsonl"), THREAD), None);

        let headless = dir.path().join(format!("rollout-{THREAD}.jsonl"));
        std::fs::write(&headless, "{\"type\":\"response_item\",\"payload\":{}}\n").unwrap();
        assert_eq!(read_rollout_launch(&headless).unwrap(), None);
    }

    #[test]
    fn test_codex_detect_content() {
        // Content sniffing: "type" = "response_item" + "payload" object → Codex
        let line = r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"test"}]}}"#;
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["type"].as_str().unwrap(), "response_item");
        assert!(v["payload"].is_object());
    }

    #[test]
    fn test_codex_timestamp_from_meta() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"ts-test","timestamp":"2026-04-05T10:00:00Z","cwd":"/tmp"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        // session_meta.timestamp가 start_time으로 사용되어야 함
        assert_eq!(
            session.start_time,
            DateTime::parse_from_rfc3339("2026-04-05T10:00:00Z")
                .unwrap()
                .with_timezone(&Utc)
        );
    }

    #[test]
    fn test_codex_session_id_from_meta() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"meta-uuid-123"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        // session_meta.id가 filename보다 우선
        assert_eq!(session.id, "meta-uuid-123");
    }

    #[test]
    fn test_codex_project_from_cwd() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"cwd-test","cwd":"/Users/d9ng/proj/seCall"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        assert_eq!(session.project.as_deref(), Some("seCall"));
        assert_eq!(
            session
                .cwd
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
            Some("/Users/d9ng/proj/seCall".to_string())
        );
    }

    #[test]
    fn test_codex_skip_developer_and_reasoning() {
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"skip-test"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:00Z","type":"response_item","payload":{"type":"message","role":"developer","content":[{"type":"input_text","text":"system prompt"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"reasoning","content":null,"summary":[]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:03Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        // developer와 reasoning은 skip → user + assistant = 2 turns
        assert_eq!(session.turns.len(), 2);
        assert_eq!(session.turns[0].role, Role::User);
        assert_eq!(session.turns[1].role, Role::Assistant);
    }

    #[test]
    fn test_codex_arguments_as_object() {
        // arguments가 JSON 객체로 올 때도 파싱 실패 없이 처리
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"obj-args"}}"#,
            r#"{"timestamp":"2026-04-05T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"test"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}}"#,
            r#"{"timestamp":"2026-04-05T10:00:03Z","type":"response_item","payload":{"type":"function_call","name":"container","call_id":"call-obj","arguments":{"image":"node:18","command":"npm test"}}}"#,
            r#"{"timestamp":"2026-04-05T10:00:04Z","type":"response_item","payload":{"type":"function_call_output","call_id":"call-obj","output":["line1","line2"]}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        let assistant = session
            .turns
            .iter()
            .find(|t| t.role == Role::Assistant)
            .unwrap();
        assert_eq!(assistant.actions.len(), 1);
        match &assistant.actions[0] {
            Action::ToolUse {
                name,
                input_summary,
                output_summary,
                ..
            } => {
                assert_eq!(name, "container");
                // 객체가 JSON 문자열로 저장됨
                assert!(input_summary.contains("node:18"));
                // 배열이 JSON 문자열로 저장됨
                assert!(output_summary.contains("line1"));
            }
            _ => panic!("expected ToolUse"),
        }
    }

    #[test]
    fn test_codex_custom_tool_call_matching() {
        // Current Codex records its `exec` and `apply_patch` tools as
        // custom_tool_call items with a free-form `input`, and their output as
        // a list of content parts.
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"custom-tools"}}"#,
            r#"{"timestamp":"2026-11-08T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"read the note"}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:02Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Reading it."}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:03Z","type":"response_item","payload":{"type":"custom_tool_call","status":"completed","call_id":"call-exec","name":"exec","input":"const r = await tools.exec_command({cmd: \"cat knowledge/notes/a.md\"});\ntext(r.output);"}}"#,
            r##"{"timestamp":"2026-11-08T10:00:04Z","type":"response_item","payload":{"type":"custom_tool_call_output","call_id":"call-exec","output":[{"type":"input_text","text":"Script completed\nOutput:"},{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo"},{"type":"input_text","text":"# Note A"}]}}"##,
            r#"{"timestamp":"2026-11-08T10:00:05Z","type":"response_item","payload":{"type":"custom_tool_call","status":"completed","call_id":"call-patch","name":"apply_patch","input":"*** Begin Patch\n*** Add File: b.md\n+B\n*** End Patch"}}"#,
            r#"{"timestamp":"2026-11-08T10:00:06Z","type":"response_item","payload":{"type":"custom_tool_call_output","call_id":"call-patch","output":"Success. Updated the following files:\nA b.md"}}"#,
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        assert_eq!(session.turns.len(), 2);
        let assistant = &session.turns[1];
        assert_eq!(assistant.role, Role::Assistant);
        let calls: Vec<_> = assistant
            .actions
            .iter()
            .map(|action| match action {
                Action::ToolUse {
                    name,
                    input_summary,
                    output_summary,
                    ..
                } => (
                    name.as_str(),
                    input_summary.as_str(),
                    output_summary.as_str(),
                ),
                _ => panic!("expected ToolUse"),
            })
            .collect();
        assert_eq!(
            calls,
            vec![
                (
                    "exec",
                    "const r = await tools.exec_command({cmd: \"cat knowledge/notes/a.md\"});\ntext(r.output);",
                    "Script completed\nOutput:\n# Note A",
                ),
                (
                    "apply_patch",
                    "*** Begin Patch\n*** Add File: b.md\n*** End Patch",
                    "Success. Updated the following files:\nA b.md",
                ),
            ]
        );
        // The script is what makes the call searchable.
        assert!(assistant
            .index_text()
            .contains("[Tool: exec] const r = await tools.exec_command"));
    }

    #[test]
    fn test_drop_patch_bodies_keeps_only_file_headers() {
        let cases = [
            (
                "apply_patch input",
                "*** Begin Patch\n*** Update File: src/a.rs\n*** Move to: src/b.rs\n@@ fn a\n-old\n+new\n*** Delete File: c.md\n*** Add File: d.md\n+*** Add File: not-a-header.md\n*** End Patch",
                "*** Begin Patch\n*** Update File: src/a.rs\n*** Move to: src/b.rs\n*** Delete File: c.md\n*** Add File: d.md\n*** End Patch",
            ),
            (
                "exec script with an escaped patch literal",
                "const patch = \"*** Begin Patch\\n*** Add File: e.json\\n+{\\\"k\\\": 1}\\n*** End Patch\\n\";\nawait tools.apply_patch(patch);",
                "const patch = \"*** Begin Patch\n*** Add File: e.json\n*** End Patch\\n\";\nawait tools.apply_patch(patch);",
            ),
            (
                "two envelopes",
                "*** Begin Patch\n*** Add File: f\n+1\n*** End Patch\nthen\n*** Begin Patch\n*** Add File: g\n+2\n*** End Patch",
                "*** Begin Patch\n*** Add File: f\n*** End Patch\nthen\n*** Begin Patch\n*** Add File: g\n*** End Patch",
            ),
            (
                "no end marker",
                "*** Begin Patch\n*** Add File: h\n+1",
                "*** Begin Patch\n*** Add File: h\n+1",
            ),
            (
                "a mention before a real patch",
                "grep -c '*** Begin Patch' notes.md && apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: x\n+1\n*** End Patch\nEOF",
                "grep -c '*** Begin Patch' notes.md && apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: x\n*** End Patch\nEOF",
            ),
            (
                "patch markers inside the patched file",
                "*** Begin Patch\n*** Add File: t.rs\n+const END: &str = \"*** End Patch\";\n+let p = \"*** Begin Patch\\n*** Update File: fake\\n*** End Patch\";\n*** End Patch",
                "*** Begin Patch\n*** Add File: t.rs\n*** End Patch",
            ),
            (
                "CRLF and a Windows path",
                "*** Begin Patch\r\n*** Update File: C:\\work\\a.rs\r\n@@\r\n-a\r\n+b\r\n*** End of File\r\n*** End Patch\r\n",
                "*** Begin Patch\n*** Update File: C:\\work\\a.rs\n*** End Patch\r\n",
            ),
            (
                "an escaped backslash before n in a literal path",
                "p = \"*** Begin Patch\\n*** Add File: C:\\\\new\\\\a.rs\\n+1\\n*** End Patch\"",
                "p = \"*** Begin Patch\n*** Add File: C:\\\\new\\\\a.rs\n*** End Patch\"",
            ),
            (
                "escaped CRLF in shell arguments",
                "{\"command\":[\"apply_patch\",\"*** Begin Patch\\r\\n*** Update File: a.rs\\r\\n@@\\r\\n-a\\r\\n+b\\r\\n*** End Patch\\r\\n\"]}",
                "{\"command\":[\"apply_patch\",\"*** Begin Patch\n*** Update File: a.rs\n*** End Patch\\r\\n\"]}",
            ),
            (
                "a literal without its end marker before a complete one",
                "a = \"*** Begin Patch\\n*** Add File: a\\n+1\"; b = \"*** Begin Patch\\n*** Add File: b\\n+2\\n*** End Patch\";",
                "a = \"*** Begin Patch\\n*** Add File: a\\n+1\"; b = \"*** Begin Patch\n*** Add File: b\n*** End Patch\";",
            ),
            (
                "text between the begin marker and the line break",
                "echo '*** Begin Patch' x\n*** Add File: y\n+1\n*** End Patch",
                "echo '*** Begin Patch' x\n*** Add File: y\n+1\n*** End Patch",
            ),
            (
                "a line before the first file header",
                "*** Begin Patch\nnot a header\n*** Add File: z\n+1\n*** End Patch",
                "*** Begin Patch\nnot a header\n*** Add File: z\n+1\n*** End Patch",
            ),
            (
                "a template literal without its end marker before a complete one",
                "const a = `*** Begin Patch\n*** Add File: a\n${body}`;\nconst b = `*** Begin Patch\n*** Add File: b\n+x\n*** End Patch`;",
                "const a = `*** Begin Patch\n*** Add File: a\n${body}`;\nconst b = `*** Begin Patch\n*** Add File: b\n*** End Patch`;",
            ),
            (
                "a heredoc in a single-quoted literal with quotes in the body",
                "run({cmd: 'apply_patch <<PATCH\\n*** Begin Patch\\n*** Add File: a.json\\n+{\"k\":1}\\n*** End Patch\\nPATCH'});",
                "run({cmd: 'apply_patch <<PATCH\\n*** Begin Patch\n*** Add File: a.json\n*** End Patch\\nPATCH'});",
            ),
            (
                "a begin line before the end line",
                "*** Begin Patch\n*** Add File: a\n*** Begin Patch\n*** Add File: b\n+1\n*** End Patch",
                "*** Begin Patch\n*** Add File: a\n*** Begin Patch\n*** Add File: b\n*** End Patch",
            ),
        ];
        for (case, input, expected) in cases {
            assert_eq!(drop_patch_bodies(input.to_string()), expected, "{case}");
        }
    }

    #[test]
    fn test_codex_tool_output_is_capped() {
        let long = "x".repeat(TOOL_OUTPUT_MAX_CHARS + 100);
        let output_line = format!(
            r#"{{"timestamp":"2026-11-08T10:00:04Z","type":"response_item","payload":{{"type":"custom_tool_call_output","call_id":"call-1","output":"{long}"}}}}"#
        );
        let f = make_codex_file(&[
            r#"{"type":"session_meta","payload":{"id":"long-output"}}"#,
            r#"{"timestamp":"2026-11-08T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"dump it"}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:03Z","type":"response_item","payload":{"type":"custom_tool_call","call_id":"call-1","name":"exec","input":"text(big)"}}"#,
            output_line.as_str(),
        ]);
        let session = parse_codex_jsonl(f.path()).unwrap();
        let outputs: Vec<_> = session
            .turns
            .iter()
            .flat_map(|turn| &turn.actions)
            .map(|action| match action {
                Action::ToolUse { output_summary, .. } => output_summary.clone(),
                _ => panic!("expected ToolUse"),
            })
            .collect();
        assert_eq!(
            outputs,
            vec![format!("{}...", &long[..TOOL_OUTPUT_MAX_CHARS])]
        );
    }

    #[test]
    fn test_codex_tool_call_before_text_opens_assistant_turn() {
        // A response can call a tool before any assistant text. The call opens an
        // assistant turn, and the text that follows opens its own turn, so a
        // rollout ingested mid-response grows when its final answer arrives:
        // re-ingest only picks up a session whose turn count grew.
        let lines = [
            r#"{"type":"session_meta","payload":{"id":"call-first"}}"#,
            r#"{"timestamp":"2026-11-08T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"list files"}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:02Z","type":"response_item","payload":{"type":"reasoning","summary":[]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:03Z","type":"response_item","payload":{"type":"custom_tool_call","call_id":"call-1","name":"exec","input":"text(await tools.exec_command({cmd: \"ls\"}))"}}"#,
            r#"{"timestamp":"2026-11-08T10:00:04Z","type":"response_item","payload":{"type":"custom_tool_call_output","call_id":"call-1","output":[{"type":"input_text","text":"a.rs"}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:05Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"One file: a.rs"}]}}"#,
            r#"{"timestamp":"2026-11-08T10:00:06Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Anything else?"}]}}"#,
        ];
        let shape = |session: &Session| -> Vec<(u32, Role, String, usize)> {
            session
                .turns
                .iter()
                .map(|turn| {
                    (
                        turn.index,
                        turn.role,
                        turn.content.clone(),
                        turn.actions.len(),
                    )
                })
                .collect()
        };

        let complete = parse_codex_jsonl(make_codex_file(&lines).path()).unwrap();
        assert_eq!(
            shape(&complete),
            vec![
                (0, Role::User, "list files".to_string(), 0),
                (1, Role::Assistant, String::new(), 1),
                (2, Role::Assistant, "One file: a.rs".to_string(), 0),
                (3, Role::Assistant, "Anything else?".to_string(), 0),
            ]
        );
        assert_eq!(
            complete.turns[1].timestamp.expect("timestamp").to_rfc3339(),
            "2026-11-08T10:00:03+00:00"
        );

        // The same rollout read before the final answer was written.
        let partial = parse_codex_jsonl(make_codex_file(&lines[..5]).path()).unwrap();
        assert_eq!(shape(&partial), shape(&complete)[..2]);
    }
}

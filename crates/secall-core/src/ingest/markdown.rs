use std::path::PathBuf;

use super::types::{Action, Launch, Role, Session};
use super::{truncate_str, TOOL_OUTPUT_MAX_CHARS};

// ─── Vault reverse-parsing ────────────────────────────────────────────────────

#[derive(Debug, Default, serde::Deserialize)]
#[serde(default)]
pub struct SessionFrontmatter {
    pub session_id: String,
    pub agent: String,
    pub model: Option<String>,
    pub project: Option<String>,
    pub cwd: Option<String>,
    pub date: String,
    pub start_time: String,
    pub end_time: Option<String>,
    pub turns: Option<u32>,
    pub tokens_in: Option<u64>,
    pub tokens_out: Option<u64>,
    pub tools_used: Option<Vec<String>>,
    pub host: Option<String>,
    pub status: Option<String>,
    pub summary: Option<String>,
    pub session_type: Option<String>,
    /// P45 — vault SSOT. archived=true 면 DB 의 is_archived 도 갱신.
    pub archived: Option<bool>,
    /// RFC3339 string.
    pub archived_at: Option<String>,
    pub launch_source: Option<String>,
    pub launch_client: Option<String>,
}

impl SessionFrontmatter {
    pub fn launch(&self) -> Launch {
        Launch {
            source: self.launch_source.clone(),
            client: self.launch_client.clone(),
        }
    }
}

/// vault 마크다운 파일에서 frontmatter YAML을 파싱.
pub fn parse_session_frontmatter(content: &str) -> crate::error::Result<SessionFrontmatter> {
    let normalized = content.replace("\r\n", "\n");
    let fm = normalized
        .strip_prefix("---\n")
        .and_then(|s| s.split_once("\n---"))
        .map(|(fm, _)| fm)
        .ok_or_else(|| crate::SecallError::Parse {
            path: "<frontmatter>".to_string(),
            source: anyhow::anyhow!("no frontmatter found"),
        })?;

    let parsed: SessionFrontmatter =
        serde_yaml::from_str(fm).map_err(|e| crate::SecallError::Parse {
            path: "<frontmatter>".to_string(),
            source: e.into(),
        })?;
    Ok(parsed)
}

/// `content` with its frontmatter's launch facts and `session_type` set where
/// `render_session` writes them, the launch lines just before `session_type`.
/// `None` when the frontmatter has no `session_type` line. The body and line
/// endings are left as they are.
pub fn with_frontmatter_classification(
    content: &str,
    launch: &Launch,
    session_type: &str,
) -> Option<String> {
    let opening = content.split_inclusive('\n').next()?;
    if opening.trim_end() != "---" {
        return None;
    }
    let front_end = opening.len() + content[opening.len()..].find("\n---")? + 1;
    let (front, body) = content.split_at(front_end);
    let mut found = false;
    let mut out = String::with_capacity(content.len());
    for line in front.split_inclusive('\n') {
        if LAUNCH_KEYS.iter().any(|key| is_frontmatter_key(line, key)) {
            continue;
        }
        if found || !is_frontmatter_key(line, "session_type") {
            out.push_str(line);
            continue;
        }
        found = true;
        let eol = &line[line.trim_end_matches(['\r', '\n']).len()..];
        for launch_line in launch_lines(launch) {
            out.push_str(&launch_line);
            out.push_str(eol);
        }
        out.push_str(&format!("session_type: {session_type}{eol}"));
    }
    found.then(|| out + body)
}

const LAUNCH_KEYS: [&str; 2] = ["launch_source", "launch_client"];

fn is_frontmatter_key(line: &str, key: &str) -> bool {
    line.strip_prefix(key)
        .is_some_and(|rest| rest.starts_with(':'))
}

/// The frontmatter lines recording `launch`, without line endings.
fn launch_lines(launch: &Launch) -> impl Iterator<Item = String> + '_ {
    LAUNCH_KEYS
        .into_iter()
        .zip([&launch.source, &launch.client])
        .filter_map(|(key, value)| {
            value
                .as_ref()
                .map(|value| format!("{key}: \"{}\"", escape_yaml_string(value)))
        })
}

/// frontmatter 이후의 본문 텍스트 추출 (턴 내용).
pub fn extract_body_text(content: &str) -> String {
    content
        .replace("\r\n", "\n")
        .split_once("\n---\n")
        .map(|(_, body)| body.split_once('\n').map(|(_, rest)| rest).unwrap_or(body))
        .unwrap_or("")
        .to_string()
}

/// Render a Session to Obsidian-compatible Markdown string
pub fn render_session(session: &Session, tz: chrono_tz::Tz) -> String {
    let mut out = String::new();

    // Frontmatter
    out.push_str("---\n");
    out.push_str("type: session\n");
    out.push_str(&format!("agent: {}\n", session.agent.as_str()));
    if let Some(m) = &session.model {
        out.push_str(&format!("model: {}\n", m));
    }
    if let Some(p) = &session.project {
        out.push_str(&format!("project: {}\n", p));
    }
    if let Some(c) = &session.cwd {
        out.push_str(&format!("cwd: {}\n", c.display()));
    }
    out.push_str(&format!("session_id: {}\n", session.id));
    out.push_str(&format!(
        "date: {}\n",
        session.start_time.with_timezone(&tz).format("%Y-%m-%d")
    ));
    out.push_str(&format!(
        "start_time: \"{}\"\n",
        session
            .start_time
            .with_timezone(&tz)
            .format("%Y-%m-%dT%H:%M:%S%:z")
    ));
    if let Some(end) = session.end_time {
        out.push_str(&format!(
            "end_time: \"{}\"\n",
            end.with_timezone(&tz).format("%Y-%m-%dT%H:%M:%S%:z")
        ));
    }
    out.push_str(&format!("turns: {}\n", session.turns.len()));
    out.push_str(&format!("tokens_in: {}\n", session.total_tokens.input));
    out.push_str(&format!("tokens_out: {}\n", session.total_tokens.output));

    if session.archived {
        out.push_str("archived: true\n");
        if let Some(at) = session.archived_at {
            out.push_str(&format!(
                "archived_at: \"{}\"\n",
                at.with_timezone(&tz).format("%Y-%m-%dT%H:%M:%S%:z")
            ));
        }
    }

    // Collect unique tool names
    let mut tools_used: Vec<String> = Vec::new();
    for turn in &session.turns {
        for action in &turn.actions {
            if let Action::ToolUse { name, .. } = action {
                if !tools_used.contains(name) {
                    tools_used.push(name.clone());
                }
            }
        }
    }
    out.push_str(&format!("tools_used: [{}]\n", tools_used.join(", ")));
    if let Some(host) = &session.host {
        out.push_str(&format!("host: {host}\n"));
    }
    if let Some(summary) = extract_summary(session) {
        let escaped = escape_yaml_string(&summary);
        out.push_str(&format!("summary: \"{escaped}\"\n"));
    }
    out.push_str("status: raw\n");
    for line in launch_lines(&session.launch) {
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str(&format!("session_type: {}\n", session.session_type));
    out.push_str("---\n\n");

    // Title
    let project = session.project.as_deref().unwrap_or("unknown");
    out.push_str(&format!(
        "# {} 세션: {}\n\n",
        session.agent.as_str(),
        project
    ));

    // Summary line
    let branch = session.git_branch.as_deref().unwrap_or("-");
    let start_str = session
        .start_time
        .with_timezone(&tz)
        .format("%H:%M")
        .to_string();
    let time_summary = if let Some(end) = session.end_time {
        let duration = end.signed_duration_since(session.start_time);
        let mins = duration.num_minutes();
        if mins >= 60 {
            format!("{} ({}h {}m)", start_str, mins / 60, mins % 60)
        } else {
            format!("{} ({}m)", start_str, mins)
        }
    } else {
        start_str
    };

    out.push_str(&format!(
        "> **프로젝트**: {} | **브랜치**: {} | **시간**: {}\n\n",
        project, branch, time_summary
    ));

    // Turns
    //
    // P49: 같은 role 의 연속 turn 들은 h3 + role 명 생략으로 헤더 노이즈를 줄인다.
    // (claude-code 의 한 응답이 tool_use 마다 별도 turn 으로 쪼개지면서 Assistant 헤더가
    // 5-10번 연달아 나오던 web UI 가독성 이슈)
    let mut last_role: Option<Role> = None;
    for turn in &session.turns {
        let role_str = match turn.role {
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::System => "System",
        };

        let ts_str = turn
            .timestamp
            .map(|t| format!(" ({})", t.with_timezone(&tz).format("%H:%M")))
            .unwrap_or_default();

        let same_role_as_prev = last_role.as_ref() == Some(&turn.role);
        if same_role_as_prev {
            out.push_str(&format!("### Turn {}{}\n\n", turn.index + 1, ts_str));
        } else {
            out.push_str(&format!(
                "## Turn {} — {}{}\n\n",
                turn.index + 1,
                role_str,
                ts_str
            ));
        }
        last_role = Some(turn.role);

        // Thinking block
        if let Some(thinking) = &turn.thinking {
            let escaped = escape_dataview_fields(thinking);
            out.push_str(THINKING_CALLOUT);
            out.push('\n');
            for line in escaped.lines() {
                out.push_str(&format!("> {}\n", line));
            }
            out.push('\n');
        }

        // Main content
        if !turn.content.is_empty() {
            // Collapse repeated blank lines, then escape Dataview :: patterns
            let cleaned = collapse_blank_lines(&turn.content);
            let escaped = escape_dataview_fields(&cleaned);
            out.push_str(&escaped);
            out.push_str("\n\n");
        }

        // Tool actions
        for action in &turn.actions {
            match action {
                Action::ToolUse {
                    name,
                    input_summary,
                    output_summary,
                    ..
                } => {
                    out.push_str(&format!("{TOOL_CALLOUT}{name}\n"));
                    if !input_summary.is_empty() {
                        out.push_str(&format!("> {TOOL_FENCE}\n"));
                        for line in input_summary.lines() {
                            out.push_str(&format!("> {}\n", line));
                        }
                        out.push_str(&format!("> {TOOL_FENCE}\n"));
                    }
                    if !output_summary.is_empty() {
                        let truncated = truncate_str(output_summary, TOOL_OUTPUT_MAX_CHARS);
                        out.push_str(&format!("> {TOOL_OUTPUT_LABEL}\n"));
                        out.push_str(&format!("> {TOOL_FENCE}\n"));
                        for line in truncated.lines() {
                            out.push_str(&format!("> {}\n", line));
                        }
                        out.push_str(&format!("> {TOOL_FENCE}\n"));
                    }
                    out.push('\n');
                }
                Action::FileEdit { path } => {
                    out.push_str(&format!("> [!tool]- Edit `{}`\n\n", path));
                }
                Action::Command { cmd, exit_code } => {
                    out.push_str(&format!("> [!tool]- Command\n> ```\n> {}\n> ```\n", cmd));
                    if let Some(code) = exit_code {
                        out.push_str(&format!("> Exit: {}\n", code));
                    }
                    out.push('\n');
                }
            }
        }
    }

    out
}

/// First line of the callout that holds a turn's thinking, right under the
/// turn header; every line of the thinking follows it behind `> `.
pub(crate) const THINKING_CALLOUT: &str = "> [!thinking]- Thinking";

/// Start of the first line of a tool call's callout, followed by the tool name.
/// The callouts follow the turn's content, a blank line after each.
pub(crate) const TOOL_CALLOUT: &str = "> [!tool]- ";

/// Fence around a tool call's input and output inside its callout.
pub(crate) const TOOL_FENCE: &str = "```";

/// The callout line that opens a tool call's output.
pub(crate) const TOOL_OUTPUT_LABEL: &str = "**Output:**";

/// Generate the vault-relative path for a session file
pub fn session_vault_path(session: &Session, tz: chrono_tz::Tz) -> PathBuf {
    let date = session
        .start_time
        .with_timezone(&tz)
        .format("%Y-%m-%d")
        .to_string();
    let filename = session_filename(session);
    // `.sessions` layout owned by vault::sessions_reldir — single source of
    // truth shared with every reader. See that fn for the dot-prefix rationale.
    crate::vault::sessions_reldir().join(date).join(filename)
}

/// `{agent}_{project}_{session id}.md`. The whole id, because Codex ids are
/// UUIDv7: their first 8 characters are the start time's top 32 bits, which
/// sessions started within about a minute share.
fn session_filename(session: &Session) -> String {
    let agent = session.agent.as_str();
    let sanitized = filename_safe(session.project.as_deref().unwrap_or("unknown"));
    let project = if sanitized.starts_with('.') {
        format!("_{sanitized}")
    } else {
        sanitized
    };
    let id = filename_safe(&session.id);
    format!("{agent}_{project}_{id}.md")
}

fn filename_safe(part: &str) -> String {
    part.chars()
        .map(|c| {
            if c == '/' || c == '\\' || c == '\0' {
                '_'
            } else {
                c
            }
        })
        .collect()
}

/// The name [`session_vault_path`] now gives the session in file `name`,
/// which an earlier release named after the first 8 characters of
/// `session_id`. `None` when `name` does not end in that prefix, including
/// when it already ends in the whole id.
pub fn full_id_filename(name: &str, session_id: &str) -> Option<String> {
    let id = filename_safe(session_id);
    let stem = name.strip_suffix(".md")?;
    if stem.ends_with(&format!("_{id}")) {
        return None;
    }
    let prefix = session_id.get(..8).unwrap_or(session_id);
    let base = stem.strip_suffix(prefix)?.strip_suffix('_')?;
    Some(format!("{base}_{id}.md"))
}

/// `s` as the inside of a YAML double-quoted scalar on one line. A line break
/// or other control character would end the frontmatter line or the scalar; a
/// tab is allowed there as it is.
fn escape_yaml_string(s: &str) -> String {
    let mut escaped = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push('\t'),
            c if c.is_ascii_control() => escaped.push_str(&format!("\\x{:02X}", c as u32)),
            c => escaped.push(c),
        }
    }
    escaped
}

/// 세션의 첫 User 턴에서 비어있지 않은 첫 줄을 80자로 truncate하여 반환.
pub(crate) fn extract_summary(session: &super::types::Session) -> Option<String> {
    let first_user_turn = super::first_real_user_turn(&session.turns)?;
    let first_line = first_user_turn
        .content
        .lines()
        .find(|l| !l.trim().is_empty())?;
    let trimmed = first_line.trim().to_string();
    if trimmed.is_empty() {
        return None;
    }
    Some(truncate_str(&trimmed, 80))
}

/// vault MD 본문에서 첫 User 턴의 실질적 첫 줄을 summary로 추출.
pub fn extract_summary_from_body(content: &str) -> Option<String> {
    // frontmatter 이후 본문
    let body = content
        .split_once("\n---\n")
        .map(|(_, b)| b)
        .unwrap_or(content);

    // "## Turn N — User" 패턴의 첫 번째 섹션 찾기
    let mut in_user_section = false;
    for line in body.lines() {
        if line.starts_with("## Turn ") && line.contains("— User") {
            in_user_section = true;
            continue;
        }
        if in_user_section {
            // 다음 ## 헤더가 나오면 종료
            if line.starts_with("## ") {
                break;
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                return Some(truncate_str(trimmed, 80));
            }
        }
    }
    None
}

/// Dataview inline field 방지: fenced code block / inline code 밖의 `::` 사이에
/// zero-width space를 삽입하여 Dataview 파서가 인식하지 못하게 한다.
fn escape_dataview_fields(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut in_fenced = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fenced = !in_fenced;
            result.push_str(line);
            result.push('\n');
            continue;
        }
        if in_fenced || !line.contains("::") {
            result.push_str(line);
            result.push('\n');
            continue;
        }
        // Inline code 구간을 보존하면서 바깥의 :: 만 이스케이프
        let mut escaped = String::with_capacity(line.len());
        let mut in_inline = false;
        let chars: Vec<char> = line.chars().collect();
        let len = chars.len();
        let mut i = 0;
        while i < len {
            if chars[i] == '`' {
                in_inline = !in_inline;
                escaped.push('`');
                i += 1;
            } else if !in_inline && chars[i] == ':' && i + 1 < len && chars[i + 1] == ':' {
                escaped.push(':');
                escaped.push('\u{200B}'); // zero-width space
                escaped.push(':');
                i += 2;
            } else {
                escaped.push(chars[i]);
                i += 1;
            }
        }
        result.push_str(&escaped);
        result.push('\n');
    }
    result.trim_end_matches('\n').to_string()
}

fn collapse_blank_lines(text: &str) -> String {
    let mut result = String::new();
    let mut last_was_empty = false;
    for line in text.lines() {
        let is_empty = line.trim().is_empty();
        if is_empty && last_was_empty {
            continue;
        }
        result.push_str(line);
        result.push('\n');
        last_was_empty = is_empty;
    }
    // Trim trailing newlines
    result.trim_end_matches('\n').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::types::{AgentKind, Role, Session, TokenUsage, Turn};
    use chrono::TimeZone;

    fn make_session(turns: Vec<Turn>) -> Session {
        Session {
            id: "a1b2c3d4-e5f6-7890-abcd-ef1234567890".to_string(),
            agent: AgentKind::ClaudeCode,
            model: Some("claude-opus-4-6".to_string()),
            project: Some("seCall".to_string()),
            cwd: Some(PathBuf::from("/Users/user/seCall")),
            git_branch: Some("main".to_string()),
            host: None,
            start_time: chrono::Utc.with_ymd_and_hms(2026, 4, 5, 5, 30, 0).unwrap(),
            end_time: Some(chrono::Utc.with_ymd_and_hms(2026, 4, 5, 6, 45, 0).unwrap()),
            turns,
            total_tokens: TokenUsage {
                input: 45000,
                output: 12000,
                cached: 0,
            },
            session_type: "interactive".to_string(),
            archived: false,
            archived_at: None,
            launch: Default::default(),
        }
    }

    #[test]
    fn test_render_basic_frontmatter() {
        let session = make_session(vec![]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.starts_with("---\n"));
        assert!(md.contains("type: session\n"));
        assert!(md.contains("agent: claude-code\n"));
        assert!(md.contains("session_id: a1b2c3d4"));
        assert!(md.contains("project: seCall\n"));
        assert!(md.contains("model: claude-opus-4-6\n"));
    }

    #[test]
    fn test_render_session_archived_false_omits_field() {
        let session = make_session(vec![]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(
            !md.contains("archived:"),
            "archived: should not appear when false"
        );
    }

    #[test]
    fn test_render_session_archived_true_includes_field() {
        let mut session = make_session(vec![]);
        session.archived = true;
        session.archived_at = Some(chrono::Utc.with_ymd_and_hms(2026, 5, 12, 10, 0, 0).unwrap());
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains("\narchived: true\n"), "archived: true missing");
        assert!(md.contains("archived_at:"), "archived_at missing");
    }

    #[test]
    fn test_render_tool_callout() {
        let turns = vec![
            Turn {
                index: 0,
                role: Role::User,
                timestamp: None,
                content: "Run ls".to_string(),
                actions: Vec::new(),
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 1,
                role: Role::Assistant,
                timestamp: None,
                content: "Running ls now".to_string(),
                actions: vec![Action::ToolUse {
                    name: "Bash".to_string(),
                    input_summary: "ls -la".to_string(),
                    output_summary: "file1.txt\nfile2.txt".to_string(),
                    tool_use_id: None,
                }],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
        ];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains("> [!tool]- Bash"));
        assert!(md.contains("ls -la"));
        assert!(md.contains("file1.txt"));
    }

    #[test]
    fn test_render_thinking_callout() {
        let turns = vec![Turn {
            index: 0,
            role: Role::Assistant,
            timestamp: None,
            content: "Answer".to_string(),
            actions: Vec::new(),
            tokens: None,
            thinking: Some("Internal reasoning".to_string()),
            is_sidechain: false,
        }];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains("> [!thinking]- Thinking"));
        assert!(md.contains("Internal reasoning"));
    }

    #[test]
    fn test_render_empty_session() {
        let session = make_session(vec![]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        // Should still have valid frontmatter + title
        assert!(md.contains("---"));
        assert!(md.contains("# claude-code 세션: seCall"));
    }

    #[test]
    fn test_session_vault_path() {
        let session = make_session(vec![]);
        let path = session_vault_path(&session, chrono_tz::Tz::UTC);
        let path_str = path.to_string_lossy().replace('\\', "/");
        assert_eq!(
            path_str,
            "raw/.sessions/2026-04-05/claude-code_seCall_a1b2c3d4-e5f6-7890-abcd-ef1234567890.md"
        );
    }

    #[test]
    fn codex_sessions_started_within_a_minute_get_their_own_files() {
        // UUIDv7 ids of sessions started 30s apart share their first 8 characters.
        let mut first = make_session(vec![]);
        first.agent = AgentKind::Codex;
        first.id = "019dc309-1a2b-7c3d-8e4f-000000000001".to_string();
        let mut second = first.clone();
        second.id = "019dc309-9f00-7aaa-bbbb-000000000002".to_string();

        assert_ne!(
            session_vault_path(&first, chrono_tz::Tz::UTC),
            session_vault_path(&second, chrono_tz::Tz::UTC)
        );
    }

    #[test]
    fn full_id_filename_renames_only_names_ending_in_the_id_prefix() {
        let id = "019dc309-1a2b-7c3d-8e4f-000000000001";
        assert_eq!(
            full_id_filename("codex_log_019dc309.md", id).as_deref(),
            Some("codex_log_019dc309-1a2b-7c3d-8e4f-000000000001.md")
        );
        // Already renamed.
        assert_eq!(
            full_id_filename("codex_log_019dc309-1a2b-7c3d-8e4f-000000000001.md", id),
            None
        );
        // Another session's file, or not a session file name at all.
        assert_eq!(full_id_filename("codex_log_77aa0000.md", id), None);
        assert_eq!(full_id_filename("019dc309.md", id), None);
        assert_eq!(full_id_filename("codex_log_019dc309.txt", id), None);
    }

    #[test]
    fn test_tool_output_truncation() {
        let long_output = "x".repeat(1000);
        let turns = vec![Turn {
            index: 0,
            role: Role::Assistant,
            timestamp: None,
            content: String::new(),
            actions: vec![Action::ToolUse {
                name: "Bash".to_string(),
                input_summary: "cmd".to_string(),
                output_summary: long_output,
                tool_use_id: None,
            }],
            tokens: None,
            thinking: None,
            is_sidechain: false,
        }];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        // Should be truncated to 500+3 (for "...")
        assert!(md.contains("..."));
    }

    #[test]
    fn test_frontmatter_yaml_valid() {
        let session = make_session(vec![]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        // Extract frontmatter
        let after_first = &md[4..]; // skip "---\n"
        let end = after_first.find("---\n").unwrap();
        let frontmatter = &after_first[..end];
        // Basic checks: no unescaped special chars that break YAML
        assert!(!frontmatter.contains(":\n:")); // no double colon issues
    }

    fn make_turn(role: Role, content: &str) -> Turn {
        Turn {
            index: 0,
            role,
            timestamp: None,
            content: content.to_string(),
            actions: Vec::new(),
            tokens: None,
            thinking: None,
            is_sidechain: false,
        }
    }

    #[test]
    fn test_summary_from_first_user_turn() {
        let session = make_session(vec![make_turn(Role::User, "세션 요약 기능 추가")]);
        let summary = extract_summary(&session);
        assert_eq!(summary, Some("세션 요약 기능 추가".to_string()));
    }

    #[test]
    fn test_summary_skips_empty_lines() {
        let session = make_session(vec![make_turn(Role::User, "\n\n실제 내용")]);
        let summary = extract_summary(&session);
        assert_eq!(summary, Some("실제 내용".to_string()));
    }

    #[test]
    fn test_summary_truncation() {
        let long_content = "a".repeat(100);
        let session = make_session(vec![make_turn(Role::User, &long_content)]);
        let summary = extract_summary(&session);
        let s = summary.unwrap();
        // 80 chars + "..."
        assert_eq!(s.len(), 83);
        assert!(s.ends_with("..."));
    }

    #[test]
    fn test_summary_skips_codex_injected_context() {
        let session = make_session(vec![
            make_turn(Role::User, "<environment_context>\n  <cwd>/x</cwd>"),
            make_turn(Role::User, "실제 작업 요청"),
        ]);
        assert_eq!(
            extract_summary(&session),
            Some("실제 작업 요청".to_string())
        );
    }

    #[test]
    fn test_summary_none_when_no_user_turn() {
        let session = make_session(vec![make_turn(Role::Assistant, "응답 내용")]);
        let summary = extract_summary(&session);
        assert_eq!(summary, None);
    }

    #[test]
    fn test_summary_yaml_escape() {
        let session = make_session(vec![make_turn(
            Role::User,
            r#"say "hello" and \ backslash"#,
        )]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains(r#"summary: "say \"hello\" and \\ backslash""#));
    }

    #[test]
    fn test_summary_in_frontmatter() {
        let session = make_session(vec![make_turn(Role::User, "첫 번째 사용자 메시지")]);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains("summary: \"첫 번째 사용자 메시지\""));
        // summary가 status 전에 위치하는지 확인
        let summary_pos = md.find("summary:").unwrap();
        let status_pos = md.find("status: raw").unwrap();
        assert!(summary_pos < status_pos);
    }

    #[test]
    fn test_escape_dataview_plain_text() {
        let input = "key:: value\nnormal line";
        let escaped = escape_dataview_fields(input);
        assert!(escaped.contains("key:\u{200B}: value"));
        assert!(escaped.contains("normal line"));
    }

    #[test]
    fn test_escape_dataview_preserves_fenced_code() {
        let input = "before:: x\n```\ninside:: y\n```\nafter:: z";
        let escaped = escape_dataview_fields(input);
        // fenced block 안은 그대로
        assert!(escaped.contains("inside:: y"));
        // 밖은 이스케이프
        assert!(escaped.contains("before:\u{200B}: x"));
        assert!(escaped.contains("after:\u{200B}: z"));
    }

    #[test]
    fn test_escape_dataview_preserves_inline_code() {
        let input = "see `key:: value` here and bare:: field";
        let escaped = escape_dataview_fields(input);
        // inline code 안은 그대로
        assert!(escaped.contains("`key:: value`"));
        // 밖은 이스케이프
        assert!(escaped.contains("bare:\u{200B}: field"));
    }

    #[test]
    fn test_escape_dataview_no_colons() {
        let input = "no colons here";
        let escaped = escape_dataview_fields(input);
        assert_eq!(escaped, input);
    }

    #[test]
    fn test_render_session_with_kst_timezone() {
        let session = make_session(vec![]);
        let tz: chrono_tz::Tz = "Asia/Seoul".parse().unwrap();
        let md = render_session(&session, tz);

        // UTC 05:30 → KST 14:30
        assert!(md.contains("date: 2026-04-05"));
        assert!(md.contains("+09:00"));
        assert!(md.contains("14:30"));
    }

    #[test]
    fn test_render_session_utc_default() {
        let session = make_session(vec![]);
        let md = render_session(&session, chrono_tz::Tz::UTC);

        // 기존 동작과 동일
        assert!(md.contains("date: 2026-04-05"));
        assert!(md.contains("+00:00"));
        assert!(md.contains("05:30"));
    }

    #[test]
    fn test_vault_path_uses_timezone_date() {
        let session = make_session(vec![]);
        let path_utc = session_vault_path(&session, chrono_tz::Tz::UTC);
        assert!(path_utc.to_string_lossy().contains("2026-04-05"));
    }

    #[test]
    fn test_vault_path_date_crosses_midnight() {
        // UTC 2026-04-05T15:30 → KST 2026-04-06T00:30 (날짜 변경!)
        let mut session = make_session(vec![]);
        session.start_time = chrono::Utc.with_ymd_and_hms(2026, 4, 5, 15, 30, 0).unwrap();
        let tz: chrono_tz::Tz = "Asia/Seoul".parse().unwrap();
        let path = session_vault_path(&session, tz);
        assert!(path.to_string_lossy().contains("2026-04-06"));
    }

    #[test]
    fn test_render_escapes_dataview_in_content() {
        let turns = vec![make_turn(Role::User, "field:: value in conversation")];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        // body에서 :: 가 이스케이프되어야 함
        assert!(md.contains("field:\u{200B}: value"));
        // frontmatter의 :: 는 이 테스트와 무관
    }

    #[test]
    fn test_parse_session_frontmatter_with_archived() {
        let content = "---\nsession_id: test-id\nagent: claude-code\ndate: 2026-05-12\nstart_time: \"2026-05-12T10:00:00+00:00\"\narchived: true\narchived_at: \"2026-05-12T15:00:00Z\"\n---\n\nBody text.";
        let fm = parse_session_frontmatter(content).unwrap();
        assert_eq!(fm.archived, Some(true));
        assert_eq!(fm.archived_at.as_deref(), Some("2026-05-12T15:00:00Z"));
    }

    #[test]
    fn test_parse_session_frontmatter_without_archived_defaults_to_none() {
        let content = "---\nsession_id: test-id\nagent: claude-code\ndate: 2026-05-12\nstart_time: \"2026-05-12T10:00:00+00:00\"\n---\n\nBody text.";
        let fm = parse_session_frontmatter(content).unwrap();
        assert_eq!(fm.archived, None);
        assert_eq!(fm.archived_at, None);
    }

    #[test]
    fn with_frontmatter_classification_changes_only_the_frontmatter() {
        let none = Launch::default();
        let content = "---\nsession_id: s\nsession_type: interactive\n---\n\n## Turn 1 — User (05:30)\n\nsession_type: interactive\n";
        let changed = with_frontmatter_classification(content, &none, "automated").unwrap();
        assert_eq!(
            changed,
            "---\nsession_id: s\nsession_type: automated\n---\n\n## Turn 1 — User (05:30)\n\nsession_type: interactive\n"
        );
        assert_eq!(
            parse_session_frontmatter(&changed)
                .unwrap()
                .session_type
                .as_deref(),
            Some("automated")
        );
        assert_eq!(
            with_frontmatter_classification(
                "---\r\nsession_type: interactive\r\n---\r\nbody\r\n",
                &none,
                "automated"
            )
            .as_deref(),
            Some("---\r\nsession_type: automated\r\n---\r\nbody\r\n")
        );
        assert_eq!(
            with_frontmatter_classification("---\nsession_id: s\n---\n", &none, "automated"),
            None
        );
        assert_eq!(
            with_frontmatter_classification("no frontmatter", &none, "automated"),
            None
        );
    }

    #[test]
    fn with_frontmatter_classification_writes_launch_where_render_does() {
        let launch = Launch {
            source: Some("subagent:thread_spawn".to_string()),
            client: Some("Claude \"Code\"".to_string()),
        };
        let mut session = make_session(vec![]);
        session.launch = launch.clone();
        session.session_type = "automated".to_string();
        let rendered = render_session(&session, chrono_tz::Tz::UTC);

        let written = "status: raw\nlaunch_source: \"subagent:thread_spawn\"\nlaunch_client: \"Claude \\\"Code\\\"\"\nsession_type: automated\n";
        assert!(rendered.contains(written), "{rendered}");

        // A file rendered before launch facts were recorded gains them, laid out
        // as a fresh render would be, and a stale fact is replaced.
        let older = rendered.replacen(
            written,
            "status: raw\nlaunch_source: \"exec\"\nsession_type: interactive\n",
            1,
        );
        assert_eq!(
            with_frontmatter_classification(&older, &launch, "automated").as_deref(),
            Some(rendered.as_str())
        );

        let fm = parse_session_frontmatter(&rendered).unwrap();
        assert_eq!(fm.launch(), launch);
        assert_eq!(fm.session_type.as_deref(), Some("automated"));
    }

    #[test]
    fn launch_facts_with_control_characters_read_back_from_frontmatter() {
        let mut session = make_session(vec![]);
        session.launch = Launch {
            source: Some("exec".to_string()),
            client: Some("line\nbreak\r\u{1}\ttab \\ \"q\"".to_string()),
        };
        let rendered = render_session(&session, chrono_tz::Tz::UTC);

        let fm = parse_session_frontmatter(&rendered).unwrap();
        assert_eq!(fm.launch(), session.launch);
    }

    // P49 ─ 같은 role 연속 turn 헤더 강등 (h2 → h3) 회귀 테스트
    #[test]
    fn test_consecutive_same_role_turns_use_h3_header() {
        let turns = vec![
            Turn {
                index: 0,
                role: Role::User,
                timestamp: None,
                content: "Q".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 1,
                role: Role::Assistant,
                timestamp: None,
                content: "first reply".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 2,
                role: Role::Assistant,
                timestamp: None,
                content: "more reply".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 3,
                role: Role::Assistant,
                timestamp: None,
                content: "tail".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
        ];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        assert!(md.contains("## Turn 1 — User"), "user turn keeps h2");
        assert!(
            md.contains("## Turn 2 — Assistant"),
            "first assistant turn uses h2 + role"
        );
        assert!(
            md.contains("### Turn 3"),
            "second consecutive assistant turn uses h3"
        );
        assert!(
            md.contains("### Turn 4"),
            "third consecutive assistant turn uses h3"
        );
        // role 명이 h3 헤더에는 등장하지 않음
        assert!(
            !md.contains("### Turn 3 — Assistant"),
            "h3 should omit role name"
        );
    }

    #[test]
    fn test_role_change_resets_to_h2() {
        let turns = vec![
            Turn {
                index: 0,
                role: Role::User,
                timestamp: None,
                content: "Q1".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 1,
                role: Role::Assistant,
                timestamp: None,
                content: "A1".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 2,
                role: Role::Assistant,
                timestamp: None,
                content: "A1-cont".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
            Turn {
                index: 3,
                role: Role::User,
                timestamp: None,
                content: "Q2".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            },
        ];
        let session = make_session(turns);
        let md = render_session(&session, chrono_tz::Tz::UTC);
        // role 이 다시 User 로 바뀌면 h2 + role 명 재출현
        assert!(
            md.contains("## Turn 4 — User"),
            "role change back to User must emit h2 again"
        );
    }
}

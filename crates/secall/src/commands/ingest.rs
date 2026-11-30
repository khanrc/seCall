use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use secall_core::{
    hooks::run_post_ingest_hook,
    ingest::{
        detect::{
            detect_parser, find_claude_sessions, find_codex_sessions, find_gemini_sessions,
            find_sessions_for_cwd, is_subagent_path,
        },
        AgentKind, Launch,
    },
    jobs::ProgressSink,
    search::tokenizer::create_tokenizer,
    search::{Bm25Indexer, SearchEngine},
    store::{get_default_db_path, Database, ReconcileOutcome, SessionRepo},
    vault::{config::ClassificationRule, Config, Vault},
};

use crate::output::{print_ingest_result, OutputFormat};

/// `ingest` 명령 인자 — REST DTO/Job 어댑터에서 동일 구조 사용.
///
/// P33 Task 03(REST 핸들러)에서 어댑터를 통해 사용된다.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct IngestArgs {
    pub path: Option<String>,
    pub auto: bool,
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub min_turns: usize,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub no_semantic: bool,
    /// vector embedding sub-loop 스킵 (BM25/구조 인덱싱만 수행)
    #[serde(default)]
    pub no_embed: bool,
    /// ingest 후 신규 세션을 graph에 자동 증분 추가 (기본: false)
    #[serde(default)]
    pub auto_graph: bool,
}

/// `ingest` 결과 요약 — REST 응답 / SSE Done payload용.
#[derive(Debug, Default, serde::Serialize)]
pub struct IngestOutcome {
    pub ingested: usize,
    pub skipped: usize,
    pub deferred: usize,
    pub errors: usize,
    pub skipped_min_turns: usize,
    pub hook_failures: usize,
    pub new_session_ids: Vec<String>,
    /// auto_graph로 추가된 graph 노드 수 (auto_graph=true 시에만 Some)
    pub graph_nodes_added: Option<usize>,
    /// auto_graph로 추가된 graph 엣지 수 (auto_graph=true 시에만 Some)
    pub graph_edges_added: Option<usize>,
}

#[derive(Debug, serde::Serialize)]
pub struct IngestError {
    pub path: String,
    pub session_id: Option<String>,
    pub phase: IngestPhase,
    pub message: String,
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IngestPhase {
    Detection,
    Parsing,
    DuplicateCheck,
    VaultWrite,
    Indexing,
}

pub struct IngestStats {
    pub ingested: usize,
    pub skipped: usize,
    pub deferred: usize,
    pub errors: usize,
    pub skipped_min_turns: usize,
    pub hook_failures: usize,
    pub new_session_ids: Vec<String>,
    pub error_details: Vec<IngestError>,
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    path: Option<String>,
    auto: bool,
    cwd: Option<PathBuf>,
    min_turns: usize,
    force: bool,
    no_semantic: bool,
    no_embed: bool,
    auto_graph: bool,
    format: &OutputFormat,
) -> Result<()> {
    let config = Config::load_or_default();
    let db_path = get_default_db_path();
    let db = Database::open(&db_path)?;
    let vault = Vault::new(config.vault.path.clone());
    vault.init()?;

    // Build search engine (BM25 + optional vector)
    let tok = create_tokenizer(&config.search.tokenizer)
        .map_err(|e| anyhow!("tokenizer init failed: {e}"))?;
    let vector_indexer =
        secall_core::search::vector::create_vector_indexer_for_ingest(&config, no_embed).await;
    let engine = SearchEngine::new(Bm25Indexer::new(tok), vector_indexer);

    // Collect paths to ingest
    let paths = collect_paths(path.as_deref(), auto, cwd.as_deref())?;

    if paths.is_empty() {
        println!("No sessions to ingest.");
        return Ok(());
    }

    let stats = ingest_sessions(
        &config,
        &db,
        paths,
        &engine,
        &vault,
        min_turns,
        force,
        no_semantic,
        no_embed,
        format,
        None,
    )
    .await?;

    match format {
        OutputFormat::Text => {
            if stats.ingested > 0
                || stats.skipped > 0
                || stats.deferred > 0
                || stats.errors > 0
                || stats.skipped_min_turns > 0
            {
                eprintln!(
                    "\nSummary: {} ingested, {} skipped (duplicate), {} deferred, {} errors",
                    stats.ingested, stats.skipped, stats.deferred, stats.errors
                );
                if stats.skipped_min_turns > 0 {
                    eprintln!(
                        "         {} skipped (too few turns)",
                        stats.skipped_min_turns
                    );
                }
                if stats.hook_failures > 0 {
                    eprintln!("         {} hook failure(s)", stats.hook_failures);
                }
                if !stats.error_details.is_empty() {
                    eprintln!("\nErrors:");
                    for err in &stats.error_details {
                        let phase = format!("{:?}", err.phase);
                        let loc = err.session_id.as_deref().unwrap_or(&err.path);
                        eprintln!("  [{phase}] {loc} — {}", err.message);
                    }
                }
            }
        }
        OutputFormat::Json => {
            let summary = serde_json::json!({
                "summary": {
                    "ingested": stats.ingested,
                    "skipped": stats.skipped,
                    "deferred": stats.deferred,
                    "errors": stats.errors,
                    "skipped_min_turns": stats.skipped_min_turns,
                },
                "errors": stats.error_details,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).unwrap_or_default()
            );
        }
    }

    if stats.ingested == 0 && stats.errors > 0 {
        return Err(anyhow!("all sessions failed"));
    }

    // auto_graph: 신규 세션을 graph에 증분 추가
    if auto_graph && !stats.new_session_ids.is_empty() {
        match secall_core::graph::extract::extract_for_sessions(
            &db,
            &config.vault.path,
            &stats.new_session_ids,
        ) {
            Ok(report) => {
                eprintln!(
                    "Graph: {} nodes / {} edges added for {} session(s)",
                    report.nodes_added, report.edges_added, report.sessions_processed
                );
            }
            Err(e) => {
                tracing::warn!(error = %e, "graph incremental failed");
                eprintln!("Graph incremental failed: {e}");
            }
        }
    }

    Ok(())
}

/// Progress 보고가 가능한 ingest 본체. CLI는 NoopSink, REST/Job은 BroadcastSink로 호출.
///
/// 기존 `run`이 수행하는 print 출력은 IngestOutcome 직렬화에 포함되지 않으므로
/// REST 응답에 필요한 통계만 IngestOutcome으로 반환한다. 내부 호출은 동일한
/// `ingest_sessions`를 사용하므로 핵심 로직 회귀는 발생하지 않는다.
pub async fn run_with_progress(args: IngestArgs, sink: &dyn ProgressSink) -> Result<IngestOutcome> {
    let IngestArgs {
        path,
        auto,
        cwd,
        min_turns,
        force,
        no_semantic,
        no_embed,
        auto_graph,
    } = args;

    let config = Config::load_or_default();
    let db_path = get_default_db_path();
    let db = Database::open(&db_path)?;
    let vault = Vault::new(config.vault.path.clone());
    vault.init()?;

    let tok = create_tokenizer(&config.search.tokenizer)
        .map_err(|e| anyhow!("tokenizer init failed: {e}"))?;
    let vector_indexer =
        secall_core::search::vector::create_vector_indexer_for_ingest(&config, no_embed).await;
    let engine = SearchEngine::new(Bm25Indexer::new(tok), vector_indexer);

    // ── detect phase ──
    sink.phase_start("detect").await;
    let paths = collect_paths(path.as_deref(), auto, cwd.as_deref())?;
    sink.message(&format!("Detected {} session file(s).", paths.len()))
        .await;
    sink.phase_complete("detect", Some(serde_json::json!({ "count": paths.len() })))
        .await;

    if paths.is_empty() {
        return Ok(IngestOutcome::default());
    }

    // ── parse_and_insert phase ──
    sink.phase_start("parse_and_insert").await;
    // P36 — cancel check before entering long inner loop
    if sink.is_cancelled() {
        sink.message("취소 요청 — 부분 결과로 종료합니다 (detect phase 완료)")
            .await;
        return Ok(IngestOutcome::default());
    }
    let stats = ingest_sessions(
        &config,
        &db,
        paths,
        &engine,
        &vault,
        min_turns,
        force,
        no_semantic,
        no_embed,
        &OutputFormat::Text,
        Some(sink),
    )
    .await?;
    sink.message(&format!(
        "{} ingested, {} skipped, {} deferred, {} errors.",
        stats.ingested, stats.skipped, stats.deferred, stats.errors
    ))
    .await;
    sink.phase_complete(
        "parse_and_insert",
        Some(serde_json::json!({
            "ingested": stats.ingested,
            "skipped": stats.skipped,
                    "deferred": stats.deferred,
            "errors": stats.errors,
        })),
    )
    .await;

    if stats.ingested == 0 && stats.errors > 0 {
        return Err(anyhow!("all sessions failed"));
    }

    let mut outcome = IngestOutcome {
        ingested: stats.ingested,
        skipped: stats.skipped,
        deferred: stats.deferred,
        errors: stats.errors,
        skipped_min_turns: stats.skipped_min_turns,
        hook_failures: stats.hook_failures,
        new_session_ids: stats.new_session_ids,
        graph_nodes_added: None,
        graph_edges_added: None,
    };

    // P36 — cancel check between parse_and_insert and graph phase
    if sink.is_cancelled() {
        sink.message("취소 요청 — 부분 결과로 종료합니다 (parse_and_insert phase 완료)")
            .await;
        return Ok(outcome);
    }

    // ── graph phase (auto_graph) ──
    if auto_graph && !outcome.new_session_ids.is_empty() {
        sink.phase_start("graph").await;
        match secall_core::graph::extract::extract_for_sessions(
            &db,
            &config.vault.path,
            &outcome.new_session_ids,
        ) {
            Ok(report) => {
                sink.message(&format!(
                    "graph: {} nodes / {} edges added ({} sessions processed).",
                    report.nodes_added, report.edges_added, report.sessions_processed
                ))
                .await;
                outcome.graph_nodes_added = Some(report.nodes_added);
                outcome.graph_edges_added = Some(report.edges_added);
                sink.phase_complete(
                    "graph",
                    Some(serde_json::json!({
                        "nodes_added": report.nodes_added,
                        "edges_added": report.edges_added,
                        "sessions_processed": report.sessions_processed,
                    })),
                )
                .await;
            }
            Err(e) => {
                tracing::warn!(error = %e, "graph incremental failed");
                sink.message(&format!("graph incremental failed: {e}"))
                    .await;
                sink.phase_complete("graph", Some(serde_json::json!({ "error": e.to_string() })))
                    .await;
            }
        }
    }

    Ok(outcome)
}

/// ingest 핵심 로직 — sync.rs에서도 재사용
///
/// P36 — `sink` 가 `Some` 이면 file 단위 루프 시작과 vector/semantic sub-loop
/// 시작 지점에서 `is_cancelled()` 폴링하여 부분 누적 통계로 early return 한다.
/// CLI 경로(NoopSink) 는 항상 `false` 반환이므로 동작 변화 없음.
#[allow(clippy::too_many_arguments)]
pub async fn ingest_sessions(
    config: &Config,
    db: &Database,
    paths: Vec<PathBuf>,
    engine: &SearchEngine,
    vault: &Vault,
    min_turns: usize,
    force: bool,
    no_semantic: bool,
    no_embed: bool,
    format: &OutputFormat,
    sink: Option<&dyn ProgressSink>,
) -> Result<IngestStats> {
    let mut ingested = 0usize;
    let mut skipped = 0usize;
    let mut deferred = 0usize;
    let mut errors = 0usize;
    let mut skipped_min_turns = 0usize;
    let mut hook_failures = 0usize;
    let mut new_session_ids: Vec<String> = Vec::new();
    let mut error_details: Vec<IngestError> = Vec::new();

    // BM25/vault 완료 후 벡터 임베딩을 일괄 처리하기 위한 수집 목록.
    let mut vector_tasks: Vec<secall_core::ingest::Session> = Vec::new();

    // Single-active-model invariant: if the embedding model changed since the
    // last pass, the stored vectors are from the old space and must be cleared
    // before any new embed (dimension-guard + turn-incremental skip both assume
    // one model). Runs once here, before the per-file loop. The sanctioned
    // rebuild path is `secall embed --all`; this keeps the incremental daemon
    // self-healing if the model is switched without a manual full re-embed.
    // Ingest never authorizes a destructive model-switch wipe (allow_wipe=false)
    // — that is `secall embed --allow-model-switch`'s job. If the store holds a
    // different model (backend switched or fell back), reconcile refuses and we
    // skip embedding for this pass so mixed-model vectors are never sealed; BM25
    // and structure indexing still run.
    let mut embed_this_run = !no_embed;
    if embed_this_run {
        if let Some(model) = engine.vector_model_name() {
            if db.reconcile_vector_model(model, false)? == ReconcileOutcome::Refused {
                tracing::error!(
                    active_model = model,
                    "vector store holds a different embedding model — skipping embedding \
                     this ingest pass. Run `secall embed --allow-model-switch` to re-embed."
                );
                embed_this_run = false;
            }
        }
    }

    let compiled_rules = compile_classification_rules(config)?;

    let total_paths = paths.len();
    for (path_idx, session_path) in paths.iter().enumerate() {
        // P36 — cancel check at top of file loop (safe: no DB tx open)
        if let Some(s) = sink {
            if s.is_cancelled() {
                s.message(&format!(
                    "취소 요청 — {}/{} 파일까지 처리 후 종료합니다",
                    path_idx, total_paths
                ))
                .await;
                return Ok(IngestStats {
                    ingested,
                    skipped,
                    deferred,
                    errors,
                    skipped_min_turns,
                    hook_failures,
                    new_session_ids,
                    error_details,
                });
            }
            if total_paths > 0 {
                s.progress((path_idx as f32) / (total_paths as f32)).await;
            }
        }
        ingest_path(
            config,
            &compiled_rules,
            db,
            engine,
            vault,
            session_path,
            format,
            min_turns,
            force,
            &mut ingested,
            &mut skipped,
            &mut deferred,
            &mut errors,
            &mut skipped_min_turns,
            &mut new_session_ids,
            &mut vector_tasks,
            &mut error_details,
            &mut hook_failures,
        );
    }

    // 벡터 인덱싱 일괄 처리 (BM25/vault와 분리하여 체감 속도 개선)
    if !embed_this_run && !vector_tasks.is_empty() {
        // Not embedding this pass — either --no-embed, or a Refused reconcile
        // (model mismatch / fallback) disabled it above. Release the collected
        // Session handles either way before the longer semantic / wiki phase.
        if no_embed {
            eprintln!(
                "Skipping vector embedding for {} session(s) (--no-embed)",
                vector_tasks.len()
            );
        }
        vector_tasks.clear();
    }
    if embed_this_run && !vector_tasks.is_empty() {
        let cancelled = embed_vector_tasks(
            config,
            db,
            engine,
            &vector_tasks,
            &mut error_details,
            &mut errors,
            sink,
        )
        .await;
        if cancelled {
            return Ok(IngestStats {
                ingested,
                skipped,
                deferred,
                errors,
                skipped_min_turns,
                hook_failures,
                new_session_ids,
                error_details,
            });
        }
        // P47 — embed 단계 끝나면 Ollama embedding 모델을 즉시 unload
        unload_ollama_embed_model(config).await;
    }

    // 시맨틱 엣지 추출 (graph build 경유 아닌 ingest 직접 연동)
    let semantic_enabled = config.graph.semantic
        && config.graph.semantic_backend != "disabled"
        && config.embedding.backend != "none"
        && !no_semantic
        && !new_session_ids.is_empty();
    if semantic_enabled {
        // 임베딩 모델 unload — P37 Task 01: helper 로 분리하여 graph::run_rebuild 와 공유
        unload_embedding_model_if_needed(config).await;
        let cancelled = extract_semantic_edges_batch(config, db, &new_session_ids, sink).await;
        if cancelled {
            return Ok(IngestStats {
                ingested,
                skipped,
                deferred,
                errors,
                skipped_min_turns,
                hook_failures,
                new_session_ids,
                error_details,
            });
        }
    }

    Ok(IngestStats {
        ingested,
        skipped,
        deferred,
        errors,
        skipped_min_turns,
        hook_failures,
        new_session_ids,
        error_details,
    })
}

/// 분류 규칙(`config.ingest.classification.rules`)을 한 번만 컴파일.
///
/// regex 컴파일 실패 또는 조건이 하나도 없는 룰은 fast-fail.
pub(crate) fn compile_classification_rules(config: &Config) -> Result<Vec<CompiledRule>> {
    config
        .ingest
        .classification
        .rules
        .iter()
        .map(CompiledRule::compile)
        .collect()
}

/// 소스 파일의 `(size, mtime_secs)` 스냅샷. stat 실패 시 `None` (#13).
pub(crate) fn source_file_meta(path: &Path) -> Option<(i64, i64)> {
    let m = std::fs::metadata(path).ok()?;
    let mtime = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Some((m.len() as i64, mtime))
}

/// 마지막 ingest 스냅샷(`stored`) 대비 현재 파일(`current`)이 바뀌었으면 true (#13).
/// 스냅샷이 없거나(최초/legacy row) 지금 stat 불가면 재인제스트(true)로 본다.
/// CC jsonl 은 append-only 라 size 단조증가 → size 비교만으로 robust.
fn source_changed(stored: Option<(i64, i64)>, current: Option<(i64, i64)>) -> bool {
    match (stored, current) {
        (Some(a), Some(b)) => a != b,
        _ => true,
    }
}

/// 단일 경로의 detect/parse/ingest_single_session 처리.
///
/// ClaudeAi/ChatGpt 는 `parse_all()` 1:N 경로, 그 외는 파일 이름 힌트(Codex
/// rollout 은 이름 속 UUID, 나머지는 stem)로 중복 체크 후 `parse()` 1:1 경로. 카운터/에러 누적 모두 `&mut` 로 받음.
#[allow(clippy::too_many_arguments)]
fn ingest_path(
    config: &Config,
    compiled_rules: &[CompiledRule],
    db: &Database,
    engine: &SearchEngine,
    vault: &Vault,
    session_path: &Path,
    format: &OutputFormat,
    min_turns: usize,
    force: bool,
    ingested: &mut usize,
    skipped: &mut usize,
    deferred: &mut usize,
    errors: &mut usize,
    skipped_min_turns: &mut usize,
    new_session_ids: &mut Vec<String>,
    vector_tasks: &mut Vec<secall_core::ingest::Session>,
    error_details: &mut Vec<IngestError>,
    hook_failures: &mut usize,
) {
    // detect_parser()를 한 번 호출 — 포맷 탐지와 라우팅을 동시에 결정
    let parser = match detect_parser(session_path) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(path = %session_path.display(), error = %e, "failed to detect session format");
            error_details.push(IngestError {
                path: session_path.display().to_string(),
                session_id: None,
                phase: IngestPhase::Detection,
                message: e.to_string(),
            });
            *errors += 1;
            return;
        }
    };

    // ClaudeAiParser는 항상 parse_all() 경로 (1:N)
    // agent_kind()로 판단하여 포맷·인코딩 방식과 무관하게 정확히 라우팅
    if parser.agent_kind() == AgentKind::ClaudeAi || parser.agent_kind() == AgentKind::ChatGpt {
        match parser.parse_all(session_path) {
            Ok(sessions) => {
                eprintln!(
                    "Parsed {} conversations from {}",
                    sessions.len(),
                    session_path.display()
                );
                for session in sessions {
                    ingest_single_session(
                        config,
                        compiled_rules,
                        db,
                        engine,
                        vault,
                        session,
                        format,
                        min_turns,
                        force,
                        ingested,
                        skipped,
                        errors,
                        skipped_min_turns,
                        new_session_ids,
                        vector_tasks,
                        error_details,
                        hook_failures,
                    );
                }
            }
            Err(e) => {
                tracing::warn!(path = %session_path.display(), error = %e, "failed to parse multi-session file");
                error_details.push(IngestError {
                    path: session_path.display().to_string(),
                    session_id: None,
                    phase: IngestPhase::Parsing,
                    message: e.to_string(),
                });
                *errors += 1;
            }
        }
        return;
    }

    // 소스 파일 (size, mtime) 스냅샷 — 변경 감지(재인제스트 판정) + ingest 후 기록 (#13).
    let file_meta = source_file_meta(session_path);

    // Quick duplicate check on the session the file is named after (skipped
    // under --force). It runs before the Codex source fingerprint, which reads
    // the whole file, so an unchanged rollout is skipped on its size and mtime.
    let hint = if force {
        None
    } else {
        session_id_hint(parser.agent_kind(), session_path)
    };
    if let Some(session_id_hint) = hint.as_deref() {
        match db.session_exists(session_id_hint) {
            Ok(true) => {
                // 소스 파일이 마지막 ingest 이후 변경됐으면(size/mtime) 재인제스트.
                // 기존 end_time-IS-NULL 휴리스틱은 sweep 간격보다 긴 CC 세션을
                // 영구히 truncate 했다 — CC 파서가 end_time 을 항상 박아 "closed"
                // 로 보였기 때문 (#13).
                let stored = db.get_source_meta(session_id_hint).unwrap_or(None);
                if source_changed(stored, file_meta) {
                    // Source grew (CC/codex/gemini JSONLs are append-only). Do NOT
                    // delete here — fall through to parse + ingest_single_session,
                    // which re-indexes turn-incrementally (new turns only) and
                    // preserves existing turn_vectors. Deleting the whole session
                    // on every append is what wiped vectors under `--no-embed`
                    // and caused the oscillating coverage in #1592. The genuine
                    // full-rebuild cases (compaction, `--force`) still delete,
                    // inside ingest_single_session.
                    tracing::debug!(
                        session = session_id_hint,
                        "re-ingesting changed session (incremental)"
                    );
                } else if has_vault_markdown(db, &config.vault.path, session_id_hint) {
                    *skipped += 1;
                    return;
                }
                // Unchanged but its Markdown is gone: ingest_single_session
                // renders it again.
            }
            Ok(false) => {}
            Err(e) => {
                tracing::warn!(path = %session_path.display(), error = %e, "DB check failed, skipping");
                error_details.push(IngestError {
                    path: session_path.display().to_string(),
                    session_id: None,
                    phase: IngestPhase::DuplicateCheck,
                    message: e.to_string(),
                });
                *errors += 1;
                return;
            }
        }
    }

    let fingerprint = if parser.agent_kind() == AgentKind::Codex {
        match prepare_codex_source(db, session_path, force) {
            Ok((fingerprint, cached)) => {
                if cached {
                    *deferred += 1;
                    return;
                }
                Some(fingerprint)
            }
            Err(e) => {
                record_source_failure(session_path, e, errors, error_details);
                return;
            }
        }
    } else {
        None
    };

    match parser.parse(session_path) {
        Ok(session) => {
            let sid = session.id.clone();
            let outcome = ingest_single_session(
                config,
                compiled_rules,
                db,
                engine,
                vault,
                session,
                format,
                min_turns,
                force,
                ingested,
                skipped,
                errors,
                skipped_min_turns,
                new_session_ids,
                vector_tasks,
                error_details,
                hook_failures,
            );
            // 변경 감지 기준 갱신 (#13). Advance the source snapshot only on
            // Complete. Failed must not advance (the next sweep would see the
            // source "unchanged", skip, and seal the failure). SkippedForeign must
            // not advance either: `sid` is a foreign id (the parent's, for a
            // sidechain), so recording this file's meta under it would corrupt the
            // parent's change detection (#1607). A same-identity skip (min_turns /
            // noise) is Complete and still advances (its UPDATE is a 0-row no-op
            // when there's no session row). Recording it also takes a row first
            // built from vault Markdown away from `secall sync`'s refresh.
            if matches!(outcome, SessionOutcome::Complete) {
                if let Some((size, mtime)) = file_meta {
                    if let Err(e) = db.record_ingested_source(&sid, size, mtime) {
                        tracing::warn!(session = %sid, "failed to record source meta: {}", e);
                    }
                }
            }
        }
        Err(e) => match deferral_reason(&e) {
            Some(reason) => {
                let result = (|| -> Result<()> {
                    let fingerprint = fingerprint.as_ref().expect("Codex source fingerprint");
                    // A concurrent append must not seal content the parser never saw.
                    if fingerprint.still_matches(session_path)? {
                        db.defer_source(fingerprint, reason)?;
                    }
                    Ok(())
                })();
                match result {
                    Ok(()) => *deferred += 1,
                    Err(e) => record_source_failure(session_path, e, errors, error_details),
                }
            }
            None => {
                tracing::warn!(path = %session_path.display(), error = %e, "failed to parse session file");
                error_details.push(IngestError {
                    path: session_path.display().to_string(),
                    session_id: None,
                    phase: IngestPhase::Parsing,
                    message: e.to_string(),
                });
                *errors += 1;
            }
        },
    }
}

fn deferral_reason(error: &secall_core::error::SecallError) -> Option<&'static str> {
    let secall_core::error::SecallError::Parse { source, .. } = error else {
        return None;
    };
    source
        .downcast_ref::<secall_core::ingest::codex::DeferredRollout>()
        .map(|deferral| deferral.reason())
}

/// The session a file is named after, for the duplicate check that runs before
/// any read of its content. A Codex rollout carries its session's UUID in its
/// name (`rollout-<time>-<uuid>`); any other file is checked under its stem.
fn session_id_hint(agent: AgentKind, path: &Path) -> Option<String> {
    if agent == AgentKind::Codex {
        if let Some(ids) = secall_core::ingest::codex::rollout_file_ids(path) {
            return Some(ids.rollout_id.to_string());
        }
    }
    path.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
}

fn prepare_codex_source(
    db: &Database,
    path: &Path,
    force: bool,
) -> Result<(
    secall_core::store::deferred_source_repo::SourceFingerprint,
    bool,
)> {
    use secall_core::store::deferred_source_repo::SourceFingerprint;
    let fingerprint = SourceFingerprint::read(path, secall_core::ingest::codex::parser_revision())?;
    let cached = !force && db.is_deferred_source(&fingerprint)?;
    if !cached {
        db.clear_deferred_source(&fingerprint)?;
    }
    Ok((fingerprint, cached))
}

fn record_source_failure(
    path: &Path,
    error: anyhow::Error,
    errors: &mut usize,
    details: &mut Vec<IngestError>,
) {
    tracing::warn!(path = %path.display(), %error, "failed to track deferred source");
    *errors += 1;
    details.push(IngestError {
        path: path.display().to_string(),
        session_id: None,
        phase: IngestPhase::Parsing,
        message: error.to_string(),
    });
}

/// 수집된 벡터 task 를 일괄 임베딩. 취소 시 `true` 반환 (caller 가 early return).
///
/// P36 — sub-loop 진입 시점에 cancel 폴링. 기존 메시지/카운터 의미 동일.
async fn embed_vector_tasks(
    config: &Config,
    db: &Database,
    engine: &SearchEngine,
    vector_tasks: &[secall_core::ingest::Session],
    error_details: &mut Vec<IngestError>,
    errors: &mut usize,
    sink: Option<&dyn ProgressSink>,
) -> bool {
    let total = vector_tasks.len();
    eprintln!("Embedding {total} session(s)...");
    let tz = config.timezone();
    for (i, session) in vector_tasks.iter().enumerate() {
        // P36 — cancel check at top of embedding sub-loop
        if let Some(s) = sink {
            if s.is_cancelled() {
                s.message(&format!(
                    "취소 요청 — embedding {}/{} 후 종료합니다",
                    i, total
                ))
                .await;
                return true;
            }
        }
        let short = &session.id[..8.min(session.id.len())];
        eprintln!(
            "  [{}/{total}] {short} ({} turns)",
            i + 1,
            session.turns.len()
        );
        if let Err(e) = engine.index_session_vectors(db, session, tz).await {
            tracing::warn!(session = &session.id[..8.min(session.id.len())], error = %e, "vector embedding failed");
            error_details.push(IngestError {
                path: String::new(),
                session_id: Some(session.id.clone()),
                phase: IngestPhase::Indexing,
                message: e.to_string(),
            });
            *errors += 1;
        }
    }
    false
}

/// 신규 세션들의 시맨틱 엣지 일괄 추출. 취소 시 `true` 반환.
///
/// 호출 전 caller 가 semantic_enabled 가드와 embedding 모델 unload 수행.
async fn extract_semantic_edges_batch(
    config: &Config,
    db: &Database,
    new_session_ids: &[String],
    sink: Option<&dyn ProgressSink>,
) -> bool {
    eprintln!(
        "Extracting semantic edges for {} session(s)...",
        new_session_ids.len()
    );
    let total_sem = new_session_ids.len();
    // P37 rework — graph rebuild 와 동일하게 sub-loop 진입 시 timestamp 한 번 계산.
    // 성공한 세션마다 같은 값으로 `semantic_extracted_at` 갱신 → 새 세션도
    // `--retry-failed` 후속 실행 시 NULL 로 잡히지 않도록 한다.
    let semantic_now_secs = chrono::Utc::now().timestamp();
    for (sem_idx, session_id) in new_session_ids.iter().enumerate() {
        // P36 — cancel check at top of semantic loop (before LLM-ish call)
        if let Some(s) = sink {
            if s.is_cancelled() {
                s.message(&format!(
                    "취소 요청 — semantic {}/{} 후 종료합니다",
                    sem_idx, total_sem
                ))
                .await;
                return true;
            }
        }
        let short = &session_id[..8.min(session_id.len())];
        // P37 Task 01: 단일 세션 helper 로 추출 (rebuild 경로와 동일 helper).
        // 동작 변경 없음 — 기존 tracing::warn/debug 메시지 그대로 보존.
        match extract_one_session_semantic(db, config, session_id).await {
            ExtractOneResult::Extracted(n) => {
                tracing::debug!(session = short, edges = n, "semantic edges extracted");
                // P37 rework — 추출 성공 세션은 timestamp 갱신.
                // graph rebuild 경로(graph.rs:280) 와 동일 동작 → ingest 후 NULL 로 남지 않음.
                // 갱신 실패는 자가 치유 (다음 retry-failed 가 다시 처리) — warn 만 남김.
                if let Err(e) = db.update_semantic_extracted_at(session_id, semantic_now_secs) {
                    tracing::warn!(
                        session = short,
                        error = %e,
                        "failed to update semantic_extracted_at"
                    );
                }
            }
            ExtractOneResult::Skipped(reason) => {
                tracing::debug!(session = short, "semantic extraction skipped: {}", reason)
            }
            ExtractOneResult::Failed(e) => {
                tracing::warn!(session = short, "semantic extraction skipped: {}", e)
            }
        }
    }
    false
}

/// P37 Task 01 — 단일 세션 시맨틱 엣지 추출 결과.
///
/// `ingest::ingest_sessions` 의 시맨틱 sub-loop 와
/// `graph::run_rebuild` 가 동일 helper 를 사용하기 위한 공통 반환 타입.
pub enum ExtractOneResult {
    /// 추출 성공. payload 는 새로 저장된 엣지 수.
    Extracted(usize),
    /// vault 파일 누락/파싱 실패 등으로 추출 자체를 시도하지 않음.
    /// reason 은 사용자/로그에 노출 가능한 짧은 설명.
    Skipped(String),
    /// 추출 시도했지만 LLM/DB 등 외부 호출 실패.
    Failed(anyhow::Error),
}

/// P37 Task 01 — 단일 세션의 시맨틱 엣지를 추출한다.
///
/// ingest 와 graph rebuild 가 공유하는 helper. vault 마크다운을 읽어
/// frontmatter + body 를 파싱하고 `extract_and_store` 호출.
/// 동작 변경 없음 — 기존 ingest 시맨틱 sub-loop 의 분기 의미를 그대로 옮김.
pub async fn extract_one_session_semantic(
    db: &Database,
    config: &Config,
    session_id: &str,
) -> ExtractOneResult {
    let short = &session_id[..8.min(session_id.len())];

    let vault_path_opt = match db.get_session_vault_path(session_id) {
        Ok(vp) => vp,
        Err(e) => {
            tracing::warn!(session = short, "DB error reading vault path: {}", e);
            return ExtractOneResult::Skipped(format!("DB error reading vault path: {e}"));
        }
    };

    let md_path = match vault_path_opt {
        Some(vp) => config.vault.path.join(&vp),
        None => {
            tracing::debug!(
                session = short,
                "no vault path, skipping semantic extraction"
            );
            return ExtractOneResult::Skipped("no vault path".to_string());
        }
    };

    let content = match std::fs::read_to_string(&md_path) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(session = short, "failed to read vault file: {}", e);
            return ExtractOneResult::Skipped(format!("failed to read vault file: {e}"));
        }
    };

    let fm = match secall_core::ingest::markdown::parse_session_frontmatter(&content) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(session = short, "failed to parse frontmatter: {}", e);
            return ExtractOneResult::Skipped(format!("failed to parse frontmatter: {e}"));
        }
    };

    let body = secall_core::ingest::markdown::extract_body_text(&content);
    match secall_core::graph::semantic::extract_and_store(db, &config.graph, &fm, &body).await {
        Ok(n) => ExtractOneResult::Extracted(n),
        Err(e) => ExtractOneResult::Failed(anyhow::anyhow!(e)),
    }
}

/// P37 Task 01 — 시맨틱 추출 직전 임베딩 모델 unload.
///
/// 16GB 시스템에서 bge-m3(임베딩) 와 gemma4(LLM) 동시 로드 시
/// OOM 위험을 줄이기 위해 시맨틱 backend 가 ollama 인 경우에만 발사.
/// ingest 와 graph rebuild 둘 다 진입 시점에 한 번 호출한다.
pub async fn unload_embedding_model_if_needed(config: &Config) {
    if config.embedding.backend != "ollama" || config.graph.semantic_backend != "ollama" {
        return;
    }
    let embed_model = config.embedding.ollama_model.as_deref().unwrap_or("bge-m3");
    let ollama_url = config
        .embedding
        .ollama_url
        .as_deref()
        .unwrap_or("http://localhost:11434");
    let unload_url = format!("{}/api/generate", ollama_url.trim_end_matches('/'));
    let body = serde_json::json!({"model": embed_model, "keep_alive": 0});
    match secall_core::http_post_json(&unload_url, &body).await {
        Ok(_) => tracing::debug!(
            model = embed_model,
            "unloaded embedding model before semantic extraction"
        ),
        Err(e) => tracing::debug!(model = embed_model, "embedding model unload skipped: {}", e),
    }
}

/// P47 — embed 단계 종료 후 Ollama embedding 모델 즉시 unload.
/// graph semantic 단계 진입 여부와 무관하게 ollama 백엔드 사용 시 항상 호출.
/// cloud / ort / openvino / openai 는 keep_alive 개념이 없으므로 early return.
pub async fn unload_ollama_embed_model(config: &Config) {
    if config.embedding.backend != "ollama" {
        return;
    }
    let embed_model = config.embedding.ollama_model.as_deref().unwrap_or("bge-m3");
    let ollama_url = config
        .embedding
        .ollama_url
        .as_deref()
        .unwrap_or("http://localhost:11434");
    let unload_url = format!("{}/api/generate", ollama_url.trim_end_matches('/'));
    let body = serde_json::json!({"model": embed_model, "keep_alive": 0});
    if let Err(e) = secall_core::http_post_json(&unload_url, &body).await {
        tracing::debug!(model = embed_model, error = %e, "embed model unload skipped");
    } else {
        tracing::debug!(model = embed_model, "unloaded embedding model after ingest");
    }
}

/// What classification rules match a session on.
pub(crate) struct ClassifyInput<'a> {
    /// The first user turn a harness did not inject; empty when there is none.
    pub first_user_content: &'a str,
    pub project: Option<&'a str>,
    pub launch: &'a Launch,
}

/// A classification rule with its regexes compiled. It matches a session when
/// every condition it names holds.
pub(crate) struct CompiledRule {
    pattern: Option<regex::Regex>,
    project: Option<String>,
    launch_source: Option<regex::Regex>,
    launch_client: Option<regex::Regex>,
    session_type: String,
}

impl CompiledRule {
    fn compile(rule: &ClassificationRule) -> Result<Self> {
        let regex = |key: &str, pattern: &Option<String>| {
            pattern
                .as_deref()
                .map(|pattern| {
                    regex::Regex::new(pattern)
                        .map_err(|e| anyhow!("invalid {key} regex {pattern:?}: {e}"))
                })
                .transpose()
        };
        let compiled = Self {
            pattern: regex("pattern", &rule.pattern)?,
            project: rule.project.clone(),
            launch_source: regex("launch_source", &rule.launch_source)?,
            launch_client: regex("launch_client", &rule.launch_client)?,
            session_type: rule.session_type.clone(),
        };
        if compiled.pattern.is_none()
            && compiled.project.is_none()
            && compiled.launch_source.is_none()
            && compiled.launch_client.is_none()
        {
            return Err(anyhow!(
                "classification rule names no condition (pattern, project, launch_source, or launch_client) (session_type: {:?})",
                rule.session_type
            ));
        }
        Ok(compiled)
    }

    fn matches(&self, input: &ClassifyInput) -> bool {
        // A fact the session lacks fails the condition on it.
        let fact = |condition: &Option<regex::Regex>, value: Option<&str>| {
            condition
                .as_ref()
                .map_or(true, |re| value.is_some_and(|value| re.is_match(value)))
        };
        self.pattern
            .as_ref()
            .map_or(true, |re| re.is_match(input.first_user_content))
            && self
                .project
                .as_deref()
                .map_or(true, |project| input.project == Some(project))
            && fact(&self.launch_source, input.launch.source.as_deref())
            && fact(&self.launch_client, input.launch.client.as_deref())
    }
}

/// The type of the first rule matching the session, or `default_type`.
pub(crate) fn apply_classification(
    compiled_rules: &[CompiledRule],
    input: &ClassifyInput,
    default_type: &str,
) -> String {
    compiled_rules
        .iter()
        .find(|rule| rule.matches(input))
        .map_or_else(
            || default_type.to_string(),
            |rule| rule.session_type.clone(),
        )
}

/// How to re-ingest a session that already exists in the DB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReingestAction {
    /// No new turns on an append-only log — skip.
    Skip,
    /// Append-only growth: index the new turns, preserve existing rows/vectors.
    Incremental,
    /// Delete + rebuild: huge turn jump (compaction/renumber), a shrink, or a
    /// non-append-only agent whose file is rewritten wholesale (Gemini).
    FullRebuild,
}

/// Result of `ingest_single_session`, used by the caller to gate whether to
/// advance the source-file `(size, mtime)` snapshot. A failed ingest must NOT
/// advance it: otherwise the next sweep sees the source "unchanged", skips the
/// session, and the failure is sealed (its appended turns stay unindexed until
/// the next append, or forever if it was the last). #1592 removed the
/// delete-first path that used to self-heal this; this gate replaces it.
enum SessionOutcome {
    /// Indexed, or a deliberate skip of a session that OWNS its id (noise /
    /// min_turns / no new turns) — the source snapshot may be recorded.
    Complete,
    /// A failure occurred — do not record the snapshot; the next sweep retries.
    Failed,
    /// Skipped a file that does not own its parsed id — a subagent sidechain
    /// (borrows the PARENT's sessionId) or an empty/journal transcript. The
    /// snapshot must NOT be recorded: keyed by the parsed id it would stamp the
    /// parent's row with this file's `(size, mtime)`, corrupting the parent's
    /// change detection. There is no own row to record against anyway. (#1607)
    SkippedForeign,
}

/// Decide how to re-ingest an existing session given its agent, the freshly
/// parsed turn count, and the turn count already in the DB.
///
/// Only append-only agents (Claude Code / Codex JSONL) take the incremental
/// fast-path — their already-indexed turns are immutable, so new turns can be
/// added without wiping vectors (#1592). Any agent whose session file is
/// rewritten wholesale (Gemini writes a single `session-*.json`) must rebuild,
/// as must a shrink or a compaction-scale jump, so stale rows are never sealed.
fn decide_reingest(agent: &AgentKind, parsed: usize, db_turn_count: usize) -> ReingestAction {
    let append_only = matches!(agent, AgentKind::ClaudeCode | AgentKind::Codex);
    // Correctness for append-only agents rests on the invariant that
    // already-indexed turns are immutable (CC/codex only ever *append* JSONL
    // lines) — we deliberately do NOT handle in-place rewrites of earlier turns,
    // which those formats don't produce. The huge-jump guard below is therefore
    // not a correctness gate but a conservative catch for the one way an
    // "append-only" file can still betray that invariant: a session id reused for
    // a wholly different transcript, or a compaction that renumbers turns. The
    // thresholds are heuristic, not measured — `> db+10` ignores small appends,
    // `> db*2` requires the growth to also more-than-double the count, so only a
    // large *and* proportionally huge jump forces a rebuild; ordinary growth
    // stays on the cheap incremental path. Getting this wrong only costs an
    // unnecessary full rebuild (wasted work, never incorrect).
    if parsed > db_turn_count + 10 && parsed > db_turn_count * 2 {
        ReingestAction::FullRebuild
    } else if append_only && parsed > db_turn_count {
        ReingestAction::Incremental
    } else if append_only && parsed == db_turn_count {
        ReingestAction::Skip
    } else {
        // shrink (parsed < db_turn_count) or a non-append-only agent
        ReingestAction::FullRebuild
    }
}

/// 단일 Session을 vault + BM25 + 벡터 목록에 ingest
#[allow(clippy::too_many_arguments)]
fn ingest_single_session(
    config: &Config,
    compiled_rules: &[CompiledRule],
    db: &Database,
    engine: &SearchEngine,
    vault: &Vault,
    mut session: secall_core::ingest::Session,
    format: &OutputFormat,
    min_turns: usize,
    force: bool,
    ingested: &mut usize,
    skipped: &mut usize,
    errors: &mut usize,
    skipped_min_turns: &mut usize,
    new_session_ids: &mut Vec<String>,
    vector_tasks: &mut Vec<secall_core::ingest::Session>,
    error_details: &mut Vec<IngestError>,
    hook_failures: &mut usize,
) -> SessionOutcome {
    // Contract-robust guard (logan-cha/log#1607): skip files that aren't an
    // indexable standalone conversation — empty transcripts (workflow journals)
    // and subagent sidechains (carry the parent's sessionId). Intrinsic to the
    // parsed content, so it holds even if the `subagents/` path pre-filter is
    // bypassed or CC renames that subtree.
    if let Some(reason) = secall_core::ingest::subagent_skip_reason(&session) {
        tracing::debug!(
            session = &session.id,
            reason,
            "skipping non-indexable session"
        );
        *skipped += 1;
        return SessionOutcome::SkippedForeign;
    }

    // P49: TMPDIR / secall 자기참조 노이즈 세션 차단
    if let Some(reason) = secall_core::ingest::is_noise_session(&session) {
        tracing::info!(
            session = &session.id,
            cwd = ?session.cwd,
            reason = reason,
            "skipping noise session"
        );
        *skipped += 1;
        return SessionOutcome::Complete;
    }

    // 턴 수 필터 — min_turns > 0 이면 짧은 세션 skip
    if min_turns > 0 && session.turns.len() < min_turns {
        *skipped_min_turns += 1;
        return SessionOutcome::Complete;
    }

    session.session_type = apply_classification(
        compiled_rules,
        &ClassifyInput {
            first_user_content: secall_core::ingest::first_real_user_turn(&session.turns)
                .map(|t| t.content.as_str())
                .unwrap_or(""),
            project: session.project.as_deref(),
            launch: &session.launch,
        },
        &config.ingest.classification.default,
    );

    // 실제 session.id 기준 중복 체크 (--force 시 기존 데이터 삭제 후 재삽입)
    // compact 후 turn 수가 크게 증가한 경우 자동 재인제스트.
    // `was_new` gates the vault-md cleanup below: on a BM25 failure we only
    // delete the md we just created for a *new* session — never a re-ingest's
    // pre-existing (and possibly already-pushed) md.
    let mut was_new = false;
    match db.session_exists(&session.id) {
        Ok(true) if !force => {
            // DB turn 수와 파싱된 turn 수 비교 — compact 이후 turn 누락 감지
            let db_turn_count = match db.count_turns_for_session(&session.id) {
                Ok(count) => count,
                Err(e) => {
                    tracing::warn!(session = &session.id, error = %e, "failed to count turns, skipping");
                    *skipped += 1;
                    // DB error, not a real skip — don't advance source_meta so
                    // the next sweep retries instead of sealing it.
                    return SessionOutcome::Failed;
                }
            };
            let parsed = session.turns.len();
            match decide_reingest(&session.agent, parsed, db_turn_count) {
                ReingestAction::FullRebuild => {
                    // Huge turn jump (compaction / renumber), a shrink, or a
                    // non-append-only agent (e.g. Gemini rewrites the whole
                    // session file) — existing turns may have changed, so a full
                    // delete + rebuild is the only way to avoid sealing stale
                    // turns/FTS/vectors.
                    tracing::info!(
                        session = &session.id,
                        db_turns = db_turn_count,
                        parsed_turns = parsed,
                        "re-ingesting session (full rebuild)"
                    );
                    if let Err(e) = db.delete_session_full(&session.id) {
                        tracing::warn!(session = &session.id, error = %e, "failed to delete session for re-ingest");
                        *errors += 1;
                        return SessionOutcome::Failed;
                    }
                    // fall through — rebuild from scratch
                }
                ReingestAction::Incremental => {
                    // Append-growth on an append-only log (the common, hot path).
                    // Fall through WITHOUT deleting — index_session_bm25 inserts
                    // just the new turns/FTS (INSERT OR IGNORE + newly-inserted
                    // gate) while the embed pass fills only the new chunks
                    // (get_session_chunk_keys), so existing turn_vectors are
                    // preserved. Deleting here is what wiped vectors on every
                    // append and caused the oscillating coverage in #1592.
                    //
                    // This assumes already-indexed turns are immutable — true for
                    // CC/codex append-only JSONL. The one gap: a boundary turn
                    // captured mid-write (a single assistant message split across
                    // JSONL lines by message.id) can stay partial until the next
                    // full rebuild (compaction/--force), since INSERT OR IGNORE
                    // won't update it. That is a bounded, low-probability recall
                    // gap on a single turn — accepted, not worked around.
                    tracing::debug!(
                        session = &session.id,
                        db_turns = db_turn_count,
                        parsed_turns = parsed,
                        "incrementally re-indexing appended turns"
                    );
                    // fall through — incremental re-index, no delete
                }
                ReingestAction::Skip if has_vault_markdown(db, &config.vault.path, &session.id) => {
                    // No new turns on an append-only log — only mtime or the
                    // in-progress last turn changed; nothing to index now.
                    *skipped += 1;
                    return SessionOutcome::Complete;
                }
                ReingestAction::Skip => {
                    // Its Markdown is gone, e.g. overwritten by a session an
                    // earlier release gave the same file name. Render it again;
                    // the indexes take no new turns.
                    tracing::info!(session = &session.id, "re-rendering missing vault Markdown");
                    // fall through — vault write, no delete
                }
            }
        }
        Ok(true) => {
            // --force: 기존 세션 데이터 삭제 (turns, vectors 포함)
            if let Err(e) = db.delete_session_full(&session.id) {
                tracing::warn!(session = &session.id, error = %e, "failed to delete existing session for --force");
                error_details.push(IngestError {
                    path: String::new(),
                    session_id: Some(session.id.clone()),
                    phase: IngestPhase::DuplicateCheck,
                    message: e.to_string(),
                });
                *errors += 1;
                return SessionOutcome::Failed;
            }
            tracing::info!(
                session = &session.id,
                "deleted existing session for re-ingest"
            );
        }
        Ok(false) => {
            was_new = true;
        }
        Err(e) => {
            tracing::warn!(session = &session.id, error = %e, "DB check failed, skipping");
            error_details.push(IngestError {
                path: String::new(),
                session_id: Some(session.id.clone()),
                phase: IngestPhase::DuplicateCheck,
                message: e.to_string(),
            });
            *errors += 1;
            return SessionOutcome::Failed;
        }
    }

    // 1. vault 파일 쓰기
    let tz = config.timezone();
    let rel_path = match vault.write_session(&session, tz) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(session = &session.id, error = %e, "vault write failed");
            error_details.push(IngestError {
                path: String::new(),
                session_id: Some(session.id.clone()),
                phase: IngestPhase::VaultWrite,
                message: e.to_string(),
            });
            *errors += 1;
            return SessionOutcome::Failed;
        }
    };

    let vault_path_str = rel_path.to_string_lossy().to_string();

    // 2. BM25 인덱싱 + vault_path 저장 (트랜잭션)
    let bm25_result = db.with_transaction(|| {
        let stats = engine.index_session_bm25(db, &session)?;
        db.update_session_vault_path(&session.id, &vault_path_str)?;
        Ok(stats)
    });

    let index_stats = match bm25_result {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(session = &session.id, error = %e, "indexing failed, rolling back");
            // Only clean up the md for a brand-new session (this pass created it
            // and nothing else references it yet). For a re-ingest (was_new=false)
            // leave it: on the incremental path the BM25 rollback kept the prior
            // turns, so deleting the md would strand a populated DB and propagate
            // the deletion via sync; on a full-rebuild the DB rows are already
            // gone, so the md is a harmless orphan the next sweep rewrites. Either
            // way source_meta isn't advanced, so the next sweep re-ingests/re-syncs.
            if was_new {
                if let Err(rm_err) = std::fs::remove_file(config.vault.path.join(&rel_path)) {
                    tracing::warn!(error = %rm_err, "failed to cleanup vault file");
                }
            }
            error_details.push(IngestError {
                path: String::new(),
                session_id: Some(session.id.clone()),
                phase: IngestPhase::Indexing,
                message: e.to_string(),
            });
            *errors += 1;
            return SessionOutcome::Failed;
        }
    };

    let abs_path = config.vault.path.join(&rel_path);
    print_ingest_result(&session, &abs_path, &index_stats, format);
    *ingested += 1;
    new_session_ids.push(session.id.clone());

    if let Err(e) = run_post_ingest_hook(config, &session, &abs_path, tz) {
        tracing::warn!(session = &session.id[..8.min(session.id.len())], error = %e, "post-ingest hook failed");
        *hook_failures += 1;
    }

    // 3. 벡터 임베딩을 위해 수집 (skip_embed_types에 포함된 session_type은 제외)
    let skip_embed = config
        .ingest
        .classification
        .skip_embed_types
        .contains(&session.session_type);
    if !skip_embed {
        vector_tasks.push(session);
    }

    SessionOutcome::Complete
}

/// Whether the session's vault Markdown is where its row says. A failed
/// lookup counts as present, so a database error never re-renders sessions.
fn has_vault_markdown(db: &Database, vault_root: &Path, session_id: &str) -> bool {
    match db.get_session_vault_path(session_id) {
        Ok(Some(path)) if !path.is_empty() => vault_root.join(path).is_file(),
        Ok(_) => false,
        Err(e) => {
            tracing::warn!(session = session_id, error = %e, "vault path lookup failed");
            true
        }
    }
}

fn collect_paths(path: Option<&str>, auto: bool, cwd: Option<&Path>) -> Result<Vec<PathBuf>> {
    if auto {
        if let Some(cwd) = cwd {
            find_sessions_for_cwd(cwd)
        } else {
            // Collect sessions from all supported agents
            let mut paths = find_claude_sessions(None)?;
            paths.extend(find_codex_sessions(None)?);
            paths.extend(find_gemini_sessions(None)?);
            Ok(paths)
        }
    } else if let Some(p) = path {
        let pb = PathBuf::from(p);
        // A subagent sidechain path carries the parent's sessionId; ingesting it
        // as the parent wipes+rebuilds the parent row (see is_subagent_path). The
        // directory enumerators skip it, but a direct file path (e.g. a
        // `**/*.jsonl` catchup glob) reaches here unfiltered — skip it here too.
        if is_subagent_path(&pb) {
            return Ok(Vec::new());
        }
        if pb.is_file() {
            Ok(vec![pb])
        } else if pb.is_dir() {
            let mut paths = find_claude_sessions(Some(&pb))?;
            paths.extend(find_codex_sessions(Some(&pb))?);
            paths.extend(find_gemini_sessions(Some(&pb))?);
            Ok(paths)
        } else if pb.is_absolute() || p.contains('/') || pb.extension().is_some() {
            // 경로 구문을 가지지만 존재하지 않는 경우 → 그대로 전달해 Detection 단계에서 에러 리포트 생성
            Ok(vec![pb])
        } else {
            // 확장자/슬래시 없는 짧은 문자열 → 세션 ID로 조회
            find_session_by_id(p)
        }
    } else {
        Err(anyhow!("Provide a path, session ID, or use --auto"))
    }
}

fn find_session_by_id(id: &str) -> Result<Vec<PathBuf>> {
    let base = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".claude")
        .join("projects");

    if !base.exists() {
        return Ok(Vec::new());
    }

    let mut found = Vec::new();
    for entry in walkdir::WalkDir::new(&base)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        let p = entry.path();
        if is_subagent_path(p) {
            continue;
        }
        if p.extension().map(|e| e == "jsonl").unwrap_or(false) {
            let stem = p.file_stem().unwrap_or_default().to_string_lossy();
            if stem == id
                || stem.starts_with(&format!("{id}_"))
                || stem.starts_with(&format!("{id}-"))
            {
                found.push(p.to_path_buf());
            }
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_changed_detects_growth_and_skips_unchanged() {
        // 최초/legacy row (스냅샷 없음) → 재인제스트
        assert!(source_changed(None, Some((100, 10))));
        // 동일 (size, mtime) → skip
        assert!(!source_changed(Some((100, 10)), Some((100, 10))));
        // CC append-only: size 증가 → 재인제스트 (truncation 버그 케이스)
        assert!(source_changed(Some((100, 10)), Some((250, 10))));
        // 같은 size 라도 mtime 변경 → 재인제스트
        assert!(source_changed(Some((100, 10)), Some((100, 20))));
        // 지금 stat 불가 → 보수적으로 재인제스트
        assert!(source_changed(Some((100, 10)), None));
    }

    #[test]
    fn test_decide_reingest_append_only_agents() {
        use ReingestAction::*;
        // Append-only agents (CC/codex): new turns → incremental, same → skip,
        // shrink → full rebuild, compaction-scale jump → full rebuild.
        for agent in [AgentKind::ClaudeCode, AgentKind::Codex] {
            assert_eq!(decide_reingest(&agent, 30, 25), Incremental);
            assert_eq!(decide_reingest(&agent, 25, 25), Skip);
            assert_eq!(decide_reingest(&agent, 20, 25), FullRebuild);
            // > db+10 && > db*2
            assert_eq!(decide_reingest(&agent, 60, 25), FullRebuild);
            // grew but not past the 2× compaction threshold → still incremental
            assert_eq!(decide_reingest(&agent, 40, 25), Incremental);
            // from an empty/zombie row, any turns are new → incremental
            assert_eq!(decide_reingest(&agent, 5, 0), Incremental);
        }
    }

    #[test]
    fn test_decide_reingest_non_append_agents_always_rebuild() {
        use ReingestAction::*;
        // Agents whose session file is rewritten wholesale (Gemini, Claude.ai /
        // ChatGPT exports) or whose append-safety is unverified (OpenCode) never
        // take the incremental fast-path — existing turns may change, so rebuild
        // on any change to avoid sealing stale rows.
        for agent in [
            AgentKind::GeminiCli,
            AgentKind::GeminiWeb,
            AgentKind::ClaudeAi,
            AgentKind::ChatGpt,
            AgentKind::OpenCode,
        ] {
            assert_eq!(decide_reingest(&agent, 30, 25), FullRebuild);
            assert_eq!(decide_reingest(&agent, 25, 25), FullRebuild);
            assert_eq!(decide_reingest(&agent, 20, 25), FullRebuild);
        }
    }

    fn rule(
        pattern: Option<&str>,
        project: Option<&str>,
        launch_source: Option<&str>,
        session_type: &str,
    ) -> CompiledRule {
        CompiledRule::compile(&ClassificationRule {
            pattern: pattern.map(str::to_string),
            project: project.map(str::to_string),
            launch_source: launch_source.map(str::to_string),
            launch_client: None,
            session_type: session_type.to_string(),
        })
        .unwrap()
    }

    fn pattern_rules(patterns: &[(&str, &str)]) -> Vec<CompiledRule> {
        patterns
            .iter()
            .map(|(p, t)| rule(Some(p), None, None, t))
            .collect()
    }

    fn project_rules(projects: &[(&str, &str)]) -> Vec<CompiledRule> {
        projects
            .iter()
            .map(|(p, t)| rule(None, Some(p), None, t))
            .collect()
    }

    const NO_LAUNCH: Launch = Launch {
        source: None,
        client: None,
    };

    fn input<'a>(first_user_content: &'a str, project: Option<&'a str>) -> ClassifyInput<'a> {
        ClassifyInput {
            first_user_content,
            project,
            launch: &NO_LAUNCH,
        }
    }

    #[test]
    fn test_matches_first_rule() {
        let r = pattern_rules(&[("^\\[자동화\\]", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("[자동화] 월간 보고", None), "interactive"),
            "automated"
        );
    }

    #[test]
    fn test_matches_second_rule() {
        let r = pattern_rules(&[("^\\[자동화\\]", "automated"), ("^# Wiki", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("# Wiki Update", None), "interactive"),
            "automated"
        );
    }

    #[test]
    fn test_no_match_uses_default() {
        let r = pattern_rules(&[("^\\[자동화\\]", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("일반 질문입니다", None), "interactive"),
            "interactive"
        );
    }

    #[test]
    fn test_empty_rules_returns_default() {
        assert_eq!(
            apply_classification(&[], &input("아무 내용", None), "interactive"),
            "interactive"
        );
    }

    #[test]
    fn test_empty_content() {
        let r = pattern_rules(&[("^\\[자동화\\]", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("", None), "interactive"),
            "interactive"
        );
    }

    #[test]
    fn test_first_match_wins() {
        let r = pattern_rules(&[("test", "type-a"), ("test", "type-b")]);
        assert_eq!(
            apply_classification(&r, &input("test content", None), "default"),
            "type-a"
        );
    }

    #[test]
    fn test_project_rule_matches() {
        let r = project_rules(&[("macbook", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("아무 내용", Some("macbook")), "interactive"),
            "automated"
        );
    }

    #[test]
    fn test_project_rule_no_match() {
        let r = project_rules(&[("macbook", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("아무 내용", Some("otherproject")), "interactive"),
            "interactive"
        );
    }

    #[test]
    fn test_project_rule_no_project_field() {
        let r = project_rules(&[("macbook", "automated")]);
        assert_eq!(
            apply_classification(&r, &input("아무 내용", None), "interactive"),
            "interactive"
        );
    }

    #[test]
    fn test_mixed_rules_project_wins_first() {
        let r = vec![
            rule(None, Some("macbook"), None, "automated"),
            rule(Some("^\\[자동화\\]"), None, None, "automated"),
        ];
        // project 규칙이 앞에 있으므로 macbook 프로젝트는 project 규칙으로 먼저 매칭
        assert_eq!(
            apply_classification(&r, &input("일반 내용", Some("macbook")), "interactive"),
            "automated"
        );
    }

    #[test]
    fn launch_rule_matches_the_recorded_fact_only() {
        let r = vec![rule(None, None, Some("^(exec|subagent:)"), "automated")];
        let classify = |source: Option<&str>| {
            let launch = Launch {
                source: source.map(str::to_string),
                client: None,
            };
            apply_classification(
                &r,
                &ClassifyInput {
                    first_user_content: "Review this diff",
                    project: None,
                    launch: &launch,
                },
                "interactive",
            )
        };
        assert_eq!(classify(Some("exec")), "automated");
        assert_eq!(classify(Some("subagent:thread_spawn")), "automated");
        assert_eq!(classify(Some("cli")), "interactive");
        assert_eq!(classify(None), "interactive", "no fact, no match");
    }

    #[test]
    fn rule_conditions_must_all_hold() {
        let r = vec![rule(Some("^Review"), None, Some("^exec$"), "code_review")];
        let exec = Launch {
            source: Some("exec".to_string()),
            client: None,
        };
        let classify = |content: &str, launch: &Launch| {
            apply_classification(
                &r,
                &ClassifyInput {
                    first_user_content: content,
                    project: None,
                    launch,
                },
                "interactive",
            )
        };
        assert_eq!(classify("Review this diff", &exec), "code_review");
        assert_eq!(classify("Review this diff", &NO_LAUNCH), "interactive");
        assert_eq!(classify("Explain this diff", &exec), "interactive");
    }

    #[test]
    fn compile_rejects_a_rule_without_conditions_or_with_a_bad_regex() {
        let mut bare = ClassificationRule {
            pattern: None,
            project: None,
            launch_source: None,
            launch_client: None,
            session_type: "automated".to_string(),
        };
        assert!(CompiledRule::compile(&bare).is_err());
        bare.launch_client = Some("(".to_string());
        assert!(CompiledRule::compile(&bare).is_err());
        bare.launch_client = Some("^Claude Code$".to_string());
        assert!(CompiledRule::compile(&bare).is_ok());
    }
}

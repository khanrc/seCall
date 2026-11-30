/// Vector indexer using SQLite BLOB storage + in-memory KNN search.
///
/// Note: sqlite-vec 0.1.10-alpha.3 has a C compilation issue on the current
/// macOS environment (Darwin 25.4, arm64). We use BLOB-based storage with
/// in-memory cosine similarity as a fallback. This is functionally equivalent
/// for MVP scale (< 100k chunks).
use std::path::Path;

use anyhow::{anyhow, Result};

use super::bm25::{IndexStats, SearchFilters, SearchResult, SessionMeta};
use super::chunker::{chunk_session, chunking_signature};
use super::embedding::{Embedder, OllamaEmbedder, OpenAIEmbedder, OrtEmbedder};
use super::model_manager::{default_model_path, ModelManager};
#[cfg(not(target_os = "windows"))]
use super::vector_file::{vector_file_path, VectorFileReader};
use crate::ingest::Session;
use crate::store::db::Database;
#[cfg(not(target_os = "windows"))]
use crate::store::vector_repo::cosine_distance;
use crate::store::{SessionRepo, VectorRepo};
use crate::vault::config::Config;

/// 임베딩 벡터에 NaN 또는 Inf가 포함되어 있는지 확인
fn has_invalid_values(embedding: &[f32]) -> bool {
    embedding.iter().any(|v| v.is_nan() || v.is_infinite())
}

/// Chunks committed per write transaction in the embed pass. Bounds how long any
/// single transaction holds the WAL write lock so it never outlasts busy_timeout
/// under writer contention — a whole-session transaction rolled back large
/// sessions indefinitely (logan-cha/log#1590).
const COMMIT_BATCH_CHUNKS: usize = 128;

#[derive(Debug)]
pub struct VectorRow {
    pub rowid: i64,
    pub distance: f32,
    pub session_id: String,
    pub turn_index: u32,
    pub chunk_seq: u32,
}

pub struct VectorIndexer {
    embedder: Box<dyn Embedder>,
    /// Read-only vector file for search. None (and any search the file cannot
    /// serve) falls back to the BLOB linear scan. Indexers that write vectors
    /// never carry one; `secall embed` syncs the file after its pass.
    #[cfg(not(target_os = "windows"))]
    vector_file: Option<VectorFileReader>,
    batch_size: usize,
    /// e5-style prefixes (dragonkue). Empty for bge-m3. Applied symmetrically:
    /// passage_prefix on indexed chunks, query_prefix on search queries.
    query_prefix: String,
    passage_prefix: String,
    /// True when this indexer is a degraded fallback (ORT failed → Ollama), not
    /// the configured backend. A fallback carries a different model name, so it
    /// must never trigger a destructive vector-store reconcile — see
    /// `reconcile_vector_model` and the embed entrypoint.
    is_fallback: bool,
    /// Session types that get no vectors (`[embedding] include_automated`).
    skipped_session_types: Vec<String>,
}

impl VectorIndexer {
    pub fn new(embedder: Box<dyn Embedder>) -> Self {
        VectorIndexer {
            embedder,
            #[cfg(not(target_os = "windows"))]
            vector_file: None,
            batch_size: 32,
            query_prefix: String::new(),
            passage_prefix: String::new(),
            is_fallback: false,
            skipped_session_types: Vec::new(),
        }
    }

    /// Mark this indexer as a degraded fallback (see `is_fallback`).
    pub fn as_fallback(mut self) -> Self {
        self.is_fallback = true;
        self
    }

    /// Whether this indexer is a degraded fallback rather than the configured
    /// backend. The embed entrypoint refuses to authorize a model-switch wipe
    /// for a fallback indexer.
    pub fn is_fallback(&self) -> bool {
        self.is_fallback
    }

    /// Set the e5 query/passage prefixes. Empty strings are a no-op (bge-m3).
    pub fn with_prefixes(mut self, query_prefix: impl Into<String>, passage_prefix: impl Into<String>) -> Self {
        self.query_prefix = query_prefix.into();
        self.passage_prefix = passage_prefix.into();
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Give sessions of these types no vectors.
    pub fn skipping_session_types(mut self, session_types: Vec<String>) -> Self {
        self.skipped_session_types = session_types;
        self
    }

    /// The session types this indexer gives no vectors.
    pub fn skipped_session_types(&self) -> &[String] {
        &self.skipped_session_types
    }

    /// Whether the stored session takes vectors; `None` when its row is gone.
    /// Reads the row rather than `Session::session_type`: ingest recomputes the
    /// type from the current rules, but the row keeps the stored classification.
    fn takes_vectors(&self, db: &Database, session_id: &str) -> Result<Option<bool>> {
        Ok(db
            .stored_session_type(session_id)?
            .map(|session_type| !self.skipped_session_types.contains(&session_type)))
    }

    /// The active embedding model's name (model-dir basename for ORT, provider
    /// model id otherwise). Used to reconcile the vector store's single-model
    /// invariant before an embed pass.
    pub fn model_name(&self) -> &str {
        self.embedder.model_name()
    }

    /// The embedding dimension, or 0 when the backend cannot tell.
    pub fn dimensions(&self) -> usize {
        self.embedder.dimensions()
    }

    /// Sessions that [`Self::check_pending`] has to look at: every session
    /// that takes vectors, except those it already found complete under this
    /// model and chunking.
    pub fn sessions_to_check(&self, db: &Database) -> Result<Vec<String>> {
        Ok(db.sessions_to_check_for_embedding(
            &self.skipped_session_types,
            self.model_name(),
            &chunking_signature(),
        )?)
    }

    /// Whether the session has a chunk without a vector. `secall embed` asks
    /// this before embedding, so its `[i/total]` progress counts real work.
    ///
    /// Answering means loading the session and re-chunking every turn, so a
    /// session found complete is recorded in `embed_complete` and left out of
    /// [`Self::sessions_to_check`] until a trigger drops the record.
    ///
    /// The check reads one snapshot without the write lock, which a large
    /// session would hold for seconds while it is tokenized. If another
    /// connection commits before the record is written, the record is refused
    /// with a busy error. A caller that keeps such a session queued embeds
    /// whatever changed, and the next scan checks it again; a write after the
    /// record is caught by its trigger.
    pub fn check_pending(
        &self,
        db: &Database,
        session_id: &str,
        tz: chrono_tz::Tz,
    ) -> Result<bool> {
        Ok(db.with_snapshot_transaction(|| {
            // A skipped type takes no vectors, and a deleted session has none
            // to take; neither is recorded.
            if self.takes_vectors(db, session_id)? != Some(true) {
                return Ok(false);
            }
            let session = db.get_session_for_embedding(session_id)?;
            let existing_keys = db.get_session_chunk_keys(session_id)?;
            let pending = chunk_session(&session, tz)
                .iter()
                .any(|c| !existing_keys.contains(&(c.turn_index, c.seq)));
            if !pending {
                // An older binary may have created `turn_vectors`, without its
                // trigger, after this process opened the database.
                db.ensure_embed_complete()?;
                db.mark_embed_complete(session_id, self.model_name(), &chunking_signature())?;
            }
            Ok(pending)
        })?)
    }

    /// Index a session's vectors, turn-incrementally.
    ///
    /// Skips chunks whose `(turn_index, chunk_seq)` already exists in
    /// `turn_vectors` for this session, and INSERTs only the missing ones.
    /// No DELETE step — already-embedded turns are preserved across calls,
    /// so partial commits from prior failures get healed without re-embedding
    /// the entire session. Re-running with no input changes is a no-op.
    ///
    /// Callers that need a wholesale rebuild (e.g. model change) should call
    /// `db.delete_session_vectors(session_id)` first.
    pub async fn index_session(
        &self,
        db: &Database,
        session: &Session,
        tz: chrono_tz::Tz,
    ) -> Result<IndexStats> {
        if self.takes_vectors(db, &session.id)? == Some(false) {
            return Ok(IndexStats::default());
        }
        let all_chunks = chunk_session(session, tz);

        // Ensure vector table exists
        db.init_vector_table()?;

        // Filter out chunks already embedded for this session.
        let existing_keys = db.get_session_chunk_keys(&session.id)?;
        let pending_chunks: Vec<&super::chunker::Chunk> = all_chunks
            .iter()
            .filter(|c| !existing_keys.contains(&(c.turn_index, c.seq)))
            .collect();

        if pending_chunks.is_empty() {
            return Ok(IndexStats::default());
        }

        // Phase 1: 임베딩 계산 — 트랜잭션 밖에서 수행 (CPU 시간 동안 DB lock 없음).
        // passage_prefix (e5 "passage: ") is prepended here; empty for bge-m3.
        let prefixed_texts: Vec<String> = pending_chunks
            .iter()
            .map(|c| format!("{}{}", self.passage_prefix, c.text))
            .collect();
        let texts: Vec<&str> = prefixed_texts.iter().map(|s| s.as_str()).collect();
        let batch_size = self.batch_size;
        let mut embeddings: Vec<Option<Vec<f32>>> = vec![None; pending_chunks.len()];
        let mut embed_errors = 0usize;

        for (batch_idx, text_batch) in texts.chunks(batch_size).enumerate() {
            match self.embedder.embed_batch(text_batch).await {
                Ok(batch_embeddings) => {
                    for (i, emb) in batch_embeddings.into_iter().enumerate() {
                        let idx = batch_idx * batch_size + i;
                        if has_invalid_values(&emb) {
                            tracing::warn!(
                                session_id = %session.id,
                                chunk_idx = idx,
                                "NaN/Inf in embedding, skipping chunk"
                            );
                            embed_errors += 1;
                        } else {
                            embeddings[idx] = Some(emb);
                        }
                    }
                }
                Err(e) => {
                    // 배치 실패 → 개별 재시도
                    tracing::warn!(
                        error = %e,
                        batch = batch_idx,
                        "batch embed failed, retrying individually"
                    );
                    for (i, text) in text_batch.iter().enumerate() {
                        let idx = batch_idx * batch_size + i;
                        match self.embedder.embed(text).await {
                            Ok(emb) if !has_invalid_values(&emb) => {
                                embeddings[idx] = Some(emb);
                            }
                            Ok(_) => {
                                tracing::warn!(
                                    session_id = %session.id,
                                    chunk_idx = idx,
                                    "NaN/Inf in individual embed, skipping"
                                );
                                embed_errors += 1;
                            }
                            Err(e2) => {
                                tracing::warn!(
                                    session_id = %session.id,
                                    chunk_idx = idx,
                                    error = %e2,
                                    "individual embed failed, skipping"
                                );
                                embed_errors += 1;
                            }
                        }
                    }
                }
            }
        }

        // 유효한 임베딩이 하나도 없으면 실패, 부분 성공은 허용 — 나머지는 다음
        // cycle에서 turn-incremental하게 채워진다.
        let valid_count = embeddings.iter().filter(|e| e.is_some()).count();
        if valid_count == 0 && !pending_chunks.is_empty() {
            return Err(anyhow::anyhow!(
                "session {} embedding completely failed: 0/{} chunks embedded",
                &session.id,
                pending_chunks.len()
            ));
        }

        if embed_errors > 0 {
            tracing::warn!(
                session_id = %session.id,
                embedded = valid_count,
                skipped = embed_errors,
                pending = pending_chunks.len(),
                total = all_chunks.len(),
                "partial embedding — some chunks skipped (will retry next cycle)"
            );
        }

        // Phase 2: INSERT only (no DELETE) — already-embedded chunks are preserved,
        // so a partial commit only leaves the remainder for the next call
        // (turn-incremental). Committed in bounded batches: a whole-session
        // transaction on a large session outlasts busy_timeout under writer
        // contention and the entire session rolls back to 0 vectors, permanently
        // (logan-cha/log#1590). Per-batch transactions stay short (busy_timeout
        // always covers them), and a lost race costs one batch — the committed
        // batches survive and the session advances every cycle.
        let embedded: Vec<(&super::chunker::Chunk, &Vec<f32>)> = pending_chunks
            .iter()
            .zip(embeddings.iter())
            .filter_map(|(chunk, emb)| emb.as_ref().map(|e| (*chunk, e)))
            .collect();

        let mut chunks_embedded = 0usize;
        for batch in embedded.chunks(COMMIT_BATCH_CHUNKS) {
            let mut inserted = 0usize;
            // Re-check inside the write transaction that the session exists and
            // still takes vectors. A concurrent delete_session_full (rebuild /
            // --force) between batches must not leave later batches orphaned
            // against a deleted session (turn_vectors has no sessions FK). Both
            // are BEGIN IMMEDIATE, so they serialize: if the delete won, we skip
            // (its wipe already removed our earlier batches); if we win, the
            // delete then wipes what we wrote. No orphans. A concurrent classify
            // into a skipped type stops later batches the same way; the next
            // `secall embed` removes the earlier ones.
            // Residual (out of scope, self-healing on next rebuild): a delete+
            // reinsert of the same id in this gap can attach this run's stale
            // vectors to the rebuilt session — closing that needs a per-session
            // generation token, not just a presence check (logan-cha/log#1605).
            let still_takes_vectors = db.with_transaction(|| {
                if self.takes_vectors(db, &session.id)? != Some(true) {
                    return Ok(false);
                }
                for &(chunk, embedding) in batch {
                    // None → an identical chunk row already existed (idempotent insert).
                    if db
                        .insert_vector(
                            embedding,
                            &chunk.session_id,
                            chunk.turn_index,
                            chunk.seq,
                            self.embedder.model_name(),
                        )?
                        .is_some()
                    {
                        inserted += 1;
                    }
                }
                Ok(true)
            })?; // A batch error (lock timeout, dimension/disk failure) propagates:
                 // batches already committed persist in their own transactions and
                 // the next cycle resumes the remainder — no silent partial success.
            if !still_takes_vectors {
                break;
            }
            chunks_embedded += inserted;
        }

        Ok(IndexStats {
            chunks_embedded,
            ..Default::default()
        })
    }

    pub async fn search(
        &self,
        db: &Database,
        query: &str,
        limit: usize,
        filters: &SearchFilters,
        candidate_session_ids: Option<&[String]>,
    ) -> Result<Vec<SearchResult>> {
        let query_embedding = self.embed_query(query).await?;
        // Shares the vector-file path with callers that embed the query themselves.
        self.search_with_embedding(db, &query_embedding, limit, filters, candidate_session_ids)
    }

    /// Embed a query string without DB access (safe to call before locking DB mutex).
    pub async fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
        // query_prefix (e5 "query: ") prepended; empty for bge-m3.
        if self.query_prefix.is_empty() {
            self.embedder.embed(query).await
        } else {
            self.embedder
                .embed(&format!("{}{}", self.query_prefix, query))
                .await
        }
    }

    /// Search vectors using a pre-computed embedding (sync, no async needed).
    pub fn search_with_embedding(
        &self,
        db: &Database,
        embedding: &[f32],
        limit: usize,
        filters: &SearchFilters,
        candidate_session_ids: Option<&[String]>,
    ) -> anyhow::Result<Vec<SearchResult>> {
        #[cfg(not(target_os = "windows"))]
        if candidate_session_ids.is_none() {
            if let Some(results) = self.search_vector_file(db, embedding, limit, filters)? {
                return Ok(results);
            }
        }

        // BLOB 선형 스캔 fallback
        let window = limit.saturating_mul(CANDIDATES_PER_RESULT);
        let rows = db.search_vectors(embedding, window, candidate_session_ids)?;
        let mut results: Vec<SearchResult> = rows
            .into_iter()
            .filter_map(|row| {
                let meta = db.get_session_meta(&row.session_id).ok()?;
                if !passes_filters(&meta, filters) {
                    return None;
                }
                // P89 (#100): snippet 은 batch 로 채움 (Gemini PR #101: N+1 회피).
                Some(SearchResult {
                    session_id: row.session_id,
                    turn_index: row.turn_index,
                    score: 1.0 - row.distance as f64,
                    bm25_score: None,
                    vector_score: Some(1.0 - row.distance as f64),
                    snippet: String::new(),
                    metadata: meta,
                })
            })
            .take(limit)
            .collect();
        fill_snippets(db, &mut results);
        Ok(results)
    }

    /// Search the vector file, plus the vectors stored since it was written,
    /// or `None` when the file cannot serve the query and the caller should
    /// scan the stored vectors instead.
    #[cfg(not(target_os = "windows"))]
    fn search_vector_file(
        &self,
        db: &Database,
        embedding: &[f32],
        limit: usize,
        filters: &SearchFilters,
    ) -> anyhow::Result<Option<Vec<SearchResult>>> {
        let Some(reader) = self.vector_file.as_ref() else {
            return Ok(None);
        };
        let window = limit.saturating_mul(CANDIDATES_PER_RESULT);
        let Some(found) = reader.search(embedding, window) else {
            return Ok(None);
        };
        // Vectors embedded since the last sync (an embed run in progress) are
        // not in the file until the sync that ends the run: score them from
        // the database.
        let mut hits = found.hits;
        hits.extend(nearest_stored_after(
            db,
            self.model_name(),
            found.newest_key,
            embedding,
            window,
        )?);
        hits.sort_by(|a, b| a.1.total_cmp(&b.1));
        hits.truncate(window);
        let exhausted = hits.len() < window;

        let resolved = resolve_hits(db, hits, limit, filters)?;
        // Keys of vectors deleted since the last sync are still in the file and
        // take window slots. When the results come up short, live vectors just
        // past the window may belong in them; the scan's window holds only live
        // vectors, so it reaches them.
        if resolved.results.len() < limit && resolved.skipped > 0 && !exhausted {
            tracing::info!(
                skipped = resolved.skipped,
                limit,
                "deleted vectors crowd the vector file window, falling back to BLOB scan"
            );
            return Ok(None);
        }
        let mut results = resolved.results;
        fill_snippets(db, &mut results);
        Ok(Some(results))
    }
}

/// Candidates a vector search ranks per requested result. Results are the
/// nearest candidates that pass the filters, so a window wider than the limit
/// keeps sessions the filters exclude from crowding out the rest.
const CANDIDATES_PER_RESULT: usize = 32;

#[cfg(not(target_os = "windows"))]
struct ResolvedHits {
    results: Vec<SearchResult>,
    /// Hits whose vector row is gone: deleted since the file was written.
    skipped: usize,
}

/// Turn `(vector id, distance)` hits, nearest first, into at most `limit`
/// results that pass `filters`. Snippets stay empty for the caller to fill.
#[cfg(not(target_os = "windows"))]
fn resolve_hits(
    db: &Database,
    hits: Vec<(u64, f32)>,
    limit: usize,
    filters: &SearchFilters,
) -> anyhow::Result<ResolvedHits> {
    let mut resolved = ResolvedHits {
        results: Vec::with_capacity(limit),
        skipped: 0,
    };
    for (key, distance) in hits {
        if resolved.results.len() == limit {
            break;
        }
        let (session_id, turn_index, _chunk_seq) = match db.get_vector_meta(key as i64) {
            Ok(row) => row,
            Err(e) if is_missing_row(&e) => {
                resolved.skipped += 1;
                continue;
            }
            Err(e) => return Err(e),
        };
        let Ok(meta) = db.get_session_meta(&session_id) else {
            continue;
        };
        if passes_filters(&meta, filters) {
            resolved.results.push(SearchResult {
                session_id,
                turn_index,
                score: 1.0 - distance as f64,
                bm25_score: None,
                vector_score: Some(1.0 - distance as f64),
                snippet: String::new(),
                metadata: meta,
            });
        }
    }
    Ok(resolved)
}

#[cfg(not(target_os = "windows"))]
fn is_missing_row(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<rusqlite::Error>(),
        Some(rusqlite::Error::QueryReturnedNoRows)
    )
}

/// P89 (#100, Gemini PR #101): vector 결과들의 snippet 을 단일 batch 쿼리로 채운다.
/// turn content 앞부분 (200자) 을 snippet 으로 사용. 누락/실패는 빈 문자열 유지.
fn fill_snippets(db: &Database, results: &mut [SearchResult]) {
    if results.is_empty() {
        return;
    }
    let keys: Vec<(String, u32)> = results
        .iter()
        .map(|r| (r.session_id.clone(), r.turn_index))
        .collect();
    let contents = match db.get_turn_contents(&keys) {
        Ok(m) => m,
        Err(_) => return, // 조회 실패 시 snippet 빈 채로 graceful
    };
    for r in results.iter_mut() {
        if let Some(content) = contents.get(&(r.session_id.clone(), r.turn_index)) {
            r.snippet = super::bm25::extract_snippet(content, "", 200);
        }
    }
}

/// Check whether a session's metadata satisfies project/agent/date filters.
pub fn passes_filters(meta: &SessionMeta, filters: &SearchFilters) -> bool {
    if !filters.include_archived && meta.is_archived {
        return false;
    }
    if let Some(proj) = &filters.project {
        if meta.project.as_deref() != Some(proj.as_str()) {
            return false;
        }
    }
    if let Some(ag) = &filters.agent {
        if meta.agent != *ag {
            return false;
        }
    }
    // Date comparison against "YYYY-MM-DD" in meta.date
    if filters.since.is_some() || filters.until.is_some() {
        if let Ok(date) = chrono::NaiveDate::parse_from_str(&meta.date, "%Y-%m-%d") {
            if let Some(since) = filters.since {
                if date < since.date_naive() {
                    return false;
                }
            }
            if let Some(until) = filters.until {
                if date >= until.date_naive() {
                    return false;
                }
            }
        }
    }
    if !filters.exclude_session_types.is_empty()
        && filters.exclude_session_types.contains(&meta.session_type)
    {
        return false;
    }
    true
}

/// What an embedder is loaded for. It sets the ORT session pool size: each
/// session holds its own copy of the model for the life of the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedderRole {
    /// Embeds one short query per request (MCP, web, `secall recall`).
    Search,
    /// Embeds chunks of several sessions at once (`secall embed`, ingest).
    Write,
}

/// ORT session pool size for `role`: `[embedding].search_pool_size` (default 1)
/// for search, `[embedding].pool_size` (default from RAM) for writing.
fn resolve_pool_size(config: &crate::vault::config::Config, role: EmbedderRole) -> usize {
    match role {
        EmbedderRole::Search => config.embedding.search_pool_size.unwrap_or(1),
        EmbedderRole::Write => config.embedding.pool_size.unwrap_or_else(pool_size_for_ram),
    }
    .max(1)
}

fn pool_size_for_ram() -> usize {
    // 메모리 용량만 필요 — new_all() (CPU/프로세스/네트워크까지 fresh)
    // 대신 new() + refresh_memory() 로 메모리만 갱신.
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let total_gb = sys.total_memory() / (1024 * 1024 * 1024);
    match total_gb {
        0..=15 => 1,
        16..=31 => 2,
        _ => 4,
    }
}

/// Build an `OrtEmbedder`, converting ort's dylib-load *panic* into an `Err`.
///
/// ort (load-dynamic) dlopens libonnxruntime.so lazily in `lib_handle` via
/// `libloading::Library::new(path).unwrap_or_else(|e| panic!(...))` — a panic,
/// not a `Result::Err` — and `Session::builder()` inside `with_pool_size`
/// triggers it synchronously on first use. Left unguarded, an absent/unloadable
/// dylib aborts the whole process (exit 101) before any caller's no-backend
/// branch runs, so the daemon's embed-down alert (keyed on exit 10) never fires
/// and recall/serve crash instead of degrading to BM25. `catch_unwind` turns
/// that into an `Err` (panic = unwind is in effect — no `panic = "abort"`).
///
/// The panic payload carries the only description of *why* the load failed —
/// ort formats the dlopen error into it (a glibc symbol-version mismatch reads
/// nothing like a missing file, and the two need different fixes). Discarding it
/// for a fixed string leaves the real reason reachable only through the default
/// panic hook's stderr, which a supervised daemon's log does not preserve.
fn build_ort_embedder(model_dir: &Path, pool: usize) -> Result<OrtEmbedder> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        OrtEmbedder::with_pool_size(model_dir, pool)
    })) {
        Ok(res) => res,
        Err(payload) => Err(anyhow!(
            "ONNX Runtime failed to load (libonnxruntime.so missing or unloadable): {}",
            panic_message(&*payload)
        )),
    }
}

/// Recover a panic payload as text.
///
/// `panic!` boxes a `&'static str` for a literal message and a `String` once the
/// format arguments are non-empty, so both downcasts are needed; anything else is
/// a non-standard payload we can only describe generically.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&'static str>() {
        (*s).to_string()
    } else {
        "unknown panic payload".to_string()
    }
}

/// The indexer for search: the configured embedder plus a read-only view of
/// its vector file. Falls back to Ollama if ort fails; returns None if neither is
/// available.
pub async fn create_vector_indexer(config: &Config) -> Option<VectorIndexer> {
    let indexer = configured_indexer(config, EmbedderRole::Search).await?;
    #[cfg(not(target_os = "windows"))]
    let indexer = attach_vector_file(indexer);
    Some(indexer)
}

/// The indexer for writing vectors (`secall embed`, ingest): the configured
/// backend's embedder without the vector file, which only `secall embed`
/// rewrites, from the stored vectors, after its pass.
pub async fn create_embedding_indexer(config: &Config) -> Option<VectorIndexer> {
    configured_indexer(config, EmbedderRole::Write).await
}

/// The backend's indexer for `role`, skipping the session types `[embedding]`
/// leaves out.
async fn configured_indexer(config: &Config, role: EmbedderRole) -> Option<VectorIndexer> {
    let indexer = backend_indexer(config, role).await?;
    Some(indexer.skipping_session_types(config.embedding.skipped_session_types()))
}

/// The configured backend's indexer for `role`, or its fallback.
///
/// The e5 query/passage prefixes are bound to the ORT model
/// (model_manager::model_prefixes) and applied only on the ORT paths — they are
/// a property of that model, not a user setting, so a non-e5 backend
/// (ollama/openai) never carries them.
async fn backend_indexer(config: &Config, role: EmbedderRole) -> Option<VectorIndexer> {
    let indexer = match config.embedding.backend.as_str() {
        "ort" => {
            let model_dir = config
                .embedding
                .model_path
                .clone()
                .unwrap_or_else(default_model_path);

            // Auto-download model if not fully present (model.onnx + tokenizer.json)
            let mgr = ModelManager::new(model_dir.clone());
            if !mgr.is_downloaded() {
                tracing::warn!("ONNX model not found, downloading");
                if let Err(e) = mgr.download(false).await {
                    tracing::warn!(error = %e, "download failed, trying Ollama fallback");
                    return try_ollama_fallback(config, true).await;
                }
            }

            let pool = resolve_pool_size(config, role);
            match build_ort_embedder(&model_dir, pool) {
                Ok(e) => {
                    tracing::info!(
                        pool_size = pool,
                        "ort ONNX loaded, local vector search enabled"
                    );
                    let (qp, pp) = super::model_manager::installed_prefixes(&model_dir);
                    VectorIndexer::new(Box::new(e)).with_prefixes(qp, pp)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "ort load failed, trying Ollama fallback");
                    return try_ollama_fallback(config, true).await;
                }
            }
        }
        #[cfg(feature = "openvino")]
        "openvino" => {
            let model_dir = config
                .embedding
                .model_path
                .clone()
                .unwrap_or_else(default_model_path);

            let mgr = ModelManager::new(model_dir.clone());
            if !mgr.is_downloaded() {
                tracing::warn!("ONNX model not found, downloading");
                if let Err(e) = mgr.download(false).await {
                    tracing::warn!(error = %e, "download failed, trying ORT CPU fallback");
                    return try_ort_cpu_fallback(config, role).await;
                }
            }

            let device = config.embedding.openvino_device.as_deref();
            let ov_dir = config.openvino.dir.as_deref();
            match crate::search::embedding::OpenVinoEmbedder::new(&model_dir, device, ov_dir) {
                Ok(e) => {
                    tracing::info!(device = %e.device, "OpenVINO loaded, NPU vector search enabled");
                    // Same model as the ORT path → same e5 prefixes.
                    let (qp, pp) = super::model_manager::installed_prefixes(&model_dir);
                    VectorIndexer::new(Box::new(e)).with_prefixes(qp, pp)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "OpenVINO load failed, trying ORT CPU fallback");
                    return try_ort_cpu_fallback(config, role).await;
                }
            }
        }
        "openai" => {
            let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            if !api_key.is_empty() {
                let model = config.embedding.openai_model.as_deref();
                let embedder = OpenAIEmbedder::new(&api_key, model);
                tracing::info!(model = %embedder.model_name(), "OpenAI embedder ready");
                VectorIndexer::new(Box::new(embedder))
            } else {
                tracing::warn!("OPENAI_API_KEY not set, trying Ollama fallback");
                return try_ollama_fallback(config, true).await;
            }
        }
        "ollama_cloud" => {
            let base_url = config
                .embedding
                .cloud_host
                .as_deref()
                .unwrap_or("https://ollama.com");
            let model = config
                .embedding
                .cloud_model
                .as_deref()
                .or(config.embedding.ollama_model.as_deref());
            let api_key = config.embedding.cloud_api_key.clone();
            if api_key.is_none() {
                tracing::warn!(
                    "OLLAMA_CLOUD_API_KEY not set — set it via env to enable cloud embedding, falling back to local Ollama"
                );
                return try_ollama_fallback(config, true).await;
            }
            let embedder = OllamaEmbedder::new(Some(base_url), model).with_api_key(api_key);
            if embedder.is_available().await {
                tracing::info!(host = base_url, "Ollama Cloud embedder ready");
                VectorIndexer::new(Box::new(embedder))
            } else {
                tracing::warn!("Ollama Cloud unreachable, falling back to local Ollama");
                return try_ollama_fallback(config, true).await;
            }
        }
        "ollama" => {
            // Configured local Ollama — the real backend, so it may authorize a
            // deliberate model-switch reconcile (is_fallback = false).
            return try_ollama_fallback(config, false).await;
        }
        "none" => {
            // Vector search explicitly disabled (BM25-only). Return no indexer so
            // neither embedding nor reconcile ever runs — never touch the store.
            tracing::info!("embedding.backend = none — vector search disabled (BM25 only)");
            return None;
        }
        other => {
            // Unknown / mis-typed value, or a cfg-gated backend (e.g. openvino) on
            // a build without its feature. Fall back to local Ollama, but flag it
            // as a fallback so --allow-model-switch can NEVER authorize a
            // destructive reconcile through an un-configured backend name.
            tracing::warn!(
                backend = other,
                "unknown embedding backend — falling back to local Ollama (a model-switch wipe is never authorized through it)"
            );
            return try_ollama_fallback(config, true).await;
        }
    };
    Some(indexer)
}

/// `create_embedding_indexer` for the ingest paths, honoring their `--no-embed`.
///
/// Every ingest entry point (`ingest`, `ingest --auto`, `sync`'s auto-ingest)
/// takes this shape, and skipping it is not merely wasted work: on the `ort`
/// backend `create_embedding_indexer` downloads the model *before* it attempts to
/// load the runtime, so a caller that never embeds still pays the full model
/// provision. Route every `no_embed`-aware caller through here rather than
/// re-deriving the branch — `sync` open-coding it without the gate is what made
/// `sync --no-embed` fetch a 449MB model on hosts that never embed.
pub async fn create_vector_indexer_for_ingest(
    config: &Config,
    no_embed: bool,
) -> Option<VectorIndexer> {
    if no_embed {
        return None;
    }
    create_embedding_indexer(config).await
}

/// OpenVINO 실패 시 ORT CPU → Ollama 순으로 fallback.
#[cfg(feature = "openvino")]
async fn try_ort_cpu_fallback(config: &Config, role: EmbedderRole) -> Option<VectorIndexer> {
    let model_dir = config
        .embedding
        .model_path
        .clone()
        .unwrap_or_else(default_model_path);

    let pool = resolve_pool_size(config, role);
    match build_ort_embedder(&model_dir, pool) {
        Ok(e) => {
            tracing::info!(
                pool_size = pool,
                "ORT CPU fallback loaded, vector search enabled"
            );
            let (qp, pp) = super::model_manager::installed_prefixes(&model_dir);
            Some(VectorIndexer::new(Box::new(e)).with_prefixes(qp, pp))
        }
        Err(e) => {
            tracing::warn!(error = %e, "ORT CPU fallback also failed, trying Ollama");
            try_ollama_fallback(config, true).await
        }
    }
}

/// Build a local-Ollama VectorIndexer. `is_fallback` is true when we reached
/// here by *falling back* from a configured backend (ORT/OpenVINO/OpenAI/cloud
/// that failed to load or authenticate) — that indexer carries a different
/// model name than the configured one, so it must be flagged so it can never
/// authorize a destructive vector-store reconcile. It is false only when
/// `backend = "ollama"` is the configured backend itself.
async fn try_ollama_fallback(config: &Config, is_fallback: bool) -> Option<VectorIndexer> {
    let base_url = config.embedding.ollama_url.as_deref();
    let model = config.embedding.ollama_model.as_deref();
    let embedder = OllamaEmbedder::new(base_url, model);
    if embedder.is_available().await {
        tracing::info!("Ollama available, vector search enabled");
        let indexer = VectorIndexer::new(Box::new(embedder));
        Some(if is_fallback {
            indexer.as_fallback()
        } else {
            indexer
        })
    } else {
        tracing::warn!("Ollama not available, vector search disabled, BM25-only mode");
        None
    }
}

/// Attach a read-only view of the model's vector file. A missing file only
/// means BLOB scans until `secall embed` writes one; the reader maps it then.
#[cfg(not(target_os = "windows"))]
fn attach_vector_file(mut indexer: VectorIndexer) -> VectorIndexer {
    let dimensions = indexer.dimensions();
    if dimensions == 0 {
        return indexer;
    }
    let path = vector_file_path(indexer.model_name(), dimensions);
    indexer.vector_file = Some(VectorFileReader::open(&path, dimensions));
    indexer
}

/// The `limit` stored vectors with id above `after` nearest to `query`, as
/// `(id, cosine distance)`, nearest first. Pages through them so a long
/// backlog never sits in memory at once.
#[cfg(not(target_os = "windows"))]
fn nearest_stored_after(
    db: &Database,
    model: &str,
    after: u64,
    query: &[f32],
    limit: usize,
) -> Result<Vec<(u64, f32)>> {
    const PAGE: usize = 8192;
    let mut best: Vec<(u64, f32)> = Vec::new();
    let mut after = i64::try_from(after)?;
    loop {
        let page = db.vectors_after(model, after, PAGE)?;
        let Some(&(last, _)) = page.last() else {
            break;
        };
        after = last;
        best.extend(
            page.iter()
                .map(|(id, vector)| (*id as u64, cosine_distance(query, vector))),
        );
        best.sort_by(|a, b| a.1.total_cmp(&b.1));
        best.truncate(limit);
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::db::Database;
    use crate::store::vector_repo::{bytes_to_floats, cosine_distance};

    /// Deterministic embedder for index-path tests — fixed small vector, no model.
    struct FakeEmbedder;
    #[async_trait::async_trait]
    impl Embedder for FakeEmbedder {
        async fn embed(&self, _text: &str) -> Result<Vec<f32>> {
            Ok(vec![0.1_f32; 8])
        }
        async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.1_f32; 8]).collect())
        }
        async fn is_available(&self) -> bool {
            true
        }
        fn dimensions(&self) -> usize {
            8
        }
        fn model_name(&self) -> &str {
            "fake"
        }
    }

    #[tokio::test]
    async fn test_index_session_commits_across_batches() {
        // A session with more chunks than COMMIT_BATCH_CHUNKS must embed every
        // chunk — the batched Phase 2 commit (#1605) must not drop the tail batch.
        use crate::ingest::{AgentKind, Role, Session, TokenUsage, Turn};
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        let n = COMMIT_BATCH_CHUNKS + 5; // spans two batches
        let turns: Vec<Turn> = (0..n as u32)
            .map(|i| Turn {
                index: i,
                role: Role::User,
                timestamp: None,
                content: format!("turn {i} content"),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            })
            .collect();
        let session = Session {
            id: "batch-sess".to_string(),
            agent: AgentKind::ClaudeCode,
            model: None,
            project: None,
            cwd: None,
            git_branch: None,
            host: None,
            start_time: chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc),
            end_time: None,
            turns,
            total_tokens: TokenUsage::default(),
            session_type: "interactive".to_string(),
            archived: false,
            archived_at: None,
            launch: Default::default(),
        };
        // The Phase-2 batch guard checks session_exists, so the row must be present.
        db.insert_session(&session).unwrap();

        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let stats = indexer
            .index_session(&db, &session, chrono_tz::UTC)
            .await
            .unwrap();

        assert_eq!(stats.chunks_embedded, n);
        assert_eq!(db.get_session_chunk_keys(&session.id).unwrap().len(), n);
    }

    #[tokio::test]
    async fn test_index_session_skips_when_session_row_absent() {
        // Orphan guard (#1605): if the session row is gone (a concurrent
        // delete_session_full mid-embed), Phase 2 must insert no vectors — else
        // turn_vectors, which has no sessions FK, would hold orphans.
        use crate::ingest::{AgentKind, Role, Session, TokenUsage, Turn};
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        let session = Session {
            id: "gone-sess".to_string(),
            agent: AgentKind::ClaudeCode,
            model: None,
            project: None,
            cwd: None,
            git_branch: None,
            host: None,
            start_time: chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc),
            end_time: None,
            turns: vec![Turn {
                index: 0,
                role: Role::User,
                timestamp: None,
                content: "orphan probe".to_string(),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            }],
            total_tokens: TokenUsage::default(),
            session_type: "interactive".to_string(),
            archived: false,
            archived_at: None,
            launch: Default::default(),
        };
        // Deliberately NOT inserting the session row — simulates it being deleted.
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let stats = indexer
            .index_session(&db, &session, chrono_tz::UTC)
            .await
            .unwrap();

        assert_eq!(stats.chunks_embedded, 0);
        assert_eq!(db.get_session_chunk_keys(&session.id).unwrap().len(), 0);
    }

    fn one_turn_session(id: &str, session_type: &str) -> Session {
        use crate::ingest::{AgentKind, Role, TokenUsage, Turn};
        Session {
            id: id.to_string(),
            agent: AgentKind::ClaudeCode,
            model: None,
            project: None,
            cwd: None,
            git_branch: None,
            host: None,
            start_time: chrono::DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc),
            end_time: None,
            turns: vec![Turn {
                index: 0,
                role: Role::User,
                timestamp: None,
                content: format!("{id} content"),
                actions: vec![],
                tokens: None,
                thinking: None,
                is_sidechain: false,
            }],
            total_tokens: TokenUsage::default(),
            session_type: session_type.to_string(),
            archived: false,
            archived_at: None,
            launch: Default::default(),
        }
    }

    #[tokio::test]
    async fn test_automated_session_vectors_are_removed_and_not_rebuilt() {
        // A session embedded before classify marked it automated: `secall
        // embed` removes its vectors, and the skipping indexer embeds it no more.
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        let automated = one_turn_session("auto-sess", "automated");
        let interactive = one_turn_session("chat-sess", "interactive");
        db.insert_session(&automated).unwrap();
        db.insert_session(&interactive).unwrap();

        let including = VectorIndexer::new(Box::new(FakeEmbedder));
        for session in [&automated, &interactive] {
            including
                .index_session(&db, session, chrono_tz::UTC)
                .await
                .unwrap();
        }

        let skipping = VectorIndexer::new(Box::new(FakeEmbedder)).skipping_session_types(
            crate::vault::config::EmbeddingConfig::default().skipped_session_types(),
        );
        let removed = db
            .delete_vectors_of_session_types(skipping.skipped_session_types())
            .unwrap();
        assert_eq!(removed, 1);
        assert!(!skipping
            .check_pending(&db, "auto-sess", chrono_tz::UTC)
            .unwrap());
        assert_eq!(embed_records(&db), 0);
        assert_eq!(skipping.sessions_to_check(&db).unwrap(), vec!["chat-sess"]);
        let stats = skipping
            .index_session(&db, &automated, chrono_tz::UTC)
            .await
            .unwrap();

        assert_eq!(stats.chunks_embedded, 0);
        assert!(db.get_session_chunk_keys("auto-sess").unwrap().is_empty());
        assert_eq!(db.get_session_chunk_keys("chat-sess").unwrap().len(), 1);
    }

    /// Stores a one-turn interactive session with its turn rows, which
    /// `check_pending` loads.
    fn store_session(db: &Database, id: &str) {
        let session = one_turn_session(id, "interactive");
        db.insert_session(&session).unwrap();
        for turn in &session.turns {
            db.insert_turn(id, turn).unwrap();
        }
    }

    async fn embed_stored(indexer: &VectorIndexer, db: &Database, id: &str) {
        let session = db.get_session_for_embedding(id).unwrap();
        indexer
            .index_session(db, &session, chrono_tz::UTC)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_a_session_found_complete_is_skipped_until_it_changes() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        store_session(&db, "s");
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let tz = chrono_tz::UTC;

        assert!(indexer.check_pending(&db, "s", tz).unwrap());
        assert_eq!(indexer.sessions_to_check(&db).unwrap(), vec!["s"]);
        embed_stored(&indexer, &db, "s").await;
        assert!(!indexer.check_pending(&db, "s", tz).unwrap());
        assert!(indexer.sessions_to_check(&db).unwrap().is_empty());

        // An appended turn has no vector yet.
        let mut next = one_turn_session("s", "interactive").turns.remove(0);
        next.index = 1;
        db.insert_turn("s", &next).unwrap();
        assert_eq!(indexer.sessions_to_check(&db).unwrap(), vec!["s"]);
        assert!(indexer.check_pending(&db, "s", tz).unwrap());
        embed_stored(&indexer, &db, "s").await;
        assert!(!indexer.check_pending(&db, "s", tz).unwrap());

        // A lost vector, as a partial rebuild leaves it.
        db.conn()
            .execute(
                "DELETE FROM turn_vectors WHERE session_id = 's' AND turn_index = 1",
                [],
            )
            .unwrap();
        assert_eq!(indexer.sessions_to_check(&db).unwrap(), vec!["s"]);
        assert!(indexer.check_pending(&db, "s", tz).unwrap());
    }

    #[tokio::test]
    async fn test_every_change_that_can_unembed_a_chunk_drops_the_record() {
        type Change = fn(&Database);
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let changes: [(&str, Change); 3] = [
            ("turn update", |db| {
                db.conn()
                    .execute("UPDATE turns SET content = 'edited'", [])
                    .unwrap();
            }),
            ("turn delete", |db| {
                db.conn().execute("DELETE FROM turns", []).unwrap();
            }),
            ("vector delete", |db| {
                db.delete_session_vectors("s").unwrap();
            }),
        ];
        for (change, apply) in changes {
            let db = Database::open_memory().unwrap();
            db.init_vector_table().unwrap();
            store_session(&db, "s");
            embed_stored(&indexer, &db, "s").await;
            assert!(!indexer.check_pending(&db, "s", chrono_tz::UTC).unwrap());
            assert_eq!(embed_records(&db), 1);

            apply(&db);

            assert_eq!(embed_records(&db), 0, "{change} left the record");
        }
    }

    #[test]
    fn test_deleting_a_session_drops_its_record() {
        // `delete_session_full` deletes vectors and turns first, whose triggers
        // drop the record already; a session without turns reaches only the
        // sessions trigger, which keeps its record from outliving it.
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        let mut session = one_turn_session("s", "interactive");
        session.turns.clear();
        db.insert_session(&session).unwrap();
        assert!(!indexer.check_pending(&db, "s", chrono_tz::UTC).unwrap());
        assert_eq!(embed_records(&db), 1);

        db.conn()
            .execute("DELETE FROM sessions WHERE id = 's'", [])
            .unwrap();

        assert_eq!(embed_records(&db), 0);
    }

    fn embed_records(db: &Database) -> i64 {
        db.conn()
            .query_row("SELECT COUNT(*) FROM embed_complete", [], |r| r.get(0))
            .unwrap()
    }

    #[test]
    fn test_a_completion_record_counts_only_for_its_model_and_chunking() {
        let db = Database::open_memory().unwrap();
        store_session(&db, "s");
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let chunking = chunking_signature();

        db.mark_embed_complete("s", "other-model", &chunking)
            .unwrap();
        assert_eq!(indexer.sessions_to_check(&db).unwrap(), vec!["s"]);
        db.mark_embed_complete("s", indexer.model_name(), "r0:chars:1:0")
            .unwrap();
        assert_eq!(indexer.sessions_to_check(&db).unwrap(), vec!["s"]);
        db.mark_embed_complete("s", indexer.model_name(), &chunking)
            .unwrap();
        assert!(indexer.sessions_to_check(&db).unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_stored_type_decides_which_sessions_take_vectors() {
        // Ingest recomputes `session_type` from the current rules, but the
        // stored row keeps its classification, and that is what skips.
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        db.insert_session(&one_turn_session("auto-sess", "automated"))
            .unwrap();
        db.insert_session(&one_turn_session("chat-sess", "interactive"))
            .unwrap();
        let indexer = VectorIndexer::new(Box::new(FakeEmbedder))
            .skipping_session_types(vec!["automated".to_string()]);

        for recomputed in [
            one_turn_session("auto-sess", "interactive"),
            one_turn_session("chat-sess", "automated"),
        ] {
            indexer
                .index_session(&db, &recomputed, chrono_tz::UTC)
                .await
                .unwrap();
        }

        assert!(db.get_session_chunk_keys("auto-sess").unwrap().is_empty());
        assert_eq!(db.get_session_chunk_keys("chat-sess").unwrap().len(), 1);
    }

    /// Stores a session with one turn vector under the "fake" model.
    #[cfg(not(target_os = "windows"))]
    fn add_session_vector(db: &Database, id: &str, project: Option<&str>, vector: &[f32]) {
        use crate::ingest::{AgentKind, Session, TokenUsage};

        let session = Session {
            id: id.to_string(),
            agent: AgentKind::ClaudeCode,
            model: None,
            project: project.map(str::to_string),
            cwd: None,
            git_branch: None,
            host: None,
            start_time: chrono::Utc::now(),
            end_time: None,
            turns: vec![],
            total_tokens: TokenUsage::default(),
            session_type: "interactive".to_string(),
            archived: false,
            archived_at: None,
            launch: Default::default(),
        };
        db.insert_session(&session).unwrap();
        db.insert_vector(vector, id, 0, 0, "fake").unwrap();
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn vector_file_search_skips_deleted_keys_and_scores_newer_vectors() {
        use crate::search::vector_file::sync_vector_file;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.f32");
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        let add = |id: &str, vector: &[f32]| add_session_vector(&db, id, None, vector);
        add("s0", &[1.0, 0.0, 0.0]);
        add("s1", &[0.9, 0.1, 0.0]);
        add("s2", &[0.0, 1.0, 0.0]);
        sync_vector_file(&db, "fake", 3, &path).unwrap();

        let mut indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        indexer.vector_file = Some(VectorFileReader::open(&path, 3));
        let query = [1.0, 0.0, 0.0];
        let filters = SearchFilters::default();

        let sessions = |results: Option<Vec<SearchResult>>| -> Option<Vec<String>> {
            results.map(|rs| rs.into_iter().map(|r| r.session_id).collect())
        };

        // s0's key outlives its vector until the next sync: skipped, and the
        // file still serves the query from the live hits behind it.
        db.delete_session_vectors("s0").unwrap();
        assert_eq!(
            sessions(
                indexer
                    .search_vector_file(&db, &query, 1, &filters)
                    .unwrap()
            ),
            Some(vec!["s1".to_string()])
        );

        // A vector stored after the sync is scored from the database and
        // ranked with the file's hits.
        sync_vector_file(&db, "fake", 3, &path).unwrap();
        add("s3", &[1.0, 0.0, 0.0]);
        assert_eq!(
            sessions(
                indexer
                    .search_vector_file(&db, &query, 2, &filters)
                    .unwrap()
            ),
            Some(vec!["s3".to_string(), "s1".to_string()])
        );
        sync_vector_file(&db, "fake", 3, &path).unwrap();
        assert_eq!(
            sessions(
                indexer
                    .search_vector_file(&db, &query, 2, &filters)
                    .unwrap()
            ),
            Some(vec!["s3".to_string(), "s1".to_string()])
        );
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn vector_search_fills_the_limit_past_candidates_the_filters_exclude() {
        use crate::search::vector_file::sync_vector_file;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.f32");
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        // Nearest first: three sessions the project filter excludes, then the
        // two it keeps.
        add_session_vector(&db, "q1", Some("q"), &[1.0, 0.0, 0.0]);
        add_session_vector(&db, "q2", Some("q"), &[0.99, 0.01, 0.0]);
        add_session_vector(&db, "q3", Some("q"), &[0.98, 0.02, 0.0]);
        add_session_vector(&db, "p1", Some("p"), &[0.97, 0.03, 0.0]);
        add_session_vector(&db, "p2", Some("p"), &[0.96, 0.04, 0.0]);
        let filters = SearchFilters {
            project: Some("p".to_string()),
            ..SearchFilters::default()
        };
        let query = [1.0, 0.0, 0.0];
        let sessions = |results: Vec<SearchResult>| -> Vec<String> {
            results.into_iter().map(|r| r.session_id).collect()
        };
        let expected = vec!["p1".to_string(), "p2".to_string()];

        let mut indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        let scanned = indexer
            .search_with_embedding(&db, &query, 2, &filters, None)
            .unwrap();
        assert_eq!(sessions(scanned), expected);

        sync_vector_file(&db, "fake", 3, &path).unwrap();
        indexer.vector_file = Some(VectorFileReader::open(&path, 3));
        let from_file = indexer
            .search_vector_file(&db, &query, 2, &filters)
            .unwrap()
            .expect("the file serves the query");
        assert_eq!(sessions(from_file), expected);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn vector_file_search_scans_when_deleted_keys_fill_the_window() {
        use crate::search::vector_file::sync_vector_file;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.f32");
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        for i in 0..CANDIDATES_PER_RESULT + 1 {
            add_session_vector(&db, &format!("gone{i}"), None, &[1.0, 0.0, 0.0]);
        }
        add_session_vector(&db, "kept", None, &[0.0, 1.0, 0.0]);
        sync_vector_file(&db, "fake", 3, &path).unwrap();
        for i in 0..CANDIDATES_PER_RESULT + 1 {
            db.delete_session_vectors(&format!("gone{i}")).unwrap();
        }

        let mut indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        indexer.vector_file = Some(VectorFileReader::open(&path, 3));
        let filters = SearchFilters::default();
        assert!(indexer
            .search_vector_file(&db, &[1.0, 0.0, 0.0], 1, &filters)
            .unwrap()
            .is_none());
        let results = indexer
            .search_with_embedding(&db, &[1.0, 0.0, 0.0], 1, &filters, None)
            .unwrap();
        assert_eq!(results[0].session_id, "kept");
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn vector_file_search_keeps_filtered_results_behind_a_deleted_key() {
        use crate::search::vector_file::sync_vector_file;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.f32");
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        // Nearest first: a deleted key, two hits the project filter rejects,
        // then the one it keeps.
        add_session_vector(&db, "gone", Some("p"), &[1.0, 0.0, 0.0]);
        add_session_vector(&db, "other1", Some("q"), &[0.95, 0.05, 0.0]);
        add_session_vector(&db, "other2", Some("q"), &[0.9, 0.1, 0.0]);
        add_session_vector(&db, "kept", Some("p"), &[0.8, 0.2, 0.0]);
        sync_vector_file(&db, "fake", 3, &path).unwrap();
        db.delete_session_vectors("gone").unwrap();

        let mut indexer = VectorIndexer::new(Box::new(FakeEmbedder));
        indexer.vector_file = Some(VectorFileReader::open(&path, 3));
        let filters = SearchFilters {
            project: Some("p".to_string()),
            ..SearchFilters::default()
        };
        // The window holds every vector, so the deleted key displaced no live
        // one: the file serves the single result the filter keeps.
        let results = indexer
            .search_vector_file(&db, &[1.0, 0.0, 0.0], 2, &filters)
            .unwrap()
            .expect("the file serves the query");
        let sessions: Vec<_> = results.into_iter().map(|r| r.session_id).collect();
        assert_eq!(sessions, vec!["kept".to_string()]);
    }

    #[test]
    fn test_vector_indexer_with_trait_object() {
        // Compile-time check: Box<dyn Embedder> works as VectorIndexer embedder
        let embedder: Box<dyn Embedder> = Box::new(OllamaEmbedder::new(None, None));
        let _indexer = VectorIndexer::new(embedder);
    }

    #[test]
    fn test_init_vector_table() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        // Re-init should be idempotent
        db.init_vector_table().unwrap();
    }

    #[test]
    fn test_insert_and_search_vectors() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        let emb1: Vec<f32> = vec![1.0, 0.0, 0.0];
        let emb2: Vec<f32> = vec![0.0, 1.0, 0.0];
        let query: Vec<f32> = vec![1.0, 0.1, 0.0];

        db.insert_vector(&emb1, "s1", 0, 0, "bge-m3").unwrap();
        db.insert_vector(&emb2, "s2", 0, 0, "bge-m3").unwrap();

        let rows = db.search_vectors(&query, 2, None).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].session_id, "s1");
    }

    #[test]
    fn test_search_vectors_with_session_filter() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        db.insert_vector(&[1.0_f32, 0.0, 0.0], "s1", 0, 0, "test")
            .unwrap();
        db.insert_vector(&[0.0_f32, 1.0, 0.0], "s2", 0, 0, "test")
            .unwrap();

        let query = vec![1.0_f32, 0.1, 0.0];
        let rows = db
            .search_vectors(&query, 10, Some(&["s1".to_string()]))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].session_id, "s1");
    }

    #[test]
    fn test_search_vectors_empty_filter_returns_empty() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        db.insert_vector(&[1.0_f32, 0.0, 0.0], "s1", 0, 0, "test")
            .unwrap();

        let query = vec![1.0_f32, 0.0, 0.0];
        let rows = db.search_vectors(&query, 10, Some(&[])).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn test_insert_vector_empty_rejected() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();
        let result = db.insert_vector(&[], "s1", 0, 0, "test");
        assert!(result.is_err());
    }

    #[test]
    fn test_insert_vector_dimension_mismatch() {
        let db = Database::open_memory().unwrap();
        db.init_vector_table().unwrap();

        db.insert_vector(&[1.0_f32, 0.0, 0.0], "s1", 0, 0, "test")
            .unwrap();

        let result = db.insert_vector(&[1.0_f32, 0.0], "s2", 0, 0, "test");
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("dimension mismatch"));
    }

    #[test]
    fn test_bytes_to_floats_corrupt_blob() {
        let result = bytes_to_floats(&[0, 0, 0, 0, 0]); // 5 bytes
        assert!(result.is_empty());
    }

    #[test]
    fn test_has_invalid_values() {
        assert!(!has_invalid_values(&[1.0, 2.0, 3.0]));
        assert!(has_invalid_values(&[1.0, f32::NAN, 3.0]));
        assert!(has_invalid_values(&[1.0, f32::INFINITY, 3.0]));
        assert!(has_invalid_values(&[f32::NEG_INFINITY]));
        assert!(!has_invalid_values(&[]));
    }

    #[test]
    fn test_cosine_distance() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0];
        assert!((cosine_distance(&a, &b) - 0.0).abs() < 0.001);

        let c = vec![0.0, 1.0];
        assert!((cosine_distance(&a, &c) - 1.0).abs() < 0.001);
    }

    fn make_meta(is_archived: bool) -> SessionMeta {
        SessionMeta {
            agent: "claude-code".to_string(),
            model: None,
            project: None,
            date: "2026-05-12".to_string(),
            vault_path: None,
            session_type: "interactive".to_string(),
            is_archived,
            turn_count: 10,
        }
    }

    #[test]
    fn passes_filters_excludes_archived_by_default() {
        let meta = make_meta(true);
        let filters = SearchFilters::default(); // include_archived = false
        assert!(!passes_filters(&meta, &filters));
    }

    #[test]
    fn passes_filters_includes_archived_when_flag_set() {
        let meta = make_meta(true);
        let filters = SearchFilters {
            include_archived: true,
            ..Default::default()
        };
        assert!(passes_filters(&meta, &filters));
    }

    #[test]
    fn passes_filters_non_archived_always_passes_archive_check() {
        let meta = make_meta(false);
        let filters = SearchFilters::default();
        assert!(passes_filters(&meta, &filters));
    }

    #[test]
    fn resolve_pool_size_uses_explicit_config_value() {
        let mut config = crate::vault::config::Config::default();
        config.embedding.pool_size = Some(3);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Write), 3);
    }

    #[test]
    fn resolve_pool_size_clamps_zero_to_one() {
        let mut config = crate::vault::config::Config::default();
        config.embedding.pool_size = Some(0);
        config.embedding.search_pool_size = Some(0);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Write), 1);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Search), 1);
    }

    #[test]
    fn resolve_pool_size_sizes_search_apart_from_writing() {
        let mut config = crate::vault::config::Config::default();
        config.embedding.pool_size = Some(3);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Search), 1);
        config.embedding.search_pool_size = Some(2);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Search), 2);
        assert_eq!(resolve_pool_size(&config, EmbedderRole::Write), 3);
    }

    #[test]
    fn resolve_pool_size_auto_returns_at_least_one() {
        let mut config = crate::vault::config::Config::default();
        config.embedding.pool_size = None;
        let size = resolve_pool_size(&config, EmbedderRole::Write);
        assert!(
            (1..=4).contains(&size),
            "auto pool_size should be 1–4, got {size}"
        );
    }

    // ─── P48: create_vector_indexer ollama_cloud arm 회귀 테스트 ─────────────

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_vector_indexer_ollama_cloud_no_api_key_falls_back() {
        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "ollama_cloud".to_string();
        config.embedding.cloud_api_key = None;
        // Point local Ollama fallback to an unreachable port → deterministic None
        config.embedding.ollama_url = Some("http://127.0.0.1:1".to_string());

        let result = create_vector_indexer(&config).await;
        // api_key None → warn + try_ollama_fallback → local unreachable → None
        assert!(
            result.is_none(),
            "no api_key + unreachable local Ollama should return None"
        );
    }

    /// `backend = "none"` disables vector search (BM25-only): no indexer, and —
    /// critically — it must NOT fall through to Ollama, so no reconcile/wipe can
    /// ever run against a store while embedding is configured off. Regression-
    /// sensitive: Ollama is pointed at a *reachable* mock, so a `None` result can
    /// only come from the `"none"` early-return, not from an unavailable fallback
    /// (the old fall-through-to-Ollama bug would return `Some` here).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_vector_indexer_none_backend_returns_none() {
        let mut server = mockito::Server::new_async().await;
        let _mock = server
            .mock("GET", "/api/tags")
            .with_status(200)
            .with_body(r#"{"models":[]}"#)
            .create_async()
            .await;

        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "none".to_string();
        config.embedding.ollama_url = Some(server.url());

        let result = create_vector_indexer(&config).await;
        assert!(
            result.is_none(),
            "backend=none must disable vectors even when Ollama is reachable"
        );
    }

    /// An unknown / mis-typed backend falls back to local Ollama but MUST be
    /// flagged `is_fallback` so `--allow-model-switch` can never authorize a
    /// destructive reconcile through an un-configured backend name.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_vector_indexer_unknown_backend_flags_fallback() {
        let mut server = mockito::Server::new_async().await;
        let _mock = server
            .mock("GET", "/api/tags")
            .with_status(200)
            .with_body(r#"{"models":[]}"#)
            .create_async()
            .await;

        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "totally-bogus-backend".to_string();
        config.embedding.ollama_url = Some(server.url());

        let result = create_vector_indexer(&config).await;
        let indexer = result.expect("reachable Ollama fallback should yield an indexer");
        assert!(
            indexer.is_fallback(),
            "unknown backend must be flagged as a fallback (no wipe authority)"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_vector_indexer_ollama_cloud_unreachable_falls_back() {
        let mut cloud_server = mockito::Server::new_async().await;
        let _mock = cloud_server
            .mock("GET", "/api/tags")
            .with_status(500)
            .create_async()
            .await;

        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "ollama_cloud".to_string();
        config.embedding.cloud_host = Some(cloud_server.url());
        config.embedding.cloud_api_key = Some("k".to_string());
        // Point local Ollama fallback to unreachable port → both fail → None
        config.embedding.ollama_url = Some("http://127.0.0.1:1".to_string());

        let result = create_vector_indexer(&config).await;
        assert!(
            result.is_none(),
            "unreachable cloud + unreachable local should both fail → None"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_create_vector_indexer_ollama_cloud_available_returns_cloud_embedder() {
        let mut cloud_server = mockito::Server::new_async().await;
        let _mock = cloud_server
            .mock("GET", "/api/tags")
            .with_status(200)
            .with_body(r#"{"models":[]}"#)
            .create_async()
            .await;

        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "ollama_cloud".to_string();
        config.embedding.cloud_host = Some(cloud_server.url());
        config.embedding.cloud_api_key = Some("k".to_string());

        let result = create_vector_indexer(&config).await;
        assert!(
            result.is_some(),
            "available cloud Ollama should return Some(indexer)"
        );
    }

    // ─── create_vector_indexer_for_ingest: the --no-embed gate ──────────────

    /// Config deliberately chosen so the ungated call returns `Some` — otherwise
    /// the assertion would pass with the gate removed.
    async fn reachable_backend_config() -> (mockito::ServerGuard, crate::vault::config::Config) {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("GET", "/api/tags")
            .with_status(200)
            .with_body(r#"{"models":[]}"#)
            .expect_at_least(0)
            .create_async()
            .await;

        let mut config = crate::vault::config::Config::default();
        config.embedding.backend = "ollama_cloud".to_string();
        config.embedding.cloud_host = Some(server.url());
        config.embedding.cloud_api_key = Some("k".to_string());
        (server, config)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn for_ingest_no_embed_skips_backend_construction() {
        let (_server, config) = reachable_backend_config().await;

        assert!(
            create_vector_indexer(&config).await.is_some(),
            "precondition: this config must yield Some when ungated"
        );
        assert!(
            create_vector_indexer_for_ingest(&config, true).await.is_none(),
            "--no-embed must skip backend construction entirely (on ort it would provision the model)"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn for_ingest_without_no_embed_builds_the_indexer() {
        let (_server, config) = reachable_backend_config().await;

        assert!(
            create_vector_indexer_for_ingest(&config, false)
                .await
                .is_some(),
            "without --no-embed the gate must not suppress a working backend"
        );
    }

    #[test]
    fn panic_message_recovers_both_standard_payloads() {
        // panic! boxes &'static str for a literal and String once it formats.
        let literal = std::panic::catch_unwind(|| panic!("literal payload")).unwrap_err();
        assert_eq!(panic_message(&*literal), "literal payload");

        let formatted = std::panic::catch_unwind(|| panic!("formatted {}", "payload")).unwrap_err();
        assert_eq!(panic_message(&*formatted), "formatted payload");
    }
}

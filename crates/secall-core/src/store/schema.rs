pub const CURRENT_SCHEMA_VERSION: u32 = 16;

pub const CREATE_SESSIONS: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    agent       TEXT NOT NULL,
    model       TEXT,
    project     TEXT,
    cwd         TEXT,
    git_branch  TEXT,
    start_time  TEXT NOT NULL,
    end_time    TEXT,
    turn_count  INTEGER DEFAULT 0,
    tokens_in   INTEGER DEFAULT 0,
    tokens_out  INTEGER DEFAULT 0,
    tools_used  TEXT,
    tags        TEXT,
    vault_path    TEXT,
    host          TEXT,
    summary       TEXT,
    ingested_at   TEXT NOT NULL,
    status        TEXT DEFAULT 'raw',
    session_type  TEXT DEFAULT 'interactive',
    is_favorite   INTEGER DEFAULT 0,
    notes         TEXT,
    semantic_extracted_at INTEGER,
    is_archived   INTEGER NOT NULL DEFAULT 0,
    archived_at   TEXT,
    source_size   INTEGER,
    source_mtime  INTEGER,
    launch_source TEXT,
    launch_client TEXT
);
";

pub const CREATE_TURNS: &str = "
CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    turn_index  INTEGER NOT NULL,
    role        TEXT NOT NULL,
    timestamp   TEXT,
    content     TEXT NOT NULL,
    has_tool    INTEGER DEFAULT 0,
    tool_names  TEXT,
    thinking    TEXT,
    actions_json TEXT,
    tokens_in   INTEGER DEFAULT 0,
    tokens_out  INTEGER DEFAULT 0,
    UNIQUE(session_id, turn_index)
);
";

/// Write and delete rows only through `SearchRepo::insert_fts` and
/// `SearchRepo::delete_session_fts`, which keep [`CREATE_TURNS_FTS_ROWS`] in step.
///
/// Named `turns_fts` before schema v15. The v15 migration renamed it so a
/// binary from before then, which writes FTS rows without listing them, fails
/// instead of leaving rows that can't be deleted by session.
pub const CREATE_TURNS_FTS: &str = "
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts_v2 USING fts5(
    content,
    session_id UNINDEXED,
    turn_id UNINDEXED,
    tokenize='unicode61'
);
";

/// The session of each `turns_fts_v2` row, by FTS rowid.
///
/// FTS5 can't index the UNINDEXED `session_id` column, so deleting by
/// `session_id` reads every row's content. Deleting by the rowids listed here
/// is a lookup instead. Triggers can't be created on a virtual table, so the
/// code that writes the FTS table also writes this one.
pub const CREATE_TURNS_FTS_ROWS: &str = "
CREATE TABLE IF NOT EXISTS turns_fts_rows (
    fts_rowid   INTEGER PRIMARY KEY,
    session_id  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_fts_rows_session ON turns_fts_rows(session_id);
";

pub const CREATE_INGEST_LOG: &str = "
CREATE TABLE IF NOT EXISTS ingest_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    action      TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    details     TEXT
);
";

pub const CREATE_CONFIG: &str = "
CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT
);
";

pub const CREATE_INDEXES: &str = "
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project);
CREATE INDEX IF NOT EXISTS idx_sessions_agent ON sessions(agent);
CREATE INDEX IF NOT EXISTS idx_sessions_date ON sessions(start_time);
CREATE INDEX IF NOT EXISTS idx_sessions_favorite ON sessions(is_favorite) WHERE is_favorite = 1;
";

pub const CREATE_QUERY_CACHE: &str = "
CREATE TABLE IF NOT EXISTS query_cache (
    query_hash  TEXT PRIMARY KEY,
    original    TEXT NOT NULL,
    expanded    TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
";

/// Sessions `secall embed` found with every chunk embedded, under the model
/// and chunking recorded with them; later passes skip them instead of
/// re-chunking every session. A row stays true until the session's turns
/// change or one of its vectors is deleted, the only changes that can leave it
/// with chunks to embed, so the triggers in [`EMBED_COMPLETE_TRIGGERS`] drop
/// the row on those. Inserting vectors only completes a session and needs no
/// trigger.
pub const CREATE_EMBED_COMPLETE: &str = "
CREATE TABLE IF NOT EXISTS embed_complete (
    session_id  TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    chunking    TEXT NOT NULL
);
";

/// The `embed_complete` triggers, keyed by the table each one watches. A
/// trigger can only be created once its table exists, and `turn_vectors`
/// appears with the first embed.
pub const EMBED_COMPLETE_TRIGGERS: [(&str, &str); 3] = [
    (
        "turns",
        "
CREATE TRIGGER IF NOT EXISTS embed_complete_turn_insert AFTER INSERT ON turns BEGIN
    DELETE FROM embed_complete WHERE session_id = NEW.session_id;
END;
CREATE TRIGGER IF NOT EXISTS embed_complete_turn_update AFTER UPDATE ON turns BEGIN
    DELETE FROM embed_complete WHERE session_id IN (OLD.session_id, NEW.session_id);
END;
CREATE TRIGGER IF NOT EXISTS embed_complete_turn_delete AFTER DELETE ON turns BEGIN
    DELETE FROM embed_complete WHERE session_id = OLD.session_id;
END;
",
    ),
    (
        "sessions",
        "
CREATE TRIGGER IF NOT EXISTS embed_complete_session_delete AFTER DELETE ON sessions BEGIN
    DELETE FROM embed_complete WHERE session_id = OLD.id;
END;
",
    ),
    (
        "turn_vectors",
        "
CREATE TRIGGER IF NOT EXISTS embed_complete_vector_delete AFTER DELETE ON turn_vectors BEGIN
    DELETE FROM embed_complete WHERE session_id = OLD.session_id;
END;
",
    ),
];

pub const CREATE_GRAPH_NODES: &str = "
CREATE TABLE IF NOT EXISTS graph_nodes (
    id    TEXT PRIMARY KEY,
    type  TEXT NOT NULL,
    label TEXT NOT NULL,
    meta  TEXT
);
";

pub const CREATE_GRAPH_EDGES: &str = "
CREATE TABLE IF NOT EXISTS graph_edges (
    source     TEXT NOT NULL REFERENCES graph_nodes(id),
    target     TEXT NOT NULL REFERENCES graph_nodes(id),
    relation   TEXT NOT NULL,
    confidence TEXT NOT NULL DEFAULT 'EXTRACTED',
    weight     REAL DEFAULT 1.0,
    meta       TEXT,
    UNIQUE(source, target, relation)
);
";

pub const CREATE_GRAPH_INDEXES: &str = "
CREATE INDEX IF NOT EXISTS idx_graph_nodes_type ON graph_nodes(type);
CREATE INDEX IF NOT EXISTS idx_graph_edges_source ON graph_edges(source);
CREATE INDEX IF NOT EXISTS idx_graph_edges_target ON graph_edges(target);
CREATE INDEX IF NOT EXISTS idx_graph_edges_relation ON graph_edges(relation);
";

// P33 Task 00: Job 시스템용 jobs 테이블.
//
// status 값:
//   'started'     — 큐 진입 또는 spawn 직후
//   'running'     — 실제 phase 실행 중
//   'completed'   — 정상 종료
//   'failed'      — 에러로 종료
//   'interrupted' — 서버 재시작 등으로 중단
//
// kind 값: 'sync' | 'ingest' | 'wiki_update'
pub const CREATE_JOBS: &str = "
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,
    status        TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    completed_at  TEXT,
    error         TEXT,
    result        TEXT,
    metadata      TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_started_at ON jobs(started_at);
";

pub const CREATE_WIKI_VECTORS: &str = "
CREATE TABLE IF NOT EXISTS wiki_vectors (
    wiki_path     TEXT PRIMARY KEY,
    embedding     BLOB NOT NULL,
    model_id      TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wiki_vectors_model ON wiki_vectors(model_id);
";

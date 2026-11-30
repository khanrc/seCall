use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use secall_core::{
    ingest::{
        codex::read_rollout_launch, detect::find_codex_sessions,
        markdown::with_frontmatter_classification, Launch,
    },
    store::{get_default_db_path, Database},
    vault::Config,
};

use super::ingest::{apply_classification, compile_classification_rules, ClassifyInput};

/// Reclassify every session with the configured rules. This host's Codex
/// sessions first take their launch facts from their rollouts again, which
/// fills sessions indexed before the parser recorded them. The facts and type
/// go into the frontmatter of the vault Markdown this host rendered
/// (consumers of the vault read it there), then into the database.
pub async fn run_backfill(dry_run: bool) -> Result<()> {
    let config = Config::load_or_default();
    let classification = &config.ingest.classification;

    if classification.rules.is_empty() {
        eprintln!(
            "No classification rules found in config. \
             Add [[ingest.classification.rules]] to .secall.toml"
        );
        return Ok(());
    }

    let db_path = get_default_db_path();
    let db = Database::open(&db_path)?;
    let compiled_rules = compile_classification_rules(&config)?;
    let local_host = gethostname::gethostname().to_string_lossy().to_string();
    let rollout_launches = rollout_launches()?;

    let sessions = db.get_all_sessions_for_classify()?;
    let mut changed = 0usize;
    let mut launches_read = 0usize;
    let mut rewritten = 0usize;
    let mut failed = 0usize;
    for session in &sessions {
        let launch = rollout_launches.get(&session.id).unwrap_or(&session.launch);
        let launch_changed = *launch != session.launch;
        let new_type = apply_classification(
            &compiled_rules,
            &ClassifyInput {
                first_user_content: &session.first_user_content,
                project: session.project.as_deref(),
                launch,
            },
            &classification.default,
        );
        let type_changed = new_type != session.session_type;
        let short_id = &session.id[..8.min(session.id.len())];
        // Every file is checked, not only those whose type changes: before
        // classify wrote Markdown it changed only the database, leaving files
        // with the type they were rendered with.
        //
        // The Markdown goes first: the database decides whether a later run
        // sees a change, so a file left behind is retried only while the
        // database keeps the old facts or type.
        if let Some(path) = own_markdown(&db, &config, &session.id, &local_host)? {
            match update_markdown_classification(&path, launch, &new_type, dry_run) {
                Ok(MarkdownUpdate::Rewritten) => rewritten += 1,
                Ok(MarkdownUpdate::Current) => {}
                Ok(MarkdownUpdate::NoField) if type_changed || launch_changed => {
                    tracing::warn!(path = %path.display(), "no session_type in frontmatter")
                }
                Ok(MarkdownUpdate::NoField) => {}
                Err(e) => {
                    tracing::warn!(path = %path.display(), error = %e, "Markdown not updated; retried next run");
                    failed += 1;
                    continue;
                }
            }
        }
        if launch_changed {
            launches_read += 1;
            if !dry_run {
                db.update_session_launch(&session.id, launch)?;
            }
        }
        if !type_changed {
            continue;
        }
        changed += 1;
        if dry_run {
            eprintln!(
                "  [dry-run] {short_id}: {} → {new_type}",
                session.session_type
            );
            continue;
        }
        db.update_session_type(&session.id, &new_type)?;
        tracing::debug!(session = short_id, session_type = new_type, "classified");
    }

    eprintln!(
        "Classify {}complete: {changed} of {} sessions changed type, {launches_read} took launch facts from their rollouts, {rewritten} Markdown files {}",
        if dry_run { "(dry-run) " } else { "" },
        sessions.len(),
        if dry_run { "to update" } else { "updated" },
    );
    if failed > 0 {
        eprintln!(
            "  {failed} Markdown files could not be updated; their sessions keep their database facts and type until a run can update them"
        );
    }
    Ok(())
}

/// How each of this host's Codex rollouts says its session was launched, by
/// the session the rollout is indexed as.
fn rollout_launches() -> Result<HashMap<String, Launch>> {
    let mut launches = HashMap::new();
    for path in find_codex_sessions(None)? {
        match read_rollout_launch(&path) {
            Ok(Some((session_id, launch))) => {
                launches.insert(session_id, launch);
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "rollout header not read")
            }
        }
    }
    Ok(launches)
}

/// The Markdown file this host rendered for a session, if it exists. Another
/// host's Markdown is that host's to rewrite when it reclassifies, as each host
/// keeps its own classification.
fn own_markdown(
    db: &Database,
    config: &Config,
    session_id: &str,
    local_host: &str,
) -> Result<Option<PathBuf>> {
    if db.foreign_vault_path(session_id, local_host)?.is_some() {
        return Ok(None);
    }
    Ok(db
        .get_session_vault_path(session_id)?
        .filter(|p| !p.is_empty())
        .map(|p| config.vault.path.join(p))
        .filter(|path| path.is_file()))
}

enum MarkdownUpdate {
    Rewritten,
    Current,
    NoField,
}

/// Set the frontmatter launch facts and `session_type` of the Markdown at
/// `path`, writing the file only when they differ and this is not a dry run.
fn update_markdown_classification(
    path: &Path,
    launch: &Launch,
    session_type: &str,
    dry_run: bool,
) -> std::io::Result<MarkdownUpdate> {
    let content = std::fs::read_to_string(path)?;
    let Some(updated) = with_frontmatter_classification(&content, launch, session_type) else {
        return Ok(MarkdownUpdate::NoField);
    };
    if updated == content {
        return Ok(MarkdownUpdate::Current);
    }
    if !dry_run {
        std::fs::write(path, updated)?;
    }
    Ok(MarkdownUpdate::Rewritten)
}

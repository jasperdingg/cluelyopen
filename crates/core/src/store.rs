//! SQLite persistence for sessions and transcript segments.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

use crate::types::{Mode, NewSegment, SearchHit, Segment, Session, Source};

/// Schema migrations, applied in order. `PRAGMA user_version` records how many have run.
const MIGRATIONS: &[&str] = &[
    // v1: sessions, transcript segments, and one full-text index shared by everything searchable.
    r#"
    CREATE TABLE sessions (
        id          INTEGER PRIMARY KEY,
        mode        TEXT    NOT NULL,
        in_person   INTEGER NOT NULL,
        title       TEXT,
        started_at  INTEGER NOT NULL,
        ended_at    INTEGER,
        audio_path  TEXT
    );
    CREATE TABLE segments (
        id          INTEGER PRIMARY KEY,
        session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        source      TEXT    NOT NULL,
        start_ms    INTEGER NOT NULL,
        end_ms      INTEGER NOT NULL,
        text        TEXT    NOT NULL
    );
    CREATE INDEX segments_by_session ON segments(session_id, start_ms);
    CREATE VIRTUAL TABLE fts USING fts5(
        content, kind UNINDEXED, session_id UNINDEXED, ref_id UNINDEXED
    );
    CREATE TRIGGER segments_fts_insert AFTER INSERT ON segments BEGIN
        INSERT INTO fts(content, kind, session_id, ref_id)
        VALUES (new.text, 'segment', new.session_id, new.id);
    END;
    CREATE TRIGGER segments_fts_delete AFTER DELETE ON segments BEGIN
        DELETE FROM fts WHERE kind = 'segment' AND ref_id = old.id;
    END;
    "#,
];

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        let conn = Connection::open(path)
            .with_context(|| format!("opening database {}", path.display()))?;
        Store::init(conn)
    }

    pub fn open_in_memory() -> Result<Store> {
        Store::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Store> {
        conn.pragma_update(None, "foreign_keys", true)?;
        // journal_mode returns the resulting mode as a row, so it has to be read with query_row.
        conn.query_row("PRAGMA journal_mode = WAL", [], |r| r.get::<_, String>(0))?;
        let applied: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        for (i, sql) in MIGRATIONS.iter().enumerate().skip(applied as usize) {
            let version = i + 1;
            conn.execute_batch(&format!("BEGIN;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;"))
                .with_context(|| format!("applying database migration {version}"))?;
        }
        Ok(Store { conn })
    }

    pub fn create_session(&self, mode: Mode, in_person: bool, started_at: i64) -> Result<Session> {
        self.conn.execute(
            "INSERT INTO sessions (mode, in_person, started_at) VALUES (?1, ?2, ?3)",
            params![mode.as_str(), in_person, started_at],
        )?;
        Ok(Session {
            id: self.conn.last_insert_rowid(),
            mode,
            in_person,
            title: None,
            started_at,
            ended_at: None,
        })
    }

    pub fn end_session(&self, id: i64, ended_at: i64) -> Result<()> {
        self.conn.execute("UPDATE sessions SET ended_at = ?2 WHERE id = ?1", params![id, ended_at])?;
        Ok(())
    }

    pub fn get_session(&self, id: i64) -> Result<Option<Session>> {
        let session = self
            .conn
            .query_row(
                "SELECT id, mode, in_person, title, started_at, ended_at FROM sessions WHERE id = ?1",
                params![id],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    pub fn list_sessions(&self) -> Result<Vec<Session>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, mode, in_person, title, started_at, ended_at
             FROM sessions ORDER BY started_at DESC, id DESC",
        )?;
        let rows = stmt.query_map([], row_to_session)?;
        let sessions = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(sessions)
    }

    pub fn insert_segment(&self, s: &NewSegment) -> Result<Segment> {
        self.conn.execute(
            "INSERT INTO segments (session_id, source, start_ms, end_ms, text) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![s.session_id, s.source.as_str(), s.start_ms, s.end_ms, s.text],
        )?;
        Ok(Segment {
            id: self.conn.last_insert_rowid(),
            session_id: s.session_id,
            source: s.source,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
            text: s.text.clone(),
        })
    }

    pub fn delete_segments(&self, ids: &[i64]) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare("DELETE FROM segments WHERE id = ?1")?;
            for id in ids {
                stmt.execute(params![id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn segments(&self, session_id: i64) -> Result<Vec<Segment>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, session_id, source, start_ms, end_ms, text
             FROM segments WHERE session_id = ?1 ORDER BY start_ms, id",
        )?;
        let rows = stmt.query_map(params![session_id], row_to_segment)?;
        let segments = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(segments)
    }

    /// Full-text search. Every word in `query` is matched literally; FTS operators are not interpreted.
    pub fn search(&self, query: &str) -> Result<Vec<SearchHit>> {
        let Some(fts_query) = to_fts_query(query) else {
            return Ok(Vec::new());
        };
        let mut stmt = self.conn.prepare(
            "SELECT session_id, kind, ref_id, snippet(fts, 0, '[', ']', '…', 12)
             FROM fts WHERE fts MATCH ?1 ORDER BY rank LIMIT 200",
        )?;
        let rows = stmt.query_map(params![fts_query], |r| {
            Ok(SearchHit { session_id: r.get(0)?, kind: r.get(1)?, ref_id: r.get(2)?, snippet: r.get(3)? })
        })?;
        let hits = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(hits)
    }

    /// Ends sessions left open by a crash, at the time of their last saved segment.
    pub fn close_dangling_sessions(&self) -> Result<usize> {
        let n = self.conn.execute(
            "UPDATE sessions SET ended_at = started_at + COALESCE(
                 (SELECT MAX(end_ms) FROM segments WHERE segments.session_id = sessions.id), 0)
             WHERE ended_at IS NULL",
            [],
        )?;
        Ok(n)
    }
}

/// Quotes each word so FTS5 matches it as a phrase. Words with no letters or digits are dropped.
fn to_fts_query(input: &str) -> Option<String> {
    let terms: Vec<String> = input
        .split_whitespace()
        .filter(|t| t.chars().any(char::is_alphanumeric))
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    let mode: String = row.get(1)?;
    Ok(Session {
        id: row.get(0)?,
        mode: Mode::parse(&mode).ok_or_else(|| bad_value(1, &mode))?,
        in_person: row.get(2)?,
        title: row.get(3)?,
        started_at: row.get(4)?,
        ended_at: row.get(5)?,
    })
}

fn row_to_segment(row: &rusqlite::Row<'_>) -> rusqlite::Result<Segment> {
    let source: String = row.get(2)?;
    Ok(Segment {
        id: row.get(0)?,
        session_id: row.get(1)?,
        source: Source::parse(&source).ok_or_else(|| bad_value(2, &source))?,
        start_ms: row.get(3)?,
        end_ms: row.get(4)?,
        text: row.get(5)?,
    })
}

fn bad_value(column: usize, value: &str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        column,
        rusqlite::types::Type::Text,
        format!("unexpected value {value:?}").into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Mode, NewSegment, Source};

    fn seg(session_id: i64, source: Source, start_ms: i64, end_ms: i64, text: &str) -> NewSegment {
        NewSegment { session_id, source, start_ms, end_ms, text: text.to_string() }
    }

    #[test]
    fn reopening_a_database_keeps_data_and_skips_applied_migrations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app.db");
        let id = Store::open(&path).unwrap().create_session(Mode::Meeting, false, 1_000).unwrap().id;
        let store = Store::open(&path).unwrap();
        assert_eq!(store.get_session(id).unwrap().unwrap().started_at, 1_000);
    }

    #[test]
    fn lists_sessions_newest_first() {
        let store = Store::open_in_memory().unwrap();
        store.create_session(Mode::Meeting, false, 1_000).unwrap();
        store.create_session(Mode::Lecture, true, 2_000).unwrap();
        let list = store.list_sessions().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].mode, Mode::Lecture);
        assert!(list[0].in_person);
        assert_eq!(list[0].ended_at, None);
    }

    #[test]
    fn end_session_sets_ended_at() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 1_000).unwrap();
        store.end_session(s.id, 9_000).unwrap();
        assert_eq!(store.get_session(s.id).unwrap().unwrap().ended_at, Some(9_000));
    }

    #[test]
    fn segments_come_back_in_time_order() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        store.insert_segment(&seg(s.id, Source::Them, 5_000, 6_000, "second")).unwrap();
        let first = store.insert_segment(&seg(s.id, Source::Me, 1_000, 2_000, "first")).unwrap();
        assert_eq!(first.text, "first");
        assert_eq!(first.source, Source::Me);
        let texts: Vec<String> = store.segments(s.id).unwrap().into_iter().map(|x| x.text).collect();
        assert_eq!(texts, vec!["first", "second"]);
    }

    #[test]
    fn search_finds_words_and_forgets_deleted_segments() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        let a = store.insert_segment(&seg(s.id, Source::Them, 0, 1_000, "the budget is approved")).unwrap();
        store.insert_segment(&seg(s.id, Source::Me, 1_000, 2_000, "great news")).unwrap();
        let hits = store.search("budget").unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].ref_id, a.id);
        assert_eq!(hits[0].kind, "segment");
        assert!(hits[0].snippet.contains("[budget]"), "{}", hits[0].snippet);
        store.delete_segments(&[a.id]).unwrap();
        assert!(store.search("budget").unwrap().is_empty());
        assert_eq!(store.segments(s.id).unwrap().len(), 1);
    }

    #[test]
    fn search_treats_punctuation_and_operators_literally() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_session(Mode::Meeting, false, 0).unwrap();
        store.insert_segment(&seg(s.id, Source::Me, 0, 1_000, "don't ship AND wait")).unwrap();
        for q in ["don't", "\"", "AND", "ship*", "NEAR(", "  ", "wait -ship"] {
            assert!(store.search(q).is_ok(), "query {q:?} errored");
        }
        assert_eq!(store.search("don't").unwrap().len(), 1);
        assert!(store.search("\"").unwrap().is_empty());
    }

    #[test]
    fn close_dangling_sessions_ends_them_at_their_last_segment() {
        let store = Store::open_in_memory().unwrap();
        let open = store.create_session(Mode::Meeting, false, 10_000).unwrap();
        store.insert_segment(&seg(open.id, Source::Me, 1_000, 4_000, "hi")).unwrap();
        let empty = store.create_session(Mode::Lecture, false, 20_000).unwrap();
        let done = store.create_session(Mode::Meeting, false, 30_000).unwrap();
        store.end_session(done.id, 35_000).unwrap();

        assert_eq!(store.close_dangling_sessions().unwrap(), 2);
        assert_eq!(store.get_session(open.id).unwrap().unwrap().ended_at, Some(14_000));
        assert_eq!(store.get_session(empty.id).unwrap().unwrap().ended_at, Some(20_000));
        assert_eq!(store.get_session(done.id).unwrap().unwrap().ended_at, Some(35_000));
    }
}

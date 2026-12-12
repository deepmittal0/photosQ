import json
import sqlite3
from pathlib import Path

import sqlite_vec

from photosq.config import CFG

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,
  sha256 TEXT UNIQUE NOT NULL,
  width INTEGER, height INTEGER,
  taken_at TEXT,
  gps_lat REAL, gps_lon REAL,
  camera TEXT,
  indexed_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY,
  asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  conf REAL NOT NULL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,
  kind TEXT DEFAULT 'object'
);
CREATE INDEX IF NOT EXISTS idx_det_label ON detections(label);
CREATE INDEX IF NOT EXISTS idx_det_asset ON detections(asset_id);
CREATE VIRTUAL TABLE IF NOT EXISTS ocr USING fts5(text, asset_id UNINDEXED);
CREATE TABLE IF NOT EXISTS index_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


_SCHEMA_VERSION = 3


def filename_key(path: str) -> str:
    return Path(path).stem.casefold().replace("-", " ").replace("_", " ")


def _initialize(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA user_version").fetchone()[0] >= _SCHEMA_VERSION:
        return
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    dim = int(CFG.models.embed_dim)
    if not 1 <= dim <= 8192:
        raise ValueError("Embedding dimensions must be between 1 and 8192.")
    db.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_assets USING vec0("
        f"asset_id INTEGER PRIMARY KEY, embedding FLOAT[{dim}] distance_metric=cosine)"
    )
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone()[0] >= _SCHEMA_VERSION:
            return
        columns = {row[1] for row in db.execute("PRAGMA table_info(assets)")}
        for name, kind in (
            ("source_size", "INTEGER"),
            ("source_mtime_ns", "INTEGER"),
            ("source_ctime_ns", "INTEGER"),
            ("ai_signature", "TEXT"),
            ("filename_key", "TEXT"),
        ):
            if name not in columns:
                db.execute(f"ALTER TABLE assets ADD COLUMN {name} {kind}")
        db.execute("CREATE INDEX IF NOT EXISTS assets_by_date ON assets(taken_at DESC, id DESC)")
        db.execute("UPDATE assets SET filename_key=photosq_filename_key(path) WHERE filename_key IS NULL")
        db.execute("CREATE INDEX IF NOT EXISTS assets_unkeyed ON assets(id) WHERE filename_key IS NULL")
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS filename_fts USING fts5("
            "filename_key, content='assets', content_rowid='id', tokenize='trigram')"
        )
        db.execute("INSERT INTO filename_fts(filename_fts) VALUES ('rebuild')")
        db.execute("""CREATE TRIGGER IF NOT EXISTS filename_insert AFTER INSERT ON assets
            WHEN new.filename_key IS NOT NULL BEGIN
            INSERT INTO filename_fts(rowid, filename_key) VALUES (new.id, new.filename_key); END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS filename_delete AFTER DELETE ON assets
            WHEN old.filename_key IS NOT NULL BEGIN
            INSERT INTO filename_fts(filename_fts, rowid, filename_key)
                VALUES ('delete', old.id, old.filename_key); END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS filename_update AFTER UPDATE OF filename_key ON assets
            WHEN old.filename_key IS NOT new.filename_key BEGIN
            INSERT INTO filename_fts(filename_fts, rowid, filename_key)
                SELECT 'delete', old.id, old.filename_key WHERE old.filename_key IS NOT NULL;
            INSERT INTO filename_fts(rowid, filename_key)
                SELECT new.id, new.filename_key WHERE new.filename_key IS NOT NULL; END""")
        db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")


def connect(path: str | None = None) -> sqlite3.Connection:
    db = sqlite3.connect(path or CFG.paths.db, timeout=30)
    try:
        db.enable_load_extension(True)
        try:
            sqlite_vec.load(db)
        finally:
            db.enable_load_extension(False)
        db.execute("PRAGMA foreign_keys=ON")
        db.create_function("photosq_filename_key", 1, filename_key, deterministic=True)
        _initialize(db)
    except BaseException:
        db.close()
        raise
    return db


def embedding_space() -> str:
    return json.dumps(
        [CFG.models.clip_model, CFG.models.clip_pretrained, int(CFG.models.embed_dim)],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def embedding_compatible(db: sqlite3.Connection) -> bool:
    row = db.execute("SELECT value FROM index_metadata WHERE key='embedding_space'").fetchone()
    return row is None or row[0] == embedding_space()


def claim_embedding_space(db: sqlite3.Connection) -> None:
    db.execute(
        "INSERT OR IGNORE INTO index_metadata(key,value) VALUES ('embedding_space',?)",
        (embedding_space(),),
    )
    if not embedding_compatible(db):
        raise ValueError(
            "This index uses a different embedding model. Set PHOTOSQ_DB to a new database and reindex."
        )

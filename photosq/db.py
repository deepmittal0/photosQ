import sqlite3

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
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    db = sqlite3.connect(path or CFG.paths.db, timeout=30)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.executescript(SCHEMA)
    db.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_assets USING vec0("
        f"asset_id INTEGER PRIMARY KEY, embedding FLOAT[{CFG.models.embed_dim}] distance_metric=cosine)"
    )
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    return db

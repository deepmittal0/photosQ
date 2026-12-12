import logging
from contextlib import closing
from pathlib import Path

from sqlite_vec import serialize_float32
from tqdm import tqdm

from photosq import db as DB
from photosq.indexer import detect, embed, exif, ocr, scanner
from photosq.search.parser import singular

LOG = logging.getLogger(__name__)


def index_folder(root: str, db_path: str | None = None, *, ai: bool = False):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Not a folder: {root}")
    added = skipped = failed = 0
    with closing(DB.connect(db_path)) as db:
        for path, sha in tqdm(scanner.walk(str(root)), desc="indexing", unit="photo"):
            previous = db.execute("SELECT id, path FROM assets WHERE sha256 = ?", (sha,)).fetchone()
            if previous and Path(previous[1]).is_file():
                has_vector = db.execute(
                    "SELECT 1 FROM vec_assets WHERE asset_id = ?", (previous[0],)
                ).fetchone()
                if not ai or has_vector:
                    skipped += 1
                    continue
                path = previous[1]
            try:
                meta = exif.read_exif(path)
            except (OSError, ValueError, SyntaxError) as exc:
                LOG.warning("Skipping unreadable image %s: %s", path, exc)
                failed += 1
                continue
            labels, text, vector = [], "", None
            if ai:
                labels = detect.tag_image(path)
                text = ocr.read_text(path)
                vector = serialize_float32(embed.embed_image(path))
            with db:
                old = db.execute("SELECT id FROM assets WHERE path = ? OR sha256 = ?", (path, sha)).fetchall()
                for (aid,) in old:
                    db.execute("DELETE FROM ocr WHERE asset_id = ?", (aid,))
                    db.execute("DELETE FROM vec_assets WHERE asset_id = ?", (aid,))
                    db.execute("DELETE FROM assets WHERE id = ?", (aid,))
                aid = db.execute(
                    """INSERT INTO assets(path,sha256,width,height,taken_at,camera,gps_lat,gps_lon)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        path,
                        sha,
                        meta["width"],
                        meta["height"],
                        meta["taken_at"],
                        meta["camera"],
                        meta["gps_lat"],
                        meta["gps_lon"],
                    ),
                ).lastrowid
                db.executemany(
                    "INSERT INTO detections(asset_id,label,conf,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?)",
                    [(aid, singular(label.casefold()), conf, *box) for label, conf, box in labels],
                )
                if text:
                    db.execute("INSERT INTO ocr(text,asset_id) VALUES(?,?)", (text, aid))
                if vector is not None:
                    db.execute("INSERT INTO vec_assets(asset_id,embedding) VALUES(?,?)", (aid, vector))
            added += 1
    return added, skipped, failed

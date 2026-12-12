import hashlib
import json
import logging
import os
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from PIL import Image
from sqlite_vec import serialize_float32
from tqdm import tqdm

from photosq import db as DB
from photosq.config import CFG
from photosq.indexer import detect, embed, exif, ocr, scanner
from photosq.search.parser import singular

LOG = logging.getLogger(__name__)
_SOURCE = "source_size,source_mtime_ns,source_ctime_ns"


def _ai_signature() -> str:
    versions = {}
    for name in ("ultralytics", "open_clip_torch", "rapidocr"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    payload = [1, vars(CFG.models), CFG.thresholds.det_conf, CFG.thresholds.ocr_min_score, versions]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _path_has_stamp(path: str, stamp: tuple) -> bool:
    try:
        return scanner.signature(os.stat(path, follow_symlinks=False)) == stamp and not os.path.islink(path)
    except OSError:
        return False


def index_folder(root: str, db_path: str | None = None, *, ai: bool = False):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Not a folder: {root}")
    signature = _ai_signature() if ai else None
    added = skipped = failed = 0
    with closing(DB.connect(db_path)) as db:
        if ai and not DB.embedding_compatible(db):
            raise ValueError(
                "This index uses a different embedding model. Set PHOTOSQ_DB to a new database and reindex."
            )
        for path, stamp in tqdm(scanner.walk(str(root)), desc="indexing", unit="photo"):
            current = db.execute(
                f"SELECT id,sha256,ai_signature,{_SOURCE} FROM assets WHERE path=?", (path,)
            ).fetchone()
            if current and tuple(current[3:]) == stamp and (not ai or current[2] == signature):
                skipped += 1
                continue
            try:
                sha = current[1] if current and tuple(current[3:]) == stamp else scanner.sha256_of(path)
                existing = db.execute(
                    f"SELECT id,path,ai_signature,{_SOURCE} FROM assets WHERE sha256=?", (sha,)
                ).fetchone()
                if existing and existing[1] != path and _path_has_stamp(existing[1], tuple(existing[3:])):
                    if not ai or existing[2] == signature:
                        skipped += 1
                        continue
                    path, stamp = existing[1], tuple(existing[3:])
                    current = (existing[0], sha, existing[2], *stamp)
                if existing and (not ai or existing[2] == signature):
                    # A move or metadata-only touch should preserve the row and model artifacts.
                    if not _path_has_stamp(path, stamp):
                        raise OSError("File changed while it was being read")
                    with db:
                        if current and current[0] != existing[0]:
                            _delete_asset(db, current[0])
                        db.execute(
                            """UPDATE assets SET path=?,filename_key=?,source_size=?,source_mtime_ns=?,source_ctime_ns=?
                               WHERE id=?""",
                            (path, DB.filename_key(path), *stamp, existing[0]),
                        )
                    if current and current[0] == existing[0]:
                        skipped += 1
                    else:
                        added += 1
                    continue
                meta = exif.read_exif(path)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                LOG.warning("Skipping unreadable image %s: %s", path, exc)
                failed += 1
                continue

            labels, text, vector = [], "", None
            if ai:
                labels = detect.tag_image(path)
                text = ocr.read_text(path)
                vector = serialize_float32(embed.embed_image(path))
                if len(vector) != 4 * int(CFG.models.embed_dim):
                    raise ValueError("Embedding dimension differs from configuration; use a new index.")
            if not _path_has_stamp(path, stamp):
                LOG.warning("Skipping %s because it changed during inference; run index again.", path)
                failed += 1
                continue

            values = (
                path,
                sha,
                meta["width"],
                meta["height"],
                meta["taken_at"],
                meta["camera"],
                meta["gps_lat"],
                meta["gps_lon"],
                *stamp,
                signature,
                DB.filename_key(path),
            )
            with db:
                keep = existing[0] if existing else current[0] if current else None
                if current and current[0] != keep:
                    _delete_asset(db, current[0])
                if keep is None:
                    keep = db.execute(
                        """INSERT INTO assets(path,sha256,width,height,taken_at,camera,gps_lat,gps_lon,
                                              source_size,source_mtime_ns,source_ctime_ns,ai_signature,filename_key)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        values,
                    ).lastrowid
                else:
                    _delete_artifacts(db, keep)
                    db.execute(
                        """UPDATE assets SET path=?,sha256=?,width=?,height=?,taken_at=?,camera=?,gps_lat=?,
                                             gps_lon=?,source_size=?,source_mtime_ns=?,source_ctime_ns=?,
                                             ai_signature=?,filename_key=? WHERE id=?""",
                        (*values, keep),
                    )
                db.executemany(
                    "INSERT INTO detections(asset_id,label,conf,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?)",
                    [(keep, singular(label.casefold()), conf, *box) for label, conf, box in labels],
                )
                if text:
                    db.execute("INSERT INTO ocr(text,asset_id) VALUES(?,?)", (text, keep))
                if vector is not None:
                    DB.claim_embedding_space(db)
                    db.execute("INSERT INTO vec_assets(asset_id,embedding) VALUES(?,?)", (keep, vector))
            added += 1
    return added, skipped, failed


def _delete_artifacts(db, aid):
    for table in ("ocr", "vec_assets", "detections"):
        db.execute(f"DELETE FROM {table} WHERE asset_id=?", (aid,))


def _delete_asset(db, aid):
    _delete_artifacts(db, aid)
    db.execute("DELETE FROM assets WHERE id=?", (aid,))

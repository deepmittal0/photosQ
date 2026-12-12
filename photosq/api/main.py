import logging
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from photosq import db as DB
from photosq.search import parser, ranker, retriever

_STATIC = Path(__file__).resolve().parents[1] / "static" / "index.html"
LOG = logging.getLogger(__name__)


def _encode_photo(path: str, edge: int, quality: int) -> bytes:
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        image.thumbnail((edge, edge))
        buffer = BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=quality)
        return buffer.getvalue()


@lru_cache(maxsize=192)
def _thumbnail(path: str, mtime_ns: int, ctime_ns: int, size: int) -> bytes:
    """Process-local bounded cache; source stamp invalidates changed files."""
    return _encode_photo(path, 480, 78)


def create_app(db_path=None, *, ai=False):
    app = FastAPI(title="photosQ")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(_STATIC, media_type="text/html")

    def item(row, score=None, matched=None, boxes=None):
        aid, path, w, h, taken = row
        return {
            "id": aid,
            "name": Path(path).name,
            "w": w,
            "h": h,
            "taken_at": taken,
            "score": score,
            "matched": matched or {},
            "boxes": boxes or [],
        }

    @app.get("/assets")
    def assets(limit: int = Query(60, ge=1, le=200), offset: int = Query(0, ge=0)):
        with closing(DB.connect(db_path)) as db:
            rows = db.execute(
                "SELECT id,path,width,height,taken_at FROM assets ORDER BY taken_at DESC,id DESC LIMIT ? OFFSET ?",
                (limit + 1, offset),
            ).fetchall()
        results = [item(row) for row in rows[:limit] if Path(row[1]).is_file()]
        return {
            "results": results,
            "count": len(results),
            "next_offset": offset + limit if len(rows) > limit else None,
        }

    @app.get("/search")
    def search(
        q: str = Query(..., min_length=1, max_length=250),
        limit: int = Query(60, ge=1, le=200),
        verify: bool = False,
    ):
        if not q.strip():
            raise HTTPException(422, "Enter a search term.")
        if verify and not ai:
            raise HTTPException(400, "Start photosq serve --ai to verify custom object phrases.")
        filters = parser.parse(q)
        warnings = []

        def model_warning(channel: str, error: Exception):
            LOG.warning("Search model unavailable (%s): %s", channel, type(error).__name__)
            warnings.append(
                "Visual similarity is unavailable. Results use the working search methods."
                if channel == "scene"
                else "Extra object verification is unavailable. Stored detection results are still shown."
            )

        with closing(DB.connect(db_path)) as db:
            compatible = not ai or DB.embedding_compatible(db)
            if not compatible:
                warnings.append(
                    "This index uses different visual weights. Create a fresh index to search by scene."
                )
            scores = retriever.search(
                db, filters, verify=verify, semantic=ai and compatible, on_model_error=model_warning
            )
            ranked = ranker.rank(scores, limit)
            results = []
            ids = [aid for aid, _, _ in ranked]
            if ids:
                keys = ",".join("?" for _ in ids)
                rows = {
                    row[0]: row
                    for row in db.execute(
                        f"SELECT id,path,width,height,taken_at FROM assets WHERE id IN ({keys})", ids
                    )
                }
                by_id = {}
                labels = filters["objects"]
                if labels:
                    label_keys = ",".join("?" for _ in labels)
                    for aid, *box in db.execute(
                        f"""SELECT asset_id,label,conf,x1,y1,x2,y2 FROM detections
                            WHERE asset_id IN ({keys}) AND label IN ({label_keys})""",
                        (*ids, *labels),
                    ):
                        by_id.setdefault(aid, []).append(
                            dict(zip(("label", "conf", "x1", "y1", "x2", "y2"), box))
                        )
                results = [
                    item(rows[aid], round(score, 3), matched, by_id.get(aid))
                    for aid, score, matched in ranked
                    if aid in rows
                ]
        return {
            "query": q,
            "filters": filters,
            "count": len(results),
            "results": results,
            "warnings": warnings,
        }

    @app.get("/img/{asset_id}")
    def image(asset_id: int, request: Request, size: Literal["thumb", "preview"] = "preview"):
        with closing(DB.connect(db_path)) as db:
            row = db.execute("SELECT path FROM assets WHERE id=?", (asset_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Photo no longer available.")
        try:
            path = Path(row[0])
            if path.is_symlink() or not path.is_file():
                raise OSError("Photo no longer available.")
            stamp = path.stat()
            identity = (asset_id, size, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)
            etag = 'W/"' + sha256(repr(identity).encode()).hexdigest()[:24] + '"'
            headers = {
                "Cache-Control": "private, no-cache",
                "ETag": etag,
                "X-Content-Type-Options": "nosniff",
            }
            if etag in [tag.strip() for tag in request.headers.get("if-none-match", "").split(",")]:
                return Response(status_code=304, headers=headers)
            if size == "thumb":
                data = _thumbnail(str(path), stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size)
            else:
                data = _encode_photo(str(path), 1600, 87)
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(404, "Photo cannot be displayed.") from None
        return Response(data, media_type="image/jpeg", headers=headers)

    @app.get("/stats")
    def stats():
        with closing(DB.connect(db_path)) as db:
            counts = {
                table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("assets", "detections", "ocr", "vec_assets")
            }
            semantic = ai and DB.embedding_compatible(db)
        return {**counts, "ai": semantic}

    return app


app = create_app()

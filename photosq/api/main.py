from contextlib import closing
from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from photosq import db as DB
from photosq.search import parser, ranker, retriever

_STATIC = Path(__file__).resolve().parents[1] / "static" / "index.html"
_inference = Lock()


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
                (limit, offset),
            ).fetchall()
        results = [item(row) for row in rows if Path(row[1]).is_file()]
        return {
            "results": results,
            "count": len(results),
            "next_offset": offset + limit if len(rows) == limit else None,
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
        with closing(DB.connect(db_path)) as db:
            with _inference:
                scores = retriever.search(db, filters, verify=verify, semantic=ai)
            results = []
            for aid, score, matched in ranker.rank(scores, limit):
                row = db.execute(
                    "SELECT id,path,width,height,taken_at FROM assets WHERE id=?", (aid,)
                ).fetchone()
                boxes = []
                for label in filters["objects"]:
                    boxes.extend(
                        dict(zip(("label", "conf", "x1", "y1", "x2", "y2"), box))
                        for box in db.execute(
                            "SELECT label,conf,x1,y1,x2,y2 FROM detections WHERE asset_id=? AND label=?",
                            (aid, label),
                        )
                    )
                results.append(item(row, round(score, 3), matched, boxes))
        return {"query": q, "filters": filters, "count": len(results), "results": results}

    @app.get("/img/{asset_id}")
    def image(asset_id: int):
        with closing(DB.connect(db_path)) as db:
            row = db.execute("SELECT path FROM assets WHERE id=?", (asset_id,)).fetchone()
        if row is None or not Path(row[0]).is_file():
            raise HTTPException(404, "Photo no longer available.")
        try:
            with Image.open(row[0]) as original:
                image = ImageOps.exif_transpose(original)
                image.thumbnail((1600, 1600))
                buffer = BytesIO()
                image.convert("RGB").save(buffer, "JPEG", quality=87)
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(404, "Photo cannot be displayed.") from None
        return Response(
            buffer.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=120", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/stats")
    def stats():
        with closing(DB.connect(db_path)) as db:
            counts = {
                table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("assets", "detections", "ocr", "vec_assets")
            }
        return {**counts, "ai": ai}

    return app


app = create_app()

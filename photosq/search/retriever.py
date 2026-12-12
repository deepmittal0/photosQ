from pathlib import Path

from sqlite_vec import serialize_float32

from photosq.config import CFG


def search(db, filters: dict, verify: bool = False, semantic: bool = True) -> dict:
    """Combine stored detector labels, OCR, filenames, date filters, and optional vectors."""
    scores = {}
    pure_date = bool(filters["date_range"] and not filters["objects"] and not filters["ocr_terms"])
    quoted = bool(filters.get("quoted"))
    objects = filters["objects"]
    count = filters["count"]
    if semantic and not pure_date and not quoted and count is None:
        size = db.execute("SELECT COUNT(*) FROM vec_assets").fetchone()[0]
        if size:
            from photosq.indexer import embed

            rows = db.execute(
                "SELECT asset_id, distance FROM vec_assets WHERE embedding MATCH ? AND k = ?",
                (
                    serialize_float32(embed.embed_text(filters["scene_query"])),
                    min(size, CFG.thresholds.topk_candidates),
                ),
            )
            for aid, distance in rows:
                if distance < 1:
                    scores.setdefault(aid, {})["scene"] = 1 - distance

    label_hits = set()
    for obj in objects:
        for aid, hits in db.execute(
            "SELECT asset_id, COUNT(*) FROM detections WHERE label = ? GROUP BY asset_id", (obj,)
        ):
            if count is None or hits == count:
                scores.setdefault(aid, {}).update(object=min(1.0, 0.6 + 0.1 * hits), count=hits)
                label_hits.add(aid)

    terms = filters["ocr_terms"]
    if terms and count is None:
        match = (" AND " if quoted else " OR ").join('"' + t.replace('"', '""') + '"' for t in terms)
        for (aid,) in db.execute("SELECT asset_id FROM ocr WHERE ocr MATCH ?", (match,)):
            scores.setdefault(aid, {})["text"] = 1.0

    for aid, path, taken in db.execute("SELECT id, path, taken_at FROM assets"):
        if not Path(path).is_file():
            scores.pop(aid, None)
            continue
        day = taken[:10] if taken else None
        dr = filters["date_range"]
        hours = filters.get("hour_range")
        if dr and (not day or not dr[0] <= day <= dr[1]):
            scores.pop(aid, None)
            continue
        if hours:
            hour = int(taken[11:13]) if taken and taken[11:13].isdigit() else None
            start, end = hours
            if hour is None or not (start <= hour <= end if start <= end else hour >= start or hour <= end):
                scores.pop(aid, None)
                continue
        if count is not None and aid not in label_hits:
            scores.pop(aid, None)
            continue
        name = Path(path).stem.casefold().replace("-", " ").replace("_", " ")
        if pure_date:
            scores.setdefault(aid, {})["date"] = 1.0
        elif terms and not quoted and count is None and all(t.casefold() in name for t in terms):
            scores.setdefault(aid, {})["filename"] = 1.0

    if verify and objects and count is None and not quoted:
        from photosq.indexer import detect

        candidates = sorted(scores, key=lambda aid: scores[aid].get("scene", 0), reverse=True)
        for aid in candidates[: CFG.thresholds.verify_top]:
            if aid not in label_hits:
                (path,) = db.execute("SELECT path FROM assets WHERE id = ?", (aid,)).fetchone()
                if confidence := detect.verify_phrase(path, objects[0]):
                    scores[aid]["object"] = confidence
    return scores

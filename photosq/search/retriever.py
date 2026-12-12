"""Candidate retrieval with explicit hard filters and bounded evidence streams."""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from threading import Lock

from sqlite_vec import serialize_float32

from photosq.config import CFG

_MODEL_LOCK = Lock()
# Limit per lexical channel independently of the user-facing result count.
_MAX_CANDIDATES = 400
_SQLITE_VEC_MAX_K = 4096


def _date_time_filters(filters):
    clauses, args = [], []
    if day_range := filters["date_range"]:
        start, inclusive_end = day_range
        end = (date.fromisoformat(inclusive_end) + timedelta(days=1)).isoformat()
        clauses.extend(("a.taken_at >= ?", "a.taken_at < ?"))
        args.extend((start, end))
    if hours := filters.get("hour_range"):
        hour = "substr(a.taken_at, 12, 2)"
        start, end = (f"{h:02}" for h in hours)
        clauses.append(f"{hour} GLOB '[0-2][0-9]'")
        relation = "AND" if start <= end else "OR"
        clauses.append(f"({hour} >= ? {relation} {hour} <= ?)")
        args.extend((start, end))
    return " AND ".join(clauses) or "1=1", tuple(args)


def _fts_phrase(text):
    return '"' + text.replace('"', '""') + '"'


def _join_query(db, clause, args):
    return db.execute(
        f"SELECT a.id FROM assets a WHERE {clause} ORDER BY a.taken_at DESC, a.id DESC LIMIT ?",
        (*args, _MAX_CANDIDATES),
    )


def _filename_candidates(db, terms, scope, scope_args):
    selected_terms = tuple(dict.fromkeys(terms))
    # FTS5 trigrams narrow substrings without changing the public filename semantics.
    # Two-character-only queries can't use those trigrams; they stay entirely in SQLite.
    long_terms = [term for term in selected_terms if len(term) >= 3]
    all_terms = " AND ".join("instr(a.filename_key, ?) > 0" for _ in selected_terms)
    index_gate = ""
    index_args = ()
    if long_terms:
        index_gate = "a.id IN (SELECT rowid FROM filename_fts WHERE filename_fts MATCH ?) AND "
        index_args = (" AND ".join(map(_fts_phrase, long_terms)),)
    indexed = _join_query(
        db, f"{scope} AND {index_gate}{all_terms}", (*scope_args, *index_args, *selected_terms)
    )
    yield from indexed
    # Nullable during legacy migration/raw inserts; the normal indexing path always writes the key.
    fallback_terms = " AND ".join("instr(photosq_filename_key(a.path), ?) > 0" for _ in selected_terms)
    yield from _join_query(
        db, f"{scope} AND a.filename_key IS NULL AND {fallback_terms}", (*scope_args, *selected_terms)
    )


def _object_candidates(db, objects, count, scope, scope_args):
    if not objects:
        return []
    placeholders = ",".join("?" for _ in objects)
    count_condition = "HAVING count(*) = ?" if count is not None else ""
    args = (*objects, *scope_args, *((count,) if count is not None else ()))
    return db.execute(
        f"""SELECT a.id, d.label, count(*) AS hits, max(d.conf) AS confidence
        FROM detections d JOIN assets a ON a.id = d.asset_id
        WHERE d.label IN ({placeholders}) AND {scope}
        GROUP BY a.id, d.label {count_condition}
        ORDER BY confidence DESC, a.id DESC, d.label
        LIMIT ?""",
        (*args, _MAX_CANDIDATES),
    )


def _ocr_match(terms):
    return " AND ".join(map(_fts_phrase, dict.fromkeys(terms)))


def _ocr_candidates(db, terms, scope, scope_args):
    if not terms:
        return []
    match = _ocr_match(terms)
    return db.execute(
        f"""SELECT a.id FROM ocr JOIN assets a ON a.id = ocr.asset_id
        WHERE ocr MATCH ? AND {scope} ORDER BY rank, a.id DESC LIMIT ?""",
        (match, *scope_args, _MAX_CANDIDATES),
    )


def _semantic_candidates(db, phrase, scope, scope_args, on_model_error):
    allowed = "" if scope == "1=1" else f" AND asset_id IN (SELECT a.id FROM assets a WHERE {scope})"
    if not db.execute(f"SELECT 1 FROM vec_assets WHERE 1=1{allowed} LIMIT 1", scope_args).fetchone():
        return []
    from photosq.indexer import embed

    try:
        with _MODEL_LOCK:
            vector = embed.embed_text(phrase)
    except (ImportError, OSError, RuntimeError) as exc:
        if on_model_error is None:
            raise
        on_model_error("scene", exc)
        return []
    k = min(_SQLITE_VEC_MAX_K, max(1, CFG.thresholds.topk_candidates))
    rows = db.execute(
        f"SELECT asset_id, distance FROM vec_assets WHERE embedding MATCH ? AND k = ?{allowed}",
        (serialize_float32(vector), k, *scope_args),
    )
    minimum = getattr(CFG.thresholds, "scene_min_similarity", 0.10)
    return [(aid, 1 - distance) for aid, distance in rows if distance is not None and 1 - distance >= minimum]


def _available_paths(db, asset_ids):
    """Touch only shortlisted sources, not the whole library."""
    paths = {}
    remaining = list(asset_ids)
    for start in range(0, len(remaining), 500):
        chunk = remaining[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        for aid, path in db.execute(f"SELECT id, path FROM assets WHERE id IN ({placeholders})", chunk):
            if Path(path).is_file():
                paths[aid] = path
    return paths


def search(
    db,
    filters: dict,
    verify: bool = False,
    semantic: bool = True,
    *,
    on_model_error: Callable[[str, Exception], None] | None = None,
) -> dict:
    """Return bounded candidates with truthful, per-modality match evidence."""
    terms = filters["ocr_terms"]
    objects = filters["objects"]
    count = filters["count"]
    quoted = bool(filters.get("quoted"))
    scope, scope_args = _date_time_filters(filters)
    filter_only = scope != "1=1" and not objects and not terms
    scores = {}

    if filter_only:
        evidence = "date" if filters["date_range"] else "time"
        scores = {aid: {evidence: 1.0} for (aid,) in _join_query(db, scope, scope_args)}
    elif quoted and count is None:
        # A quoted phrase must actually match OCR, never a filename or an unrelated detector tag.
        scores = {aid: {"text": 1.0} for (aid,) in _ocr_candidates(db, terms, scope, scope_args)}
    elif not quoted and count is None:
        for (aid,) in _filename_candidates(db, terms, scope, scope_args) if terms else ():
            scores.setdefault(aid, {})["filename"] = 1.0
        for (aid,) in _ocr_candidates(db, terms, scope, scope_args):
            scores.setdefault(aid, {})["text"] = 1.0
        if semantic and filters["scene_query"]:
            for aid, score in _semantic_candidates(
                db, filters["scene_query"], scope, scope_args, on_model_error
            ):
                scores.setdefault(aid, {})["scene"] = score

    if not filter_only:
        object_scope, object_args = scope, scope_args
        if quoted and count is not None:
            # Intersect both hard constraints in SQLite before applying a candidate limit.
            object_scope += " AND a.id IN (SELECT asset_id FROM ocr WHERE ocr MATCH ?)"
            object_args = (*scope_args, _ocr_match(terms))
        for aid, _, hits, confidence in _object_candidates(db, objects, count, object_scope, object_args):
            if quoted and count is None and aid not in scores:
                continue
            comp = scores.setdefault(aid, {})
            if quoted:
                comp["text"] = 1.0
            if confidence > comp.get("object", -1):
                comp.update(object=confidence, count=hits)

    paths = _available_paths(db, scores)
    scores = {aid: comp for aid, comp in scores.items() if aid in paths}
    if verify and objects and count is None and not quoted:
        from photosq.indexer import detect

        candidates = sorted(
            (aid for aid, comp in scores.items() if "object" not in comp),
            key=lambda aid: (-scores[aid].get("scene", 0), -aid),
        )
        try:
            with _MODEL_LOCK:
                for aid in candidates[: CFG.thresholds.verify_top]:
                    if confidence := detect.verify_phrase(paths[aid], objects[0]):
                        scores[aid].update(object=confidence, verified=True)
        except (ImportError, OSError, RuntimeError) as exc:
            if on_model_error is None:
                raise
            on_model_error("verify", exc)
    return scores

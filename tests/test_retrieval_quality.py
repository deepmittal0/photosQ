from contextlib import closing
from pathlib import Path

from sqlite_vec import serialize_float32

from photosq.config import CFG
from photosq.db import connect, filename_key
from photosq.indexer import embed
from photosq.search import parser, ranker, retriever


def _photo(db, root, name, *, timestamp=None, text=None, tags=(), vector=None, raw=False):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    aid = db.execute(
        "INSERT INTO assets(path,sha256,taken_at,filename_key) VALUES(?,?,?,?)",
        (str(path), str(path), timestamp, None if raw else filename_key(str(path))),
    ).lastrowid
    if text:
        db.execute("INSERT INTO ocr(text,asset_id) VALUES(?,?)", (text, aid))
    db.executemany(
        "INSERT INTO detections(asset_id,label,conf) VALUES(?,?,?)",
        [(aid, label, conf) for label, conf in tags],
    )
    if vector is not None:
        db.execute("INSERT INTO vec_assets(asset_id,embedding) VALUES(?,?)", (aid, serialize_float32(vector)))
    return aid


def _vec(x, y):
    return [x, y, *([0.0] * (CFG.models.embed_dim - 2))]


def test_date_scope_is_applied_before_semantic_top_k(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG.thresholds, "topk_candidates", 1)
    phrases = []

    def fake_embed(phrase):
        phrases.append(phrase)
        return _vec(1, 0)

    monkeypatch.setattr(embed, "embed_text", fake_embed)
    with closing(connect(":memory:")) as db:
        _photo(db, tmp_path, "outside.jpg", timestamp="2025-09-01T13:00:00", vector=_vec(1, 0))
        inside = _photo(
            db, tmp_path, "inside.jpg", timestamp="2025-08-31T23:59:59.999", vector=_vec(0.9, 0.1)
        )
        hits = retriever.search(db, parser.parse("lake 2025-08"))
        assert list(hits) == [inside]
        assert hits[inside]["scene"] > 0.9
        assert phrases == ["lake"]


def test_quoted_ocr_and_exact_count_are_hard_requirements(tmp_path):
    with closing(connect(":memory:")) as db:
        _photo(db, tmp_path, "night-market-dog.jpg", tags=[("dog", 0.9), ("dog", 0.8)])
        _photo(db, tmp_path, "third.jpg", text="NIGHT MARKET", tags=[("dog", 0.8)] * 3)
        exact = _photo(db, tmp_path, "correct.jpg", text="NIGHT MARKET", tags=[("dog", 0.7)] * 2)
        fragmented = _photo(db, tmp_path, "terms.jpg", text="NIGHT FESTIVAL MARKET")
        quoted = retriever.search(db, parser.parse('two dogs "NIGHT MARKET"'))
        assert list(quoted) == [exact]
        assert quoted[exact]["count"] == 2
        assert quoted[exact]["text"] == 1.0
        assert fragmented not in retriever.search(db, parser.parse('"NIGHT MARKET"'))
        assert fragmented in retriever.search(db, parser.parse("night market"), semantic=False)


def test_filename_index_handles_substrings_and_only_checks_candidates(tmp_path, monkeypatch):
    with closing(connect(":memory:")) as db:
        for i in range(180):
            _photo(db, tmp_path, f"unrelated-{i}.jpg")
        _photo(db, tmp_path, "mountain-pass/unrelated-extra.jpg")
        matched = _photo(db, tmp_path, "alpine-Mountain-pass.jpg")
        legacy = _photo(db, tmp_path, "legacy_Mountain-pass.jpg", raw=True)
        actual = Path.is_file
        checks = []

        def tracked(path):
            checks.append(path)
            return actual(path)

        monkeypatch.setattr(Path, "is_file", tracked)
        hits = retriever.search(db, parser.parse("Mountain_pass"), semantic=False)
        assert set(hits) == {matched, legacy}
        assert all(row["filename"] == 1.0 for row in hits.values())
        assert len(checks) == 2


def test_time_filter_and_chronological_date_ties(tmp_path):
    with closing(connect(":memory:")) as db:
        newest = _photo(db, tmp_path, "newest.jpg", timestamp="2025-11-08T01:00:00")
        older = _photo(db, tmp_path, "older.jpg", timestamp="2025-11-07T21:00:00")
        _photo(db, tmp_path, "day.jpg", timestamp="2025-11-01T09:00:00")
        _photo(db, tmp_path, "missing.jpg")
        hits = retriever.search(db, parser.parse("night 2025-11"))
        assert [aid for aid, _, _ in ranker.rank(hits)] == [newest, older]


def test_model_failure_can_preserve_filename_search(tmp_path, monkeypatch):
    def fail(_):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(embed, "embed_text", fail)
    notices = []
    with closing(connect(":memory:")) as db:
        example = _photo(db, tmp_path, "red-tram.jpg", vector=_vec(1, 0))
        hits = retriever.search(
            db,
            parser.parse("tram"),
            on_model_error=lambda stage, exc: notices.append((stage, str(exc))),
        )
    assert hits == {example: {"filename": 1.0}}
    assert notices == [("scene", "model unavailable")]

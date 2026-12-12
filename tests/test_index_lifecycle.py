import sqlite3
from contextlib import closing
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from photosq.api.main import create_app
from photosq.db import SCHEMA, connect
from photosq.indexer import scanner
from photosq.indexer.pipeline import index_folder


def put(path, color):
    Image.new("RGB", (900, 675), color).save(path)


def test_unchanged_rescan_never_reopens_image_bytes(tmp_path, monkeypatch):
    root = tmp_path / "gallery"
    root.mkdir()
    path = root / "one.jpg"
    put(path, "red")
    db_file = str(tmp_path / "index.db")
    assert index_folder(str(root), db_file) == (1, 0, 0)

    def forbid_hash(_):
        raise AssertionError("An unchanged file should not be rehashed")

    monkeypatch.setattr(scanner, "sha256_of", forbid_hash)
    assert index_folder(str(root), db_file) == (0, 1, 0)


def test_stable_identity_and_fts_after_move_and_replacement(tmp_path):
    root = tmp_path / "gallery"
    root.mkdir()
    old = root / "sunset.jpg"
    new = root / "moonrise.jpg"
    put(old, "red")
    db_file = str(tmp_path / "index.db")
    index_folder(str(root), db_file)
    with closing(connect(db_file)) as db:
        aid = db.execute("SELECT id FROM assets").fetchone()[0]
    old.rename(new)
    assert index_folder(str(root), db_file) == (1, 0, 0)
    put(new, "blue")
    assert index_folder(str(root), db_file) == (1, 0, 0)
    with closing(connect(db_file)) as db:
        assert db.execute("SELECT id,path FROM assets").fetchall() == [(aid, str(new))]
        assert db.execute("SELECT rowid FROM filename_fts WHERE filename_fts MATCH 'sunset'").fetchall() == []
        assert db.execute(
            "SELECT rowid FROM filename_fts WHERE filename_fts MATCH 'moonrise'"
        ).fetchall() == [(aid,)]


def test_legacy_db_migration_preserves_assets(tmp_path):
    path = str(tmp_path / "legacy.db")
    with closing(sqlite3.connect(path)) as legacy, legacy:
        legacy.executescript(SCHEMA)
        legacy.execute("INSERT INTO assets(id,path,sha256) VALUES (98,'/x/Blue_Sky.jpg','old')")
        legacy.execute("INSERT INTO detections(asset_id,label,conf) VALUES (98,'sky',0.8)")
    with closing(connect(path)) as db:
        assert db.execute("SELECT id,filename_key FROM assets").fetchone() == (98, "blue sky")
        assert db.execute("SELECT asset_id FROM detections").fetchone() == (98,)
        assert db.execute("SELECT rowid FROM filename_fts WHERE filename_fts MATCH 'sky'").fetchall() == [
            (98,)
        ]


def test_thumbnail_transport_and_invalidation(tmp_path):
    root = tmp_path / "gallery"
    root.mkdir()
    path = root / "one.jpg"
    put(path, "red")
    db_file = str(tmp_path / "index.db")
    index_folder(str(root), db_file)
    with TestClient(create_app(db_file)) as client:
        gallery = client.get("/assets", params={"limit": 1}).json()
        assert gallery["next_offset"] is None
        img_url = f"/img/{gallery['results'][0]['id']}"
        thumb = client.get(img_url, params={"size": "thumb"})
        preview = client.get(img_url)
        assert Image.open(BytesIO(thumb.content)).size == (480, 360)
        assert Image.open(BytesIO(preview.content)).size == (900, 675)
        assert len(thumb.content) < len(preview.content)
        etag = thumb.headers["etag"]
        assert (
            client.get(img_url, params={"size": "thumb"}, headers={"If-None-Match": etag}).status_code == 304
        )
        put(path, "blue")
        changed = client.get(img_url, params={"size": "thumb"}, headers={"If-None-Match": etag})
        assert changed.status_code == 200 and changed.headers["etag"] != etag


def test_incompatible_embedding_space_is_detected(tmp_path, monkeypatch):
    from photosq.config import CFG
    from photosq.db import claim_embedding_space, embedding_compatible

    path = str(tmp_path / "index.db")
    with closing(connect(path)) as db, db:
        claim_embedding_space(db)
        assert embedding_compatible(db)
    monkeypatch.setattr(CFG.models, "clip_pretrained", "different-weights")
    with TestClient(create_app(path, ai=True)) as client:
        assert client.get("/stats").json()["ai"] is False
        assert (
            "different visual weights" in client.get("/search", params={"q": "sunset"}).json()["warnings"][0]
        )


def test_model_failure_does_not_hide_filename_matches(tmp_path, monkeypatch):
    from sqlite_vec import serialize_float32

    from photosq.config import CFG
    from photosq.indexer import embed

    root = tmp_path / "gallery"
    root.mkdir()
    put(root / "moonrise.jpg", "blue")
    db_file = str(tmp_path / "index.db")
    index_folder(str(root), db_file)
    with closing(connect(db_file)) as db, db:
        aid = db.execute("SELECT id FROM assets").fetchone()[0]
        embedding = serialize_float32([1.0] + [0.0] * (CFG.models.embed_dim - 1))
        db.execute("INSERT INTO vec_assets(asset_id,embedding) VALUES(?,?)", (aid, embedding))

    def fail(_):
        raise RuntimeError("internal engine error")

    monkeypatch.setattr(embed, "embed_text", fail)
    with TestClient(create_app(db_file, ai=True)) as client:
        response = client.get("/search", params={"q": "moonrise"})
        assert response.status_code == 200
        payload = response.json()
        assert payload["results"][0]["matched"] == {"filename": 1.0}
        assert payload["warnings"] == [
            "Visual similarity is unavailable. Results use the working search methods."
        ]

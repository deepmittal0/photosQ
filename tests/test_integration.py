from contextlib import closing

from fastapi.testclient import TestClient
from PIL import Image
from sqlite_vec import serialize_float32

from photosq.api.main import create_app
from photosq.config import CFG
from photosq.db import connect
from photosq.indexer import detect, embed, ocr
from photosq.indexer.pipeline import index_folder


def photo(path, timestamp="2025:07:12 15:30:00", color="blue"):
    img = Image.new("RGB", (60, 40), color)
    metadata = Image.Exif()
    metadata[36867] = timestamp
    img.save(path, exif=metadata)


def test_public_gallery_and_reindex(tmp_path):
    gallery = tmp_path / "photos"
    gallery.mkdir()
    file = gallery / "blue-tram.jpg"
    photo(file)
    (gallery / "broken.jpg").write_text("not a photo")
    db_path = str(tmp_path / "gallery.db")
    assert index_folder(str(gallery), db_path) == (1, 0, 1)
    assert index_folder(str(gallery), db_path) == (0, 1, 1)
    with TestClient(create_app(db_path)) as client:
        assert client.get("/").status_code == 200
        row = client.get("/assets").json()["results"][0]
        assert row["name"] == "blue-tram.jpg"
        assert client.get(f"/img/{row['id']}").headers["content-type"] == "image/jpeg"
        assert client.get("/img/99999").status_code == 404
        assert client.get("/search", params={"q": "tram"}).json()["count"] == 1
        assert client.get("/search", params={"q": "2025-07-12"}).json()["count"] == 1
        assert client.get("/search", params={"q": "2025-07-13"}).json()["count"] == 0
        assert client.get("/search", params={"q": '"unknown"'}).json()["count"] == 0
        assert client.get("/search", params={"q": "x", "limit": -1}).status_code == 422
        photo(file, "2025:08:01 00:00:00", color="red")
        assert index_folder(str(gallery), db_path) == (1, 0, 1)
        assert client.get("/stats").json()["assets"] == 1
        assert client.get("/search", params={"q": "2025-08"}).json()["count"] == 1
        file.unlink()
        assert client.get("/search", params={"q": "tram"}).json()["count"] == 0


def test_ai_integration_with_stubbed_inference(tmp_path, monkeypatch):
    gallery = tmp_path / "photos"
    gallery.mkdir()
    photo(gallery / "one.jpg")
    db_path = str(tmp_path / "ai.db")
    vector = [1.0] + [0.0] * (CFG.models.embed_dim - 1)
    monkeypatch.setattr(detect, "tag_image", lambda _: [("dog", 0.9, (0.1, 0.2, 0.5, 0.6))] * 2)
    monkeypatch.setattr(embed, "embed_image", lambda _: vector)
    monkeypatch.setattr(embed, "embed_text", lambda _: vector)
    monkeypatch.setattr(ocr, "read_text", lambda _: "NIGHT MARKET")
    assert index_folder(str(gallery), db_path, ai=True) == (1, 0, 0)
    with closing(connect(db_path)) as db:
        assert db.execute("SELECT embedding FROM vec_assets").fetchone()[0] == serialize_float32(vector)
    with TestClient(create_app(db_path, ai=True)) as client:
        hits = client.get("/search", params={"q": "two dogs"}).json()["results"]
        assert len(hits) == 1
        assert len(hits[0]["boxes"]) == 2
        assert hits[0]["boxes"][0]["x1"] == 0.1
        assert client.get("/search", params={"q": "three dogs"}).json()["count"] == 0
        assert client.get("/search", params={"q": '"NIGHT MARKET"'}).json()["count"] == 1
        assert client.get("/search", params={"q": "a nice afternoon landscape"}).status_code == 200

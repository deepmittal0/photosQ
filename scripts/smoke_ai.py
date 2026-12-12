"""Exercise actual AI weights against the bundled photos; requires photosq[ai,dev]."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from photosq.api.main import create_app
from photosq.indexer.detect import verify_phrase
from photosq.indexer.pipeline import index_folder

DEMO = Path(__file__).resolve().parents[1] / "demo"


def require_photo(results, name):
    for result in results:
        if result["name"] == name:
            return result
    raise AssertionError(f"Expected {name}; returned {[row['name'] for row in results]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-verify", action="store_true", help="also exercise the optional phrase verifier"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="photosq-smoke-") as scratch:
        db_path = str(Path(scratch) / "gallery.db")
        added, skipped, failed = index_folder(str(DEMO), db_path, ai=True)
        assert (added, skipped, failed) == (len(list(DEMO.glob("*.jpg"))), 0, 0)
        with TestClient(create_app(db_path, ai=True)) as client:

            def search(query, **params):
                response = client.get("/search", params={"q": query, **params})
                response.raise_for_status()
                return response.json()["results"]

            stats = client.get("/stats").json()
            assert stats["vec_assets"] == added and stats["detections"] > 0 and stats["ocr"] > 0, stats
            dog = require_photo(search("dog"), "dog-on-beach.jpg")
            assert any(box["label"] == "dog" and 0 <= box["x1"] < box["x2"] <= 1 for box in dog["boxes"])
            require_photo(search('"NIGHT MARKET"'), "night-market-sign.jpg")
            scene = require_photo(search("a mountain reflected in water"), "alpine-lake.jpg")
            assert scene["matched"].get("scene", 0) > 0, scene
            require_photo(search("2025-04-12"), "city-bicycle.jpg")
            if args.with_verify:
                search("golden retriever", verify=True)
                assert verify_phrase(str(DEMO / "city-bicycle.jpg"), "bicycle") > 0
        print(f"Verified live inference and indexed search on {added} demo photos.")


if __name__ == "__main__":
    main()

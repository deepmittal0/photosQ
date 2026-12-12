"""Exercise live AI indexing and search on a user-supplied photo folder."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from photosq.api.main import create_app
from photosq.indexer.pipeline import index_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="folder of local photos")
    parser.add_argument("--query", required=True, help="AI query expected to find a photo")
    parser.add_argument("--with-verify", action="store_true", help="enable phrase verification")
    args = parser.parse_args()
    if not args.photos.is_dir():
        parser.error("photos must be an existing directory")

    with TemporaryDirectory(prefix="photosq-smoke-") as scratch:
        db_path = str(Path(scratch) / "gallery.db")
        added, skipped, failed = index_folder(str(args.photos), db_path, ai=True)
        assert added > 0 and failed == 0, (added, skipped, failed)
        with TestClient(create_app(db_path, ai=True)) as client:
            stats = client.get("/stats").json()
            assert stats["vec_assets"] > 0, stats
            response = client.get("/search", params={"q": args.query, "verify": args.with_verify})
            response.raise_for_status()
            assert response.json()["results"], f"No results for {args.query!r}"
        print(f"Verified live indexing and search on {added} local photos.")


if __name__ == "__main__":
    main()

"""Reproducible, model-free scale check. Writes only to a temporary directory."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from photosq.db import connect
from photosq.indexer import scanner
from photosq.indexer.pipeline import index_folder
from photosq.search import parser, retriever


def timed(function, repeats=1):
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        durations.append((perf_counter() - start) * 1000)
    return round(median(durations), 2), result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=int, default=5000)
    args = cli.parse_args()
    if args.assets < 2:
        cli.error("--assets must be at least 2")
    with TemporaryDirectory(prefix="photosq-bench-") as work:
        directory = Path(work) / "photos"
        directory.mkdir()
        image = Image.new("RGB", (48, 48), (40, 53, 66))
        for index in range(args.assets):
            info = PngImagePlugin.PngInfo()
            info.add_text("fixture_number", str(index))
            name = "needle-sunrise.png" if index == 0 else f"bulk-{index:06d}.png"
            image.save(directory / name, pnginfo=info)
        db_path = str(Path(work) / "library.db")
        first_ms, first = timed(lambda: index_folder(str(directory), db_path))
        assert first == (args.assets, 0, 0), first
        with patch.object(scanner, "sha256_of", wraps=scanner.sha256_of) as hash_file:
            repeat_ms, second = timed(lambda: index_folder(str(directory), db_path))
            assert second == (0, args.assets, 0), second
            assert hash_file.call_count == 0
        with closing(connect(db_path)) as db:
            target = db.execute("SELECT id FROM assets WHERE filename_key='needle sunrise'").fetchone()[0]
            request = parser.parse("needle sunrise")
            with patch("pathlib.Path.is_file", autospec=True, side_effect=Path.is_file) as check_file:
                query_ms, hits = timed(lambda: retriever.search(db, request, semantic=False), 7)
                checks_per_query = check_file.call_count / 7
            assert list(hits) == [target], hits
        print(
            json.dumps(
                {
                    "assets": args.assets,
                    "initial_index_ms": first_ms,
                    "unchanged_rescan_ms": repeat_ms,
                    "rescan_hashes": hash_file.call_count,
                    "exact_query_median_ms": query_ms,
                    "file_checks_per_exact_query": checks_per_query,
                    "note": "Synthetic model-free workload; excludes network, rendering, and model inference.",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

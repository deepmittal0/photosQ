import argparse
from contextlib import closing
from pathlib import Path

from photosq.config import CFG


def main():
    cli = argparse.ArgumentParser(prog="photosq", description="Search your local photo library.")
    commands = cli.add_subparsers(dest="cmd", required=True)
    index = commands.add_parser("index", help="index a folder recursively")
    index.add_argument("folder")
    index.add_argument("--ai", action="store_true", help="run object detection, OCR, and embeddings")
    serve = commands.add_parser("serve", help="open the local gallery")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--ai", action="store_true", help="enable semantic search and phrase verification")
    commands.add_parser("stats", help="show index statistics")
    query = commands.add_parser("query", help="search the index")
    query.add_argument("text")
    query.add_argument("--ai", action="store_true", help="use semantic search")
    query.add_argument("--verify", action="store_true", help="confirm novel object labels with YOLOE")
    args = cli.parse_args()

    if args.cmd == "index":
        from photosq.indexer.pipeline import index_folder

        try:
            added, skipped, failed = index_folder(args.folder, ai=args.ai)
        except (ValueError, ModuleNotFoundError) as err:
            cli.error(f"{err}. For AI features install with: pip install -e '.[ai]'")
        print(f"Indexed {added} · unchanged/duplicate {skipped} · unreadable {failed} · {CFG.paths.db}")
    elif args.cmd == "serve":
        import uvicorn

        from photosq.api.main import create_app

        uvicorn.run(create_app(ai=args.ai), host=args.host, port=args.port)
    else:
        from photosq.db import connect, embedding_compatible
        from photosq.search import parser, ranker, retriever

        with closing(connect()) as db:
            if args.cmd == "stats":
                print(
                    " · ".join(
                        f"{t}: {db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:,}"
                        for t in ("assets", "detections", "ocr", "vec_assets")
                    )
                )
            else:
                if (args.ai or args.verify) and not embedding_compatible(db):
                    cli.error(
                        "This index uses a different embedding model; set PHOTOSQ_DB to a new database."
                    )
                results = ranker.rank(
                    retriever.search(
                        db, parser.parse(args.text), verify=args.verify, semantic=args.ai or args.verify
                    ),
                    10,
                )
                for i, (aid, score, match) in enumerate(results, 1):
                    (path,) = db.execute("SELECT path FROM assets WHERE id=?", (aid,)).fetchone()
                    print(f"{i:2}. {Path(path).name:<28} {score:.2f}  " + ", ".join(match))
                if not results:
                    print("No matching photos.")


if __name__ == "__main__":
    main()

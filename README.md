<p align="center"><img src="docs/banner.png" width="720" alt="photosQ banner"></p>

# photosQ

**Search your photos by typing anything: an object, a scene, text inside the image, or a date.**
A fully local, open-source gallery. Point it at a folder, index once, then find any photo from a single search box.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)
![YOLOE-26](https://img.shields.io/badge/model-YOLOE--26-orange)
![Offline](https://img.shields.io/badge/privacy-100%25%20offline-brightgreen)

<p align="center"><img src="docs/ui.png" width="720" alt="photosQ UI"></p>

## Overview

photosQ is a local photo gallery that combines object detections, image embeddings, EXIF dates, and OCR so you can search a personal collection with natural-language queries. Model downloads require network access initially; indexing and search can then run locally.

| Query type | Engine | How it works |
|---|---|---|
| `dog`, `forklift` | YOLOE (Ultralytics) | Object tags and bounding boxes |
| `birthday dinner`, `red car at night` | SigLIP2 | Similarity search over image embeddings with `sqlite-vec` |
| `last March`, `yesterday`, `2024-05` | EXIF + date parser | Date taken is parsed into a date range |
| `invoice`, `"SALE 50%"` | RapidOCR | Image text indexed with SQLite FTS5 |

## Features

- Bounding-box overlays for detected objects.
- Count-based queries such as `two dogs`.
- Semantic image search, OCR text search, and date/time filters.
- Local-first processing; photos and queries are not sent to a remote service by this application.

## Architecture

~~~mermaid
flowchart LR
  A[Photo folder] --> B[Scanner and hasher]
  B --> E[EXIF reader]
  B --> Y[YOLOE tagger]
  B --> S[SigLIP2 embedder]
  B --> O[RapidOCR]
  E --> DB[(SQLite + sqlite-vec + FTS5)]
  Y --> DB
  S --> DB
  O --> DB
  Q[Search box] --> P[Query parser]
  P --> R[Retriever]
  R --> DB
  DB --> X[Fusion and ranker]
  X --> API[FastAPI]
  API --> UI[Web grid]
~~~

## Quick start

~~~bash
git clone https://github.com/deepmittal0/photosQ.git
cd photosQ
python -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/download_models.py
photosq index ~/Pictures
photosq serve
~~~

Open <http://127.0.0.1:8000>.

## Docker

~~~bash
docker compose up --build
docker compose exec photosq photosq index /photos
~~~

## Tests

~~~bash
pip install pytest ruff
ruff check photosq
pytest -q
~~~

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE). Check the upstream model and dependency licenses before use.

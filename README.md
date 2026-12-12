<p align="center"><img src="docs/banner.png" width="960" alt="photosQ — Search your photos. Keep them yours."></p>

# photosQ

A local photo gallery that lets you search by filename and capture date out of the box. Add the optional AI engines to search by objects, scenes, and words visible in a photo.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-7464f0)
![Local-first](https://img.shields.io/badge/Privacy-Local--first-242234)
[![CI](https://github.com/deepmittal0/photosQ/actions/workflows/ci.yml/badge.svg)](https://github.com/deepmittal0/photosQ/actions/workflows/ci.yml)
![AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-242234)

<p align="center"><img src="docs/ui.png" width="960" alt="The running photosQ gallery showing four synthetic demo photos"></p>

[**Watch the live gallery walkthrough (MP4)**](docs/photosq-walkthrough.mp4) · [**Watch OCR and object detection (MP4)**](docs/photosq-ai-search.mp4) · [About the demo media](docs/demo-media.md)

<details>
<summary>Play the animated preview</summary>
<p align="center"><img src="docs/photosq-preview.webp" width="800" alt="Actual app recording: browse photos, search by filename, filter by capture month, and open a photo."></p>
</details>

## Run the demo

Requires Python 3.11 or newer. No model downloads are needed for the demo.

```bash
git clone https://github.com/deepmittal0/photosQ.git
cd photosQ
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
photosq index demo
photosq serve
```

Open **http://127.0.0.1:8000**. Try `tram`, `2025-07`, or `2024-08-22`. The six included demo photos are photorealistic, AI-generated examples with fixed EXIF capture dates. Replace `demo` with your own folder when you’re ready. Indexing never changes the originals. Repeat scans skip unchanged files without reopening their image data.

## What can I search?

| You type | Engine | Requirement |
|---|---|---|
| `tram`, `alpine lake` | Words in the filename | Base install |
| `2025-07`, `yesterday`, `last month` | EXIF capture date | Base install |
| `dog`, `two dogs` | YOLOE-26 labels and exact detection count | AI index |
| `red tram at night` | SigLIP2 scene embeddings; EXIF time filters where applicable | AI index and `serve --ai` |
| `"NIGHT MARKET"` | RapidOCR indexed with SQLite FTS5 | AI index |

The full-screen photo viewer can show boxes for matching stored detector labels. Capture-date filters do not guess from filesystem modification times when EXIF is missing. To enable the core AI engines:

```bash
python -m pip install -e '.[ai]'
python scripts/download_models.py
photosq index demo --ai
photosq serve --ai

# In a separate terminal:
photosq query "golden retriever" --ai
photosq query '"NIGHT MARKET"'
photosq stats
```

The first model setup downloads weights and tokenizers; allow roughly 2 GB for the model cache, plus space for Python dependencies. Keep those weights and model caches on the same machine. Keep the same working directory when using downloaded YOLOE checkpoints, or configure their paths explicitly. After setup the app can process photos locally without sending them to a hosted service. CPU indexing can be slow on large collections. HEIC is not supported by the standard install; convert it first.

~~~mermaid
flowchart LR
    A[Local folder] --> B[Scan and hash]
    B --> C[EXIF metadata]
    B -. optional .-> D[YOLOE + SigLIP2 + RapidOCR]
    C --> E[(SQLite)]
    D --> E
    F[Search or browse] --> G[FastAPI]
    G --> E
    G --> H[Local gallery]
~~~

## Optional phrase verification

The standard AI setup doesn't install the extra tokenizer used to check custom object phrases. To enable it, install the [Ultralytics CLIP fork](https://github.com/ultralytics/CLIP) and warm the extra text encoder while online:

```bash
python -m pip install "clip @ git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
python scripts/download_models.py --with-verify
photosq query "golden retriever" --verify
```

If your setup downloads through a SOCKS proxy, install `httpx[socks]` first. None of these extras is required for the model-free gallery.

## Configuration and Docker

The default database is `photosq.db` in the current directory. Set `PHOTOSQ_DB` to use a different database. To customize thresholds or model settings, copy [config/default.yaml](config/default.yaml), then point `PHOTOSQ_CONFIG` at the copy. If you change the embedding model or dimension, use a new database and reindex.

```bash
docker compose up --build -d
docker compose exec photosq photosq index /photos
```

Compose uses the model-free demo by default. To index your own folder, set `PHOTOSQ_PHOTOS` before running Compose; it mounts the folder read-only. The development server defaults to localhost, and the Docker port is likewise published only on localhost. Do not expose this server publicly: it has no sign-in and can serve images from its index. Keep your database private; it contains local paths and may include EXIF camera and GPS data.

## Under the hood

The gallery displays which signals matched each result and which search modes are available. Filename lookup uses SQLite full-text indexing, and capture dates constrain the candidate pool before visual ranking. Browse loads more results as requested and uses smaller thumbnails until you open a photo.

See the [engineering review](docs/engineering-review.md) for tradeoffs, regression checks, the repeat-index benchmark, and what is still missing for very large photo libraries.

## Development

```bash
python -m pip install -e '.[dev]'
ruff check photosq tests scripts
python -m pytest -q
python -m build
```

To run the optional live-model smoke test (requires the AI extras and warmed weights), install the development extras as above and run `python scripts/smoke_ai.py`. Add `--with-verify` after setting up the optional text encoder.

The suite covers dates, parsing, ranking, duplicate/replacement handling, and the gallery and search endpoints. It exercises OCR, detection and vectors with stubbed inference, so normal CI does not download model weights. See [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [RapidOCR](https://rapidai.github.io/RapidOCRDocs/main/en/) for model details.

## License

[AGPL-3.0-or-later](LICENSE). Model weights and dependencies have their own terms; check their respective documentation before redistributing or deploying them.

# photosQ engineering review

## Decision

Keep this a local, evidence-first retrieval system. A conversational agent or an LLM would add installation cost, latency and another source of wrong guesses without fixing the main failures. Exact filters belong in deterministic code; learned models should contribute ranked candidates with identifiable evidence. There is no cloud request in the normal search path after model preparation.

## What changed and why

| Area | Failure found | Change |
| --- | --- | --- |
| Re-indexing | Every repeat scan opened and rehashed every file, even with no edits. | Compare size and timestamps first. Use SHA-256 for new/changed files and content deduplication. Preserve asset IDs on normal moves and replacements so existing gallery references keep working. Recheck source metadata before writing inference. |
| Index compatibility | A vector row was treated as proof all AI outputs were current. Same-size vectors from different models can silently make similarity meaningless. | Track per-photo inference provenance so changed settings refresh artifacts. Record the configured embedding model and dimensions on first tracked AI write, and refuse to mix incompatible configured vector spaces. Old untagged indexes are supported; create a fresh index if you changed their original model. |
| Retrieval | Scene top-k ran across the entire library and the date filter threw away candidates afterward. A correct in-window photo might never be considered. | Push date/time constraints into the SQLite candidate query before selecting semantic top-k. Filter lexical, OCR and object candidates against the same scope. |
| Search cost | The query path loaded all asset rows in Python and checked every file. | Narrow filename candidates through an SQLite trigram index, then verify substring semantics. Keep a bounded candidate pool by channel and check only shortlisted files. Two-character terms cannot use trigrams and fall back to SQLite. |
| Search meaning | Loose OCR and rank blending made it hard to tell why a photo matched. | Treat quoted text as OCR-only and explicit object counts as hard filters. Return per-result evidence; scores order results and are not probabilities. A missing model does not discard available exact matches. |
| Gallery | A fixed first page hid later photos; every card requested a large image. | Paginate gallery browsing, serve cached 480 px thumbnails, and fetch larger images when opening the viewer. Revalidate images with ETags. Show current search capabilities, evidence, and warnings; support keyboard navigation. |

SQLite's [FTS5 trigram tokenizer](https://sqlite.org/fts5.html#the_trigram_tokenizer) powers filename substring candidate selection. The application upgrades older database files in place when first opened. Stop the app and keep a database backup before rolling back across a schema change.

## How to reproduce the checks

```bash
python -m pip install -e '.[dev]'
ruff check photosq tests scripts
python -m pytest -q
python scripts/benchmark_local.py --assets 5000
# Optional, with AI dependencies and cached models:
python scripts/smoke_ai.py "/path/to/your/photos" --query "dog" --with-verify
```

On one Linux run with 5,000 synthetic files, the unchanged rescan took 37 ms and hashed zero files. One selective filename query took 1.42 ms median over seven warm runs and checked one source file. These are model-free microbenchmarks, not claims about end-to-end latency on a real library. The six-photo live-model test measures behavior, not general accuracy. Browser verification covers search evidence, navigation and loading another page; a larger synthetic fixture tests recoverable pagination failures.

## What I'd build next

1. **A larger relevance dataset before model churn.** Label a diverse private evaluation set; measure Recall@K and relevance by intent (scene, OCR, exact count, date). Calibrate semantic cutoffs there, not on the six promo photos.
2. **A durable queue for very large imports.** This version commits per photo, and restart skips completed work. It does not yet have queued GPU batches, cancellation, an indexed-library inventory, or a snapshot-consistent browsing cursor.
3. **Scale the vector backend only after measurement.** Filtering now precedes top-k, but sqlite-vec does not magically eliminate exact vector comparisons. Benchmark realistic on-device indexes and choose an approximate index only if measured latency and memory justify it.
4. **Tighter offline model provenance.** Record hashes for actual weight files, ship an explicit local model manifest and add an offline startup check. Current compatibility metadata checks configured model identity, not arbitrary manual weight replacements.

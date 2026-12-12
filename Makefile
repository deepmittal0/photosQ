.PHONY: install models index serve test lint
PHOTOS ?= demo
install:
	python -m pip install -e '.[dev]'
models:
	python -m pip install -e '.[ai]'
	python scripts/download_models.py
index:
	photosq index "$(PHOTOS)"
serve:
	photosq serve
test:
	python -m pytest -q
lint:
	ruff check photosq tests scripts

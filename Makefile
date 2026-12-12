.PHONY: install models index serve test lint
PHOTOS ?=
install:
	python -m pip install -e '.[dev]'
models:
	python -m pip install -e '.[ai]'
	python scripts/download_models.py
index:
	@test -n "$(PHOTOS)" || { echo "Usage: make index PHOTOS=/path/to/your/photos"; exit 1; }
	photosq index "$(PHOTOS)"
serve:
	photosq serve
test:
	python -m pytest -q
lint:
	ruff check photosq tests scripts

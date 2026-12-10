.PHONY: install models index serve test lint
install:
	pip install -e .
models:
	python scripts/download_models.py
index:
	photosq index $(DIR)
serve:
	photosq serve
test:
	pytest -q
lint:
	ruff check photosq

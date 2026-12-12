import hashlib
import logging
import os

LOG = logging.getLogger(__name__)

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def walk(root: str):
    """Yield (path, SHA-256) for supported images beneath root."""
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() in EXTS:
                path = os.path.join(directory, filename)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                try:
                    digest = sha256_of(path)
                except OSError as exc:
                    LOG.warning("Cannot read %s: %s", path, exc)
                    continue
                yield path, digest

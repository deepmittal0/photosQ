import hashlib
import os

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp", ".tif", ".tiff"}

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
                yield path, sha256_of(path)

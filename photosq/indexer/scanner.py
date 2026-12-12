import hashlib
import logging
import os
import stat

LOG = logging.getLogger(__name__)
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


def walk(root: str):
    """Yield path and cheap identity stamp; hash only files that need inspection."""
    for directory, subdirs, filenames in os.walk(root):
        subdirs.sort()
        for filename in sorted(filenames):
            if os.path.splitext(filename)[1].lower() not in EXTS:
                continue
            path = os.path.join(directory, filename)
            try:
                info = os.stat(path, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    yield path, signature(info)
            except OSError as exc:
                LOG.warning("Cannot stat %s: %s", path, exc)

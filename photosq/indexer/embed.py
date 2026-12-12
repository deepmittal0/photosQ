"""SigLIP2 image/text embeddings via open_clip (loaded on demand)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from photosq.config import CFG

_model = _preprocess = _tokenizer = None


def _load():
    global _model, _preprocess, _tokenizer
    if _model is None:
        import open_clip

        tokenizer = open_clip.get_tokenizer(CFG.models.clip_model)
        model, _, preprocess = open_clip.create_model_and_transforms(
            CFG.models.clip_model, pretrained=CFG.models.clip_pretrained
        )
        model.eval()
        _model, _preprocess, _tokenizer = model, preprocess, tokenizer
    return _model, _preprocess, _tokenizer


def embed_image(path: str) -> np.ndarray:
    import torch
    from PIL import Image, ImageOps

    model, preprocess, _ = _load()
    with Image.open(path) as image, torch.no_grad():
        vector = model.encode_image(preprocess(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0))
        vector = vector / vector.norm(dim=-1, keepdim=True)
    return vector[0].cpu().numpy().astype("float32")


def embed_text(query: str) -> np.ndarray:
    import torch

    model, _, tokenizer = _load()
    with torch.no_grad():
        vector = model.encode_text(tokenizer([query]))
        vector = vector / vector.norm(dim=-1, keepdim=True)
    return vector[0].cpu().numpy().astype("float32")

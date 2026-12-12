"""Download and warm AI models before using photosQ offline."""

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from photosq.indexer import detect, embed, ocr


def main():
    with tempfile.TemporaryDirectory(prefix="photosq-models-") as work:
        sample = Path(work) / "sample.png"
        image = Image.new("RGB", (320, 160), "white")
        ImageDraw.Draw(image).text((32, 64), "photosQ OCR sample", fill="black")
        image.save(sample)
        print("Preparing YOLOE prompt-free and text-prompt checkpoints…")
        detect.tag_image(str(sample))
        detect.verify_phrase(str(sample), "person")
        print("Preparing SigLIP2 and its tokenizer…")
        embed.embed_image(str(sample))
        embed.embed_text("sample image")
        print("Preparing RapidOCR…")
        ocr.read_text(str(sample))
    print("Models warmed successfully. Keep the checkpoints and cache in place.")


if __name__ == "__main__":
    main()

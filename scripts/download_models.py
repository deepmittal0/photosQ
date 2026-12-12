"""Download and warm AI models before using photosQ offline."""

import argparse
import tempfile
from importlib.util import find_spec
from pathlib import Path

from PIL import Image, ImageDraw

from photosq.indexer import detect, embed, ocr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-verify", action="store_true", help="also warm the optional YOLOE text encoder")
    args = parser.parse_args()
    if args.with_verify and find_spec("clip") is None:
        parser.error("Install the Ultralytics CLIP tokenizer first (see README, Optional phrase verification).")

    with tempfile.TemporaryDirectory(prefix="photosq-models-") as work:
        sample = Path(work) / "sample.png"
        image = Image.new("RGB", (320, 160), "white")
        ImageDraw.Draw(image).text((32, 64), "photosQ OCR sample", fill="black")
        image.save(sample)
        print("Preparing YOLOE prompt-free detector…", flush=True)
        detect.tag_image(str(sample))
        print("Preparing SigLIP2 and its tokenizer…", flush=True)
        embed.embed_image(str(sample))
        embed.embed_text("sample image")
        print("Preparing RapidOCR…", flush=True)
        ocr.read_text(str(sample))
        if args.with_verify:
            print("Preparing optional YOLOE text-prompt checkpoint and encoder…", flush=True)
            detect.verify_phrase(str(sample), "person")
    print("Models warmed successfully. Keep the checkpoints and cache in place.")


if __name__ == "__main__":
    main()

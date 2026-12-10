from photosq.config import CFG

_engine = None

def read_text(path: str) -> str:
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
    result = _engine(path)
    if result is None or not getattr(result, "txts", None):
        return ""
    lines = [text for text, score in zip(result.txts, result.scores)
             if score >= CFG.thresholds.ocr_min_score]
    return "\n".join(lines)

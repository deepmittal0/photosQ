"""YOLOE tagging (prompt-free) and phrase verification (text prompt)."""

from photosq.config import CFG

_tagger = None
_verifier = None


def _load_tagger():
    global _tagger
    if _tagger is None:
        from ultralytics import YOLOE

        _tagger = YOLOE(CFG.models.detector)
    return _tagger


def tag_image(path: str):
    """Return (label, confidence, [x1, y1, x2, y2]) detections."""
    result = _load_tagger().predict(path, conf=CFG.thresholds.det_conf, verbose=False)[0]
    detections = []
    for box in result.boxes:
        coordinates = [float(value) for value in box.xyxyn[0]]
        detections.append((result.names[int(box.cls)], float(box.conf), coordinates))
    return detections


def verify_phrase(path: str, phrase: str) -> float:
    """Return the highest model confidence for phrase in the image."""
    global _verifier
    if _verifier is None:
        from ultralytics import YOLOE

        _verifier = YOLOE(CFG.models.detector_prompted)
    _verifier.set_classes([phrase])
    result = _verifier.predict(path, conf=CFG.thresholds.verify_conf, verbose=False)[0]
    return max((float(box.conf) for box in result.boxes), default=0.0)

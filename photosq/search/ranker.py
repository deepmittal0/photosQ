"""Weighted ranking scores are relevance signals, never confidence percentages."""

from photosq.config import CFG

_FILENAME_WEIGHT = 0.35


def rank(scores: dict, limit: int = 60):
    w = CFG.weights
    total = w.w_object + w.w_scene + w.w_text + _FILENAME_WEIGHT

    def score(comp):
        if comp.get("date") or comp.get("time"):
            return 1.0
        relevance = (
            w.w_object * comp.get("object", 0)
            + w.w_scene * comp.get("scene", 0)
            + w.w_text * comp.get("text", 0)
            + _FILENAME_WEIGHT * comp.get("filename", 0)
        )
        return min(1.0, max(0.0, relevance / total)) if total > 0 else 0.0

    ranked = [(aid, score(comp), comp) for aid, comp in scores.items()]
    # Input streams use deterministic ordering; date-only ties retain newest capture time first.
    ranked.sort(key=lambda result: result[1], reverse=True)
    return ranked[:limit]

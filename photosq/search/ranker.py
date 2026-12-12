from photosq.config import CFG


def rank(scores: dict, limit: int = 60):
    w = CFG.weights
    ranked = [
        (
            aid,
            w.w_object * c.get("object", 0)
            + w.w_scene * c.get("scene", 0)
            + w.w_text * c.get("text", 0)
            + 0.15 * c.get("filename", 0)
            + c.get("date", 0),
            c,
        )
        for aid, c in scores.items()
    ]
    ranked.sort(key=lambda r: r[1], reverse=True)
    return ranked[:limit]

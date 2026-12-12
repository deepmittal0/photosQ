import re

from photosq.search import dates

_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_STOP = {
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "at",
    "from",
    "last",
    "this",
    "with",
    "and",
    "photo",
    "photos",
    "picture",
    "pictures",
    "image",
    "images",
    "me",
    "my",
    "show",
}
_TIME_WORDS = {"morning": (5, 11), "afternoon": (12, 17), "evening": (17, 21), "night": (21, 5)}


def singular(w: str) -> str:
    if w == "people":
        return "person"
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ses", "xes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def parse(q: str) -> dict:
    raw = q.strip()
    low = raw.casefold()
    quoted = [part.strip() for part in re.findall(r'"([^"]+)"', raw) if part.strip()]
    unquoted = re.sub(r'"[^"]+"', " ", low)
    date_range = dates.extract(unquoted)
    subject = dates.without_dates(unquoted) if date_range else unquoted
    # "night market" is a subject; "at night" and a standalone "night" are time filters.
    hour_range = next(
        (
            rng
            for word, rng in _TIME_WORDS.items()
            if subject.strip() == word
            or re.search(rf"\b(?:at|in|during|this)\s+(?:the\s+)?{word}\b", subject)
        ),
        None,
    )
    filter_tokens = _TIME_WORDS if hour_range else ()

    count, objects = None, []
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+([a-z]+)\b", subject)
    if m and m.group(2) not in _STOP and m.group(2) not in dates.MONTHS and m.group(2) not in filter_tokens:
        tok = m.group(1)
        count = _NUM.get(tok) or (int(tok) if tok.isdigit() else None)
        objects.append(singular(m.group(2)))
    if not objects:
        # first non-stopword noun-ish token becomes the object candidate
        for w in re.findall(r"[a-z]+", subject):
            if w not in _STOP and w not in dates.MONTHS and w not in filter_tokens and len(w) > 2:
                objects.append(singular(w))
                break

    if not count and subject.strip() and len(subject.split()) <= 3:
        phrase = " ".join(singular(w) for w in subject.split())
        if phrase not in objects and not any(w in _STOP or w in filter_tokens for w in subject.split()):
            objects.insert(0, phrase)
    keywords = [
        w for w in re.findall(r"[^\W_]+", subject) if w not in _STOP and w not in filter_tokens and len(w) > 1
    ]

    return {
        "raw": raw,
        "scene_query": " ".join(subject.split()),
        "objects": objects,
        "count": count,
        "ocr_terms": quoted or keywords,
        "quoted": bool(quoted),
        "date_range": date_range,
        "hour_range": hour_range,
    }

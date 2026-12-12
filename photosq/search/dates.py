import calendar
import re
from datetime import date

from dateutil.relativedelta import relativedelta

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}


def _month_range(y, m):
    return f"{y}-{m:02d}-01", f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


def extract(q: str, today: date | None = None):
    """Return (start_iso, end_iso) or None. Handles month names, years, relative phrases."""
    q = q.lower()
    today = today or date.today()
    exact = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", q)
    if exact:
        try:
            day = date.fromisoformat(exact.group()).isoformat()
        except ValueError:
            return None
        return day, day
    m = re.search(r"\b(20\d\d)-(\d\d)\b", q)  # 2024-05
    if m:
        if not 1 <= int(m.group(2)) <= 12:
            return None
        return _month_range(int(m.group(1)), int(m.group(2)))
    for name, idx in MONTHS.items():
        if re.search(rf"\b{name}\b", q):
            ym = re.search(rf"{name}\s+(20\d\d)", q)
            if ym:
                return _month_range(int(ym.group(1)), idx)
            year = today.year if idx <= today.month else today.year - 1
            if "last" in q and idx >= today.month:
                year = today.year - 1
            return _month_range(year, idx)
    if "yesterday" in q:
        d = today - relativedelta(days=1)
        return d.isoformat(), d.isoformat()
    if "today" in q:
        return today.isoformat(), today.isoformat()
    if "last week" in q:
        return (today - relativedelta(days=7)).isoformat(), today.isoformat()
    if "last month" in q:
        d = today - relativedelta(months=1)
        return _month_range(d.year, d.month)
    if "last year" in q:
        return f"{today.year - 1}-01-01", f"{today.year - 1}-12-31"
    if "last summer" in q:
        y = today.year if today.month >= 9 else today.year - 1
        return f"{y}-06-01", f"{y}-08-31"
    if "last winter" in q:
        y = today.year - 1
        return f"{y}-12-01", f"{y + 1}-02-{calendar.monthrange(y + 1, 2)[1]}"
    y = re.search(r"\b(20\d\d)\b", q)
    if y:
        return f"{y.group(1)}-01-01", f"{y.group(1)}-12-31"
    return None


def without_dates(query: str) -> str:
    names = "|".join(MONTHS)
    return re.sub(
        rf"\b(?:20\d{{2}}(?:-\d{{2}}(?:-\d{{2}})?)?|today|yesterday|"
        rf"(?:last|this) (?:week|month|year|summer|winter|{names})|{names})\b",
        " ",
        query,
    )

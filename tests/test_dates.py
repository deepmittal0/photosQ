from datetime import date

from photosq.search import dates

T = date(2026, 12, 10)


def test_last_march():
    assert dates.extract("invoice from last march", T) == ("2026-03-01", "2026-03-31")


def test_month_year():
    assert dates.extract("beach may 2024", T) == ("2024-05-01", "2024-05-31")


def test_iso_month():
    assert dates.extract("2024-05 trip", T) == ("2024-05-01", "2024-05-31")


def test_last_summer():
    assert dates.extract("dogs last summer", T) == ("2026-06-01", "2026-08-31")


def test_none():
    assert dates.extract("red car", T) is None

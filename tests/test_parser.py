from photosq.search import parser


def test_count_and_object():
    f = parser.parse("two dogs on a beach")
    assert f["objects"] == ["dog"] and f["count"] == 2


def test_quoted_text():
    f = parser.parse('receipt "TOTAL 42.00"')
    assert f["ocr_terms"] == ["TOTAL 42.00"]


def test_time_of_day():
    assert parser.parse("car at night")["hour_range"] == (21, 5)


def test_plain_object():
    assert parser.parse("forklifts")["objects"] == ["forklift"]


def test_indefinite_article_does_not_disable_scene_search():
    parsed = parser.parse("a mountain reflected in water")
    assert parsed["count"] is None
    assert parsed["objects"] == ["mountain"]

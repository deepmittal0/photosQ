from photosq.search import ranker


def test_rank_order():
    s = {1: {"scene": 0.5}, 2: {"object": 0.9, "scene": 0.6}, 3: {"text": 1.0}}
    out = [a for a, _, _ in ranker.rank(s)]
    assert out[0] == 2

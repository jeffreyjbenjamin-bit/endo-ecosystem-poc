"""Home page topic photos: keyword matching and no repeats."""

from src.ui.stock_images import IMAGES, pick_images


def _keys(items):
    return [i["key"] for i in pick_images(items)]


def test_matches_topics():
    keys = _keys(
        [
            {
                "headline": "Phase II DETECT study advances molecular imaging",
                "body": "",
            },
            {"headline": "Polygenic risk analyses connect susceptibility", "body": ""},
            {
                "headline": "GnRH antagonists versus dienogest",
                "body": "hormonal therapy",
            },
            {"headline": "Surgery-first approaches for infertility", "body": ""},
        ]
    )
    assert keys == ["imaging", "genetics", "medication", "surgery"]


def test_no_repeats_and_fallback():
    items = [{"headline": "Genetic study", "body": ""}] * 3 + [
        {"headline": "Untitled", "body": ""}
    ]
    keys = _keys(items)
    assert keys[0] == "genetics"
    assert len(set(keys)) == len(keys)


def test_every_photo_is_free_licence_with_credit():
    for img in IMAGES:
        assert img["url"].startswith("https://upload.wikimedia.org/")
        assert "/500px-" in img["url"]
        assert "Public domain" in img["credit"] or "CC0" in img["credit"]
    assert len({i["key"] for i in IMAGES}) == len(IMAGES)
    assert len(_keys([{"headline": "", "body": ""}] * len(IMAGES))) == len(IMAGES)

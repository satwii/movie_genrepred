import pandas as pd

from cinesense.data.clean import duplicate_group_ids, normalize_text, parse_genres, structured_text


def test_normalize_text_removes_case_punctuation_and_year():
    assert normalize_text("  The MOVIE! (1999) ", remove_year=True) == "the movie"


def test_parse_genres():
    assert parse_genres("['Drama', 'Comedy']") == ["Drama", "Comedy"]


def test_duplicate_groups_are_transitive():
    df = pd.DataFrame([
        {"id": 1, "title": "Same", "overview": "A"},
        {"id": 2, "title": "same!", "overview": "B"},
        {"id": 3, "title": "Other", "overview": "B"},
    ])
    groups = duplicate_group_ids(df)
    assert groups.nunique() == 1


def test_structured_text_missing_markers():
    row = pd.Series({"title": "X", "overview": None, "tagline": ""})
    assert structured_text(row) == "Title: X. Overview: [NO_OVERVIEW]. Tagline: [NO_TAGLINE]."


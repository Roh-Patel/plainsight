"""T25 review flag (D071): rules and the build from labels, on toy metadata."""
import pytest

from ingest.build_papers import build, review_basis


@pytest.mark.parametrize("comments, abstract, want", [
    ("Invited review accepted in Symmetry", "", "comments"),
    ("To be published in: Handbook of Exoplanets, 2nd Edition", "", "comments"),
    ("To appear in Annual Reviews of Astronomy & Astrophysics", "", "comments"),
    ("Appearing as Chapter 4 of the book Centaurs", "", "comments"),
    ("Under review at MNRAS", "", None),
    ("Accepted for publication in Physical Review D", "We review nothing here.", "abstract"),
    ("12 pages", "In this review we summarise", "abstract"),
    ("12 pages", "We present an overview of the survey and first results.", None),
    ("", "", None),
])
def test_review_basis(comments, abstract, want):
    assert review_basis(comments, abstract) == want


def toy():
    n_pass = {"2401.00001": 3, "2401.00002": 1, "2401.00010": 2}
    cands = {p: {"title": f" Title  {p} ", "authors": ["A"], "published": "2024-01-01",
                 "arxiv_categories": ["astro-ph.EP"], "abstract": "A study."} for p in n_pass}
    cands["2401.00002"]["abstract"] = "In this review we cover disks."
    cands["2401.00010"]["abstract"] = "This chapter covers moons."
    comments = {"2401.00001": "Invited review", "2401.00002": "", "2401.00010": ""}
    return n_pass, cands, comments


def test_build_uses_labels():
    rows = build(*toy(), {"2401.00002": True, "2401.00010": False})
    got = {r["paper_id"]: (r["is_review"], r["review_basis"], r["n_passages"]) for r in rows}
    assert got == {"2401.00001": (True, "comments", 3), "2401.00002": (True, "hand_label", 1),
                   "2401.00010": (False, None, 2)}
    assert rows[0]["title"] == "Title 2401.00001"
    assert rows[0]["html_path"] == "data/raw/html/2401.00001.html"


def test_build_refuses_missing_or_extra_labels():
    with pytest.raises(SystemExit):
        build(*toy(), {"2401.00002": True})
    with pytest.raises(SystemExit):
        build(*toy(), {"2401.00002": True, "2401.00010": False, "2401.00001": True})

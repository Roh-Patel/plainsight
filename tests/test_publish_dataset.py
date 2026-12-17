from release.publish_dataset import benchmark, quotes, release_queries, words

PASSAGE = ("The radius valley separates super-Earths from sub-Neptunes near one point eight "
           "Earth radii, and photoevaporation is one proposed cause of the gap.")


def test_quotes_needs_ten_consecutive_words():
    # \w+ splits hyphens, so "super-Earths" is two words
    ten = "near one point eight Earth radii and photoevaporation is one"
    nine = "near one point eight Earth radii and photoevaporation is"
    assert len(words(ten)) == 10 and len(words(nine)) == 9
    assert quotes(f"Why does {ten}?", PASSAGE)
    assert not quotes(f"Why does {nine} matter?", PASSAGE)
    # the same words out of order are not a quote
    assert not quotes("point one near sub-Neptunes from super-Earths separates valley radius the?", PASSAGE)


def test_quotes_ignores_case_and_punctuation():
    assert quotes("SUPER-EARTHS FROM SUB-NEPTUNES, NEAR ONE POINT EIGHT EARTH RADII; AND WHY?", PASSAGE)


def test_release_queries_withholds_text_only():
    rows = [{"qid": "syn-1", "source_passage_id": "p1", "voice": "layperson", "query": "What is the radius valley?",
             "generator": "g", "kept": True, "drop_reason": None},
            {"qid": "syn-2", "source_passage_id": "p1", "voice": "layperson",
             "query": "Why do the radius valley separates super-Earths from sub-Neptunes near one point eight?",
             "generator": "g", "kept": False, "drop_reason": "length"}]
    out, n = release_queries(rows, {"p1": PASSAGE})
    assert n == 1
    assert out[0]["query"] == "What is the radius valley?" and out[0]["withheld"] is False
    assert out[1]["query"] is None and out[1]["withheld"] is True and out[1]["drop_reason"] == "length"
    assert all("generator" not in r and "text" not in r for r in out)


def test_benchmark_kept_means_a_grade_two_passage():
    qs = [{"qid": "eval-0001", "question": "q1", "topic": "t", "style": "layperson", "tags": []},
          {"qid": "eval-0002", "question": "q2", "topic": "t", "style": "layperson", "tags": ["numeric"]}]
    lines = ["eval-0001\t0\tp1\t2", "eval-0001\t0\tp2\t0", "eval-0002\t0\tp3\t1", ""]
    out, qrels = benchmark(qs, lines)
    assert [q["kept"] for q in out] == [True, False]
    assert qrels[0] == {"qid": "eval-0001", "passage_id": "p1", "grade": 2} and len(qrels) == 3

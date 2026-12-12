"""parse_html on a hand-written LaTeXML-style page (D076). Made-up text only, no arXiv HTML."""
import pytest

from ingest import html_text, parse_html

MATH = ('<math alttext="M_{p}"><semantics><msub><mi>M</mi><mi>p</mi></msub>'
        '<annotation>M_{p}</annotation></semantics></math>')

PAGE = f"""<html><head><script>var x = 1;</script></head><body>
<article class="ltx_document">
  <h1 class="ltx_title ltx_title_document">A Made-Up Paper</h1>
  <div class="ltx_authors">Jane Example</div>
  <div class="ltx_abstract"><p>Abstract text that must be dropped.</p></div>
  <section class="ltx_section" id="S1">
    <h2 class="ltx_title ltx_title_section"><span class="ltx_tag">1</span>Introduction</h2>
    <div class="ltx_para"><p class="ltx_p">Small worlds orbit dim stars
      <cite class="ltx_cite ltx_citemacro_citep">(Doe 2020)</cite>.</p></div>
    <div class="ltx_para"><p class="ltx_p">The mass is {MATH} in our toy model.</p></div>
    <section class="ltx_subsection" id="S1.SS1">
      <h3 class="ltx_title ltx_title_subsection"><span class="ltx_tag">1.1</span>Toy subsection</h3>
      <div class="ltx_para"><p class="ltx_p">Nested text stays under its parent.</p></div>
    </section>
  </section>
  <section class="ltx_section" id="S2">
    <h2 class="ltx_title ltx_title_section"><span class="ltx_tag">2</span>Data availability</h2>
    <div class="ltx_para"><p class="ltx_p">Data are on request.</p></div>
    <section class="ltx_subsection" id="S2.SS1">
      <h3 class="ltx_title ltx_title_subsection">Rescued part</h3>
      <div class="ltx_para"><p class="ltx_p">This nested section is real content.</p></div>
    </section>
  </section>
  <section class="ltx_appendix" id="A1">
    <h2 class="ltx_title ltx_title_appendix">Extra derivation</h2>
    <div class="ltx_para"><p class="ltx_p">Appendix words.</p></div>
  </section>
  <section class="ltx_bibliography" id="bib">
    <h2 class="ltx_title ltx_title_bibliography">References</h2>
    <ul><li>Doe, J. 2020, Made-Up Journal</li></ul>
  </section>
</article></body></html>"""


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    monkeypatch.setattr(parse_html, "HTML", tmp_path)
    (tmp_path / "9999.00001.html").write_text(PAGE, encoding="utf-8")
    row, log = parse_html.parse("9999.00001")
    return row, log


def test_units_titles_and_order(parsed):
    row, _ = parsed
    assert row["paper_id"] == "9999.00001"
    assert [u["title"] for u in row["units"]] == [
        "Introduction", "Introduction > Toy subsection", "Rescued part",
        "Appendix: Extra derivation"]
    assert [u["idx"] for u in row["units"]] == [0, 1, 2, 3]
    assert row["n_chars"] == sum(len(u["text"]) for u in row["units"])


def test_citations_math_and_boilerplate(parsed):
    row, log = parsed
    intro = row["units"][0]["text"]
    assert intro == "Small worlds orbit dim stars.\n\nThe mass is M_p in our toy model."
    everything = " ".join(u["text"] for u in row["units"])
    for gone in ("Abstract text", "Jane Example", "Doe", "on request", "var x", "A Made-Up Paper"):
        assert gone not in everything
    assert "Data availability" in log["dropped_titles"]
    assert log["rescued"] == len("This nested section is real content.")


def test_no_article_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(parse_html, "HTML", tmp_path)
    (tmp_path / "9999.00002.html").write_text("<html><body><p>x</p></body></html>",
                                              encoding="utf-8")
    row, log = parse_html.parse("9999.00002")
    assert row is None and log["reason"] == "no_article"


def test_html_text_selftest(capsys):
    html_text.selftest()
    assert "selftest ok" in capsys.readouterr().out

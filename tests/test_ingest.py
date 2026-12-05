import shutil

import pytest

from rag import ingest
from rag.config import Config

HTML = """<html><head><title>Press Release Page</title>
<meta property="og:title" content="India’s Health Transformation"></head><body>
<nav><p>Home</p><p>About PIB</p></nav>
<div class="innner-page-main-about-us-content-right-part">
<h1>India’s Health Transformation</h1>
<div>Posted On:<br>06 JUN 2026 12:29PM by PIB Delhi</div>
<table><tr><td><p><em>In past 12 years, the Government has strengthened the system. Rs. 5 lakh cover is provided.</em></p></td></tr></table>
<p><strong>Towards Universal Health Coverage</strong></p>
<p>India has transformed. <strong>National Statistical Office 2025</strong> survey shows.&nbsp; Next sentence.</p>
<img src="x.jpg"><script>var a=1;</script>
<p><b>Pillar 2:</b> <b>Primary Care Through</b> <span style="font-weight:bold">AAM</span></p>
<p>Each <strong>AAM offers 12 free services</strong>. There are now:</p>
<ul><li><strong>1.86+ lakh</strong> Ayushman Arogya Mandirs, including:<ul><li>1.34 lakh Sub Health Centres</li><li>24,483 PHCs</li></ul></li>
<li><strong>Over 47 crore calls were recorded</strong></li></ul>
<p><em>Cancer Care</em></p>
<p><em>Surakshit Matritva:</em> Guarantees free care.</p>
<p><strong>References</strong></p><p><a href="http://x">http://x</a></p>
</div><footer><p>Visitor Counter</p></footer></body></html>"""


def parse(html=HTML):
    return ingest.parse_html(html, min_words=10, phrases=("12 free services",))


def test_title_metadata_and_container():
    doc = parse()
    assert doc.title == "India’s Health Transformation"
    assert doc.posted_on == "06 JUN 2026 12:29PM by PIB Delhi"
    assert doc.selector.startswith("div.innner")
    assert doc.problems == []


def test_headings_lists_and_noise():
    text = parse().text
    assert text.startswith("# India’s Health Transformation\n")
    assert "## Towards Universal Health Coverage" in text
    assert "## Pillar 2: Primary Care Through AAM" in text  # bold split over several tags
    assert "### Cancer Care" in text  # italic-only line
    assert "Surakshit Matritva: Guarantees free care." in text  # partly italic -> normal text
    assert "- 1.86+ lakh Ayushman Arogya Mandirs, including:\n  - 1.34 lakh Sub Health Centres" in text
    assert "- Over 47 crore calls were recorded" in text  # fully-bold list item is not a heading
    for noise in ("Home", "About PIB", "Posted On", "Visitor Counter", "http://x", "References", "var a"):
        assert noise not in text


def test_summary_box_in_table_is_kept():
    assert "Rs. 5 lakh cover is provided." in parse().text


def test_falls_back_to_body_when_wrapper_class_unknown():
    html = HTML.replace("innner-page-main-about-us-content-right-part", "something-else")
    doc = parse(html)
    assert doc.problems == []
    assert "## Towards Universal Health Coverage" in doc.text
    assert "Home" not in doc.text


def test_validation_flags_bad_extraction():
    doc = ingest.parse_html("<html><body><p>Access denied</p></body></html>")
    assert doc.problems


def test_fallback_to_snapshot_when_download_fails(tmp_path, monkeypatch):
    cfg = Config(data_dir=tmp_path / "data").validate()
    cfg.snapshot_dir.mkdir(parents=True)
    snap = Config().snapshot_text_path
    shutil.copy(snap, cfg.snapshot_text_path)

    def boom(*a, **k):
        raise ingest.IngestError("no network")

    monkeypatch.setattr(ingest, "download_html", boom)
    result = ingest.run_ingest(cfg)
    assert result.method == "snapshot-fallback"
    assert cfg.processed_text_path.exists()
    assert '"method": "snapshot-fallback"' in cfg.processed_meta_path.read_text(encoding="utf-8")

    with pytest.raises(ingest.IngestError):
        ingest.run_ingest(cfg, allow_fallback=False)


def test_ingest_from_local_html_file(tmp_path, monkeypatch):
    cfg = Config(data_dir=tmp_path / "data").validate()
    page = tmp_path / "page.html"
    page.write_text(HTML, encoding="utf-8")
    # relax validation for the tiny synthetic page
    monkeypatch.setattr(ingest, "MIN_EXPECTED_WORDS", 10)
    monkeypatch.setattr(ingest, "REQUIRED_PHRASES", ["12 free services"])
    orig = ingest.parse_html
    monkeypatch.setattr(ingest, "parse_html", lambda html: orig(html, 10, ["12 free services"]))
    result = ingest.run_ingest(cfg, from_file=page)
    assert result.method == "from-file"
    assert cfg.raw_html_path.exists()
    assert "12 free services" in cfg.processed_text_path.read_text(encoding="utf-8")

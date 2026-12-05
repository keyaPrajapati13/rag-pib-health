"""Document ingestion: download the PIB page and convert it to clean text.

Output format (``data/processed/pib_health_transformation.txt``)::

    # Title
    paragraph...
    ## Heading            <- a bold-only paragraph on the PIB page
    ### Sub-heading       <- a short italic-only paragraph
    - list item
      - nested item

Pipeline: download HTML -> walk the DOM keeping bold/italic information ->
classify paragraphs (heading / list item / text) -> drop page chrome and the
"References" list -> validate -> write text + metadata.

If the live page cannot be downloaded or parsed sensibly, the committed
snapshot in ``data/snapshot/`` is used so the rest of the pipeline still runs
(the metadata file records which source was used).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .chunking import count_words
from .config import Config

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)
DEFAULT_TITLE = "India’s Health Transformation"

# Tried in order; the first one whose extracted text passes validation wins.
CONTAINER_SELECTORS = [
    "div.innner-page-main-about-us-content-right-part",  # PIB's (mis-spelled) content wrapper
    "div#PdfDiv",
    "div.content-area",
    "article",
    "main",
    "body",
]

SKIP_TAGS = {"script", "style", "noscript", "head", "svg", "img", "iframe", "form", "button",
             "select", "option", "nav", "footer", "figure", "picture", "video", "audio"}
BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "table", "thead", "tbody", "tr", "td", "th",
              "section", "article", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6",
              "main", "aside", "dl", "dt", "dd", "center"}
LIST_TAGS = {"ul", "ol"}

# Paragraphs that are page chrome rather than content.
NOISE_PATTERNS = [
    r"^posted on\b.*", r"^pib backgrounder$", r"^release id\b.*", r"^\(?release id.*",
    r"^visitor counter.*", r"^read this release in.*", r"^share$", r"^-+ ?words.*",
    r"^click here to see pdf.*", r"^pib research\b.*", r"^follow us.*",
    r"^\d{1,2}\s+[a-z]{3}\s+\d{4}.*\bby\s+pib\b.*",
]
_NOISE_RE = re.compile("|".join(f"(?:{p})" for p in NOISE_PATTERNS), re.IGNORECASE)

# Phrases that must appear in a correctly extracted document.
REQUIRED_PHRASES = [
    "Ayushman Arogya Mandir", "PM-ABHIM", "Ayushman Bharat Digital Mission",
    "Mission Indradhanush", "eSanjeevani", "Tele-MANAS", "Rs. 5 lakh",
]
MIN_EXPECTED_WORDS = 4000


class IngestError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_html(url: str, dest: Path, timeout: int = 30, retries: int = 3) -> bytes:
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": USER_AGENT, "Accept-Language": "en-IN,en;q=0.9"},
                timeout=timeout,
            )
            response.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(response.content)
            log.info("Downloaded %s (%d bytes) -> %s", url, len(response.content), dest)
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            log.warning("Download attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise IngestError(f"Could not download {url}: {last_error}")


# --------------------------------------------------------------------------- #
# HTML -> paragraphs
# --------------------------------------------------------------------------- #
@dataclass
class _Run:
    text: str
    bold: bool
    italic: bool


@dataclass
class _Para:
    runs: list[_Run]
    is_li: bool
    depth: int
    heading_level: int  # 0 = not an <h*> tag

    @property
    def text(self) -> str:
        return _clean("".join(r.text for r in self.runs))

    def fraction(self, attr: str) -> float:
        total = sum(len(re.sub(r"\s", "", r.text)) for r in self.runs)
        if total == 0:
            return 0.0
        marked = sum(len(re.sub(r"\s", "", r.text)) for r in self.runs if getattr(r, attr))
        return marked / total


_BOLD_STYLE = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.I)
_ITALIC_STYLE = re.compile(r"font-style\s*:\s*italic", re.I)
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ").translate(_ZERO_WIDTH)
    return re.sub(r"\s+", " ", text).strip()


def extract_paragraphs(root: Tag) -> list[_Para]:
    """Walk the DOM and return paragraphs, remembering bold/italic runs."""
    paragraphs: list[_Para] = []
    current: list[_Run] = []
    state = {"list_depth": 0, "li": 0, "heading": 0}

    def flush() -> None:
        nonlocal current
        if any(r.text.strip() for r in current):
            paragraphs.append(
                _Para(
                    runs=current,
                    is_li=state["li"] > 0,
                    depth=max(0, state["list_depth"] - 1),
                    heading_level=state["heading"],
                )
            )
        current = []

    def walk(node, bold: bool, italic: bool) -> None:
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            current.append(_Run(str(node), bold, italic))
            return
        if not isinstance(node, Tag):
            return
        name = (node.name or "").lower()
        if name in SKIP_TAGS:
            return
        if name == "br":
            flush()
            return
        style = node.get("style", "") or ""
        is_bold = bold or name in ("b", "strong") or bool(_BOLD_STYLE.search(style))
        is_italic = italic or name in ("i", "em") or bool(_ITALIC_STYLE.search(style))

        if name in BLOCK_TAGS:
            flush()
            if name in LIST_TAGS:
                state["list_depth"] += 1
            if name == "li":
                state["li"] += 1
            if len(name) == 2 and name[0] == "h" and name[1].isdigit():
                state["heading"] = int(name[1])
            for child in node.children:
                walk(child, is_bold, is_italic)
            flush()
            if name in LIST_TAGS:
                state["list_depth"] -= 1
            if name == "li":
                state["li"] -= 1
            if state["heading"] and name.startswith("h") and len(name) == 2:
                state["heading"] = 0
        else:
            for child in node.children:
                walk(child, is_bold, is_italic)

    walk(root, False, False)
    flush()
    return paragraphs


# --------------------------------------------------------------------------- #
# Paragraphs -> structured text
# --------------------------------------------------------------------------- #
def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower().replace("’", "'"))


def _word_count(text: str) -> int:
    return count_words(text)


def paragraphs_to_text(paragraphs: list[_Para], title: str) -> str:
    items: list[tuple[str, str, int]] = []  # (kind, text, depth)
    title_key = _norm_title(title)

    for para in paragraphs:
        text = para.text
        if not text:
            continue
        words = _word_count(text)
        bold, italic = para.fraction("bold"), para.fraction("italic")

        if para.heading_level == 1:
            items.append(("title", text, 0))
        elif para.heading_level >= 2:
            items.append(("h2", text, 0))
        elif para.is_li:
            items.append(("li", text, para.depth))
        elif bold >= 0.9 and words <= 25 and not text.endswith((".", "!")):
            items.append(("h2", text, 0))
        elif italic >= 0.9 and bold < 0.9 and words <= 8 and not text.endswith((".", ":", "!")):
            items.append(("h3", text, 0))
        else:
            items.append(("p", text, 0))

    # Drop everything up to the last piece of header chrome near the top
    # (title, "Posted On", "PIB Backgrounder"...).
    start = 0
    for idx, (kind, text, _) in enumerate(items[:40]):
        if _norm_title(text) == title_key or _NOISE_RE.match(text) or kind == "title":
            start = idx + 1
    items = items[start:]

    out: list[tuple[str, str, int]] = []
    for kind, text, depth in items:
        if kind in ("h2", "h3") and text.strip(" :").lower() in ("references", "reference"):
            break  # everything after is the bibliography / page footer
        if kind == "title" or _NOISE_RE.match(text):
            continue
        if _norm_title(text) == title_key:
            continue
        out.append((kind, text, depth))

    lines: list[str] = [f"# {title}", ""]
    prev_kind = None
    for kind, text, depth in out:
        if kind == "h2":
            lines += ["", f"## {text}", ""]
        elif kind == "h3":
            lines += ["", f"### {text}", ""]
        elif kind == "li":
            if prev_kind not in ("li",):
                lines.append("")
            lines.append("  " * depth + f"- {text}")
        else:
            lines += ["", text, ""]
        prev_kind = kind

    body = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


# --------------------------------------------------------------------------- #
# Validation / top-level parsing
# --------------------------------------------------------------------------- #
def validate_text(text: str, min_words: int = MIN_EXPECTED_WORDS, phrases=REQUIRED_PHRASES) -> list[str]:
    problems: list[str] = []
    words = _word_count(text)
    if words < min_words:
        problems.append(f"only {words} words extracted (expected >= {min_words})")
    lowered = text.lower()
    missing = [p for p in phrases if p.lower() not in lowered]
    if missing:
        problems.append("missing expected phrases: " + ", ".join(missing))
    if lowered.count("http") > 5:
        problems.append("text contains many URLs (reference list / navigation leaked in?)")
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.split()) >= 12]
    if paragraphs:
        duplicated = len(paragraphs) - len(set(paragraphs))
        if duplicated / len(paragraphs) > 0.2:
            problems.append("content appears duplicated")
    return problems


@dataclass
class ParsedDocument:
    title: str
    text: str
    posted_on: Optional[str]
    selector: str
    problems: list[str] = field(default_factory=list)


def _get_title(soup: BeautifulSoup) -> str:
    tag = soup.find("meta", attrs={"property": "og:title"})
    if tag and tag.get("content", "").strip():
        return _clean(tag["content"])
    return DEFAULT_TITLE


def _get_posted_on(soup: BeautifulSoup) -> Optional[str]:
    text = _clean(soup.get_text(" "))
    match = re.search(
        r"(\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{1,2}:\d{2}\s*[AP]M(?:\s+by\s+PIB\s+[A-Za-z]+)?)", text
    )
    return match.group(1) if match else None


def parse_html(html: bytes | str, min_words: int = MIN_EXPECTED_WORDS, phrases=REQUIRED_PHRASES) -> ParsedDocument:
    soup = BeautifulSoup(html, "html.parser")
    title = _get_title(soup)
    posted_on = _get_posted_on(soup)

    best: Optional[ParsedDocument] = None
    candidates = [(sel, soup.select_one(sel)) for sel in CONTAINER_SELECTORS]
    candidates.append(("<whole document>", soup))
    for selector, root in candidates:
        if root is None:
            continue
        text = paragraphs_to_text(extract_paragraphs(root), title)
        problems = validate_text(text, min_words, phrases)
        doc = ParsedDocument(title, text, posted_on, selector, problems)
        if not problems:
            log.info("Extracted document using selector %r", selector)
            return doc
        if best is None or _word_count(doc.text) > _word_count(best.text):
            best = doc
    assert best is not None
    return best


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class IngestResult:
    method: str  # "live" | "from-file" | "cached-raw" | "snapshot-fallback"
    words: int
    text_path: Path
    notes: list[str] = field(default_factory=list)


def _write_outputs(cfg: Config, text: str, meta: dict) -> None:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_text_path.write_text(text, encoding="utf-8")
    meta = {
        **meta,
        "words": _word_count(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "processed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cfg.processed_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def run_ingest(
    cfg: Config,
    url: Optional[str] = None,
    from_file: Optional[Path] = None,
    allow_fallback: bool = True,
) -> IngestResult:
    url = url or cfg.source_url
    notes: list[str] = []
    method = "live"
    parsed: Optional[ParsedDocument] = None
    failure: Optional[str] = None

    try:
        if from_file is not None:
            html = Path(from_file).read_bytes()
            cfg.raw_dir.mkdir(parents=True, exist_ok=True)
            if Path(from_file).resolve() != cfg.raw_html_path.resolve():
                shutil.copyfile(from_file, cfg.raw_html_path)
            method = "from-file"
        else:
            try:
                html = download_html(url, cfg.raw_html_path)
            except IngestError as exc:
                if not cfg.raw_html_path.exists():
                    raise
                notes.append(f"Download failed ({exc}); using previously downloaded HTML.")
                html = cfg.raw_html_path.read_bytes()
                method = "cached-raw"
        parsed = parse_html(html)
        if parsed.problems:
            raise IngestError("extracted text failed validation: " + "; ".join(parsed.problems))
    except (IngestError, OSError) as exc:
        failure = str(exc)

    if failure is None and parsed is not None:
        _write_outputs(
            cfg,
            parsed.text,
            {"source_url": url, "title": parsed.title, "posted_on": parsed.posted_on,
             "method": method, "container": parsed.selector},
        )
        return IngestResult(method, _word_count(parsed.text), cfg.processed_text_path, notes)

    # ---- fallback -----------------------------------------------------------
    if not allow_fallback:
        raise IngestError(failure or "ingestion failed")
    if not cfg.snapshot_text_path.exists():
        raise IngestError(f"{failure}; and no snapshot found at {cfg.snapshot_text_path}")
    log.warning("Live ingestion failed (%s). Falling back to the bundled snapshot.", failure)
    text = cfg.snapshot_text_path.read_text(encoding="utf-8")
    _write_outputs(
        cfg,
        text,
        {"source_url": url, "title": DEFAULT_TITLE, "posted_on": "06 JUN 2026 12:29PM by PIB Delhi",
         "method": "snapshot-fallback", "fallback_reason": failure},
    )
    notes.append(f"Live ingestion failed: {failure}")
    notes.append("Used the bundled snapshot of the same PIB page (data/snapshot/).")
    return IngestResult("snapshot-fallback", _word_count(text), cfg.processed_text_path, notes)

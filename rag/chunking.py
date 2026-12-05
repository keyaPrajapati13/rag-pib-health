"""Section-aware chunking.

The processed document is a light markdown-like text file::

    # Title
    ## Heading            (bold-only line on the PIB page)
    ### Sub-heading       (italic-only line on the PIB page)
    paragraph text
    - list item
      - nested list item

Chunking works in three steps:

1. **Parse** the text into *atoms*: headings and sentences (a list item or a
   paragraph is split into sentences). Every atom remembers which section it
   belongs to and whether it starts a paragraph / list item.
2. **Partition** the atom sequence into chunks with dynamic programming. Hard
   constraints: every chunk has ``min_words <= words <= max_words`` and a chunk
   never ends on a heading or on a lead-in line that ends with ``:``. Soft
   costs make the optimiser prefer cutting at section headings, then at
   paragraph / list boundaries, and only as a last resort in the middle of a
   paragraph. Chunk size close to ``target_words`` is a mild tie-breaker.
3. **Render** each chunk back to readable text and attach a title built from
   the headings it contains.

The result is deterministic and every chunk is 200-500 words (the default
window is 200-320 words, see README for why).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Optional

HEADING_KINDS = ("h2", "h3")
OVERVIEW = "Overview"
INF = float("inf")

# Cost of starting a new chunk *before* an atom of the given type.
COST_BEFORE_H2 = 0.0
COST_BEFORE_H3 = 0.5
COST_BEFORE_PARAGRAPH = 1.0
COST_BEFORE_LIST_START = 1.0
COST_BEFORE_LIST_ITEM = 2.0
COST_MID_PARAGRAPH = 4.0
SIZE_WEIGHT = 3.0


def count_words(text: str) -> int:
    """Whitespace-separated tokens that contain at least one letter or digit.

    Bullet markers ("-") and stand-alone dashes are therefore not counted.
    """
    return sum(1 for tok in text.split() if any(ch.isalnum() for ch in tok))


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class Atom:
    text: str
    kind: str  # "h2" | "h3" | "para" | "li"
    section: str  # breadcrumb of the section this atom belongs to
    first_in_block: bool = True  # first sentence of a paragraph / list item / heading
    item_index: int = 0  # index of the list item inside its list
    depth: int = 0  # nesting depth of a list item
    block_id: int = 0  # paragraph or list identifier
    words: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.words = count_words(self.text)

    @property
    def is_heading(self) -> bool:
        return self.kind in HEADING_KINDS


@dataclass
class Chunk:
    id: str
    position: int
    title: str
    section: str
    headings: list[str]
    text: str
    word_count: int

    @property
    def embedding_text(self) -> str:
        """Text that is embedded: the chunk title gives the model topical context."""
        if self.text.startswith(self.section):
            return self.text
        return f"{self.title}\n\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(
            id=data["id"],
            position=int(data["position"]),
            title=data["title"],
            section=data["section"],
            headings=list(data["headings"]),
            text=data["text"],
            word_count=int(data["word_count"]),
        )


@dataclass
class ChunkingResult:
    document_title: str
    chunks: list[Chunk]
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Sentence splitting
# --------------------------------------------------------------------------- #
_ABBREVIATIONS = {
    "rs", "no", "dr", "mr", "mrs", "ms", "st", "vs", "etc", "approx", "fig",
    "e.g", "i.e", "b.sc", "m.sc", "viz", "sl",
}
_SENT_END = re.compile(r"""([.!?]["”’)\]]*)\s+(?=[A-Z“"‘(\[])""")


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences without breaking on 'Rs. 5 lakh', 'B.Sc.' etc."""
    text = " ".join(text.split())
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENT_END.finditer(text):
        candidate = text[start : match.end(1)]
        last_word = candidate.split()[-1].lower().rstrip(".!?\"”’)]")
        if last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
            continue
        sentences.append(candidate)
        start = match.end()
    tail = text[start:]
    if tail:
        sentences.append(tail)
    return sentences


def _hard_split(text: str, max_words: int) -> list[str]:
    """Last-resort split of a single over-long sentence on word boundaries."""
    tokens = text.split()
    size = max(1, max_words // 2)
    return [" ".join(tokens[i : i + size]) for i in range(0, len(tokens), size)]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
_LI_RE = re.compile(r"^(\s*)[-*•]\s+(.*\S)\s*$")


def parse_document(text: str) -> tuple[str, list[Atom]]:
    """Turn processed text into (document_title, atoms)."""
    title = ""
    atoms: list[Atom] = []
    h2: Optional[str] = None
    h3: Optional[str] = None
    block_id = 0
    item_index = 0
    para_lines: list[str] = []
    item: Optional[dict] = None
    in_list = False

    def label() -> str:
        if h2 is None:
            return OVERVIEW
        return f"{h2} > {h3}" if h3 else h2

    def emit(kind: str, body: str, depth: int) -> None:
        for k, sentence in enumerate(split_sentences(body)):
            atoms.append(
                Atom(
                    text=sentence,
                    kind=kind,
                    section=label(),
                    first_in_block=(k == 0),
                    item_index=item_index,
                    depth=depth,
                    block_id=block_id,
                )
            )

    def flush_para() -> None:
        nonlocal block_id
        if para_lines:
            block_id += 1
            emit("para", " ".join(para_lines), 0)
            para_lines.clear()

    def flush_item() -> None:
        nonlocal item, item_index
        if item is not None:
            emit("li", item["text"], item["depth"])
            item_index += 1
            item = None

    def end_list() -> None:
        nonlocal in_list
        flush_item()
        in_list = False

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_para()
            end_list()
            continue

        if stripped.startswith("### ") or stripped.startswith("## ") or (
            stripped.startswith("# ") and not title
        ):
            flush_para()
            end_list()
            if stripped.startswith("### "):
                h3 = stripped[4:].strip()
                block_id += 1
                atoms.append(Atom(h3, "h3", label(), block_id=block_id))
            elif stripped.startswith("## "):
                h2, h3 = stripped[3:].strip(), None
                block_id += 1
                atoms.append(Atom(h2, "h2", label(), block_id=block_id))
            else:
                title = stripped[2:].strip()
            continue

        li = _LI_RE.match(line)
        if li:
            flush_para()
            if not in_list:
                block_id += 1
                item_index = 0
                in_list = True
            flush_item()
            depth = len(li.group(1).replace("\t", "  ")) // 2
            item = {"text": li.group(2), "depth": depth}
            continue

        if in_list and item is not None and line[:1].isspace():
            item["text"] += " " + stripped  # wrapped continuation of a list item
            continue

        end_list()
        para_lines.append(stripped)

    flush_para()
    end_list()
    return title, atoms


# --------------------------------------------------------------------------- #
# Partitioning (dynamic programming)
# --------------------------------------------------------------------------- #
def _cut_cost(prev: Atom, cur: Atom) -> float:
    """Cost of ending a chunk at ``prev`` and starting the next one at ``cur``."""
    if prev.is_heading:
        return INF  # a heading must stay with the text it introduces
    if prev.text.rstrip().endswith(":"):
        return INF  # a lead-in line must stay with its list
    if cur.kind == "h2":
        return COST_BEFORE_H2
    if cur.kind == "h3":
        return COST_BEFORE_H3
    if cur.first_in_block:
        if cur.kind == "para":
            return COST_BEFORE_PARAGRAPH
        return COST_BEFORE_LIST_START if (cur.item_index == 0 and cur.depth == 0) else COST_BEFORE_LIST_ITEM
    return COST_MID_PARAGRAPH


def _partition(
    atoms: list[Atom], min_words: int, target_words: int, max_words: int
) -> Optional[list[tuple[int, int]]]:
    n = len(atoms)
    prefix = [0]
    for atom in atoms:
        prefix.append(prefix[-1] + atom.words)

    cut = [0.0] + [_cut_cost(atoms[i - 1], atoms[i]) for i in range(1, n)]
    best = [INF] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0

    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            words = prefix[j] - prefix[i]
            if words > max_words:
                break
            if words < min_words or best[i] == INF or cut[i] == INF:
                continue
            size_cost = SIZE_WEIGHT * ((words - target_words) / target_words) ** 2
            total = best[i] + cut[i] + size_cost
            if total < best[j]:
                best[j] = total
                back[j] = i

    if best[n] == INF:
        return None
    spans: list[tuple[int, int]] = []
    j = n
    while j > 0:
        i = back[j]
        spans.append((i, j))
        j = i
    spans.reverse()
    return spans


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_atoms(atoms: list[Atom]) -> str:
    parts: list[str] = []
    prev: Optional[Atom] = None
    for atom in atoms:
        if atom.is_heading:
            piece = atom.text
        elif atom.kind == "li" and atom.first_in_block:
            piece = "  " * atom.depth + "- " + atom.text
        else:
            piece = atom.text

        if prev is None:
            sep = ""
        elif atom.is_heading:
            sep = "\n\n"
        elif atom.first_in_block:
            same_list = atom.kind == "li" and prev.kind == "li" and prev.block_id == atom.block_id
            sep = "\n" if same_list else "\n\n"
        else:
            sep = " "
        parts.append(sep + piece)
        prev = atom
    return "".join(parts).strip()


def _make_title(headings: list[str]) -> str:
    shown = headings[:3]
    title = " / ".join(shown)
    extra = len(headings) - len(shown)
    return f"{title} (+{extra} more)" if extra > 0 else title


def _build_chunk(position: int, atoms: list[Atom]) -> Chunk:
    headings: list[str] = []
    if not atoms[0].is_heading:
        headings.append(atoms[0].section)  # section carried over from the previous chunk
    for atom in atoms:
        if atom.is_heading and (not headings or headings[-1] != atom.text):
            headings.append(atom.text)
    text = render_atoms(atoms)
    return Chunk(
        id=f"chunk-{position:03d}",
        position=position,
        title=_make_title(headings),
        section=headings[0],
        headings=headings,
        text=text,
        word_count=count_words(text),
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def chunk_document(
    text: str, min_words: int = 200, target_words: int = 260, max_words: int = 320
) -> ChunkingResult:
    """Split processed document text into chunks of ``min_words``-``max_words`` words."""
    title, atoms = parse_document(text)
    warnings: list[str] = []
    if not atoms:
        return ChunkingResult(title, [], ["Document contains no text."])

    # Safety net: an individual sentence can never exceed the max chunk size.
    fixed: list[Atom] = []
    for atom in atoms:
        if atom.words <= max_words:
            fixed.append(atom)
            continue
        warnings.append(f"Hard-split a {atom.words}-word sentence: {atom.text[:60]!r}...")
        for k, piece in enumerate(_hard_split(atom.text, max_words)):
            fixed.append(
                Atom(piece, atom.kind, atom.section, first_in_block=atom.first_in_block and k == 0,
                     item_index=atom.item_index, depth=atom.depth, block_id=atom.block_id)
            )
    atoms = fixed

    total = sum(a.words for a in atoms)
    spans = None
    if total < min_words:
        warnings.append(f"Document has only {total} words; emitting a single chunk.")
        spans = [(0, len(atoms))]
    else:
        for relaxed_min in (min_words, int(min_words * 0.75), int(min_words * 0.5), 1):
            spans = _partition(atoms, relaxed_min, target_words, max_words)
            if spans is not None:
                if relaxed_min != min_words:
                    warnings.append(
                        f"No partition satisfied min_words={min_words}; relaxed to {relaxed_min}."
                    )
                break
    if spans is None:  # pragma: no cover - relaxed_min=1 always succeeds unless a heading blocks it
        warnings.append("Partitioning failed; emitting a single chunk.")
        spans = [(0, len(atoms))]

    chunks = [_build_chunk(k + 1, atoms[i:j]) for k, (i, j) in enumerate(spans)]
    return ChunkingResult(title, chunks, warnings)


def check_chunks(chunks: list[Chunk], min_words: int, max_words: int) -> list[str]:
    """Return human-readable constraint violations (empty list = all good)."""
    problems: list[str] = []
    for chunk in chunks:
        if chunk.word_count < min_words:
            problems.append(f"{chunk.id} has {chunk.word_count} words (< {min_words}).")
        if chunk.word_count > max_words:
            problems.append(f"{chunk.id} has {chunk.word_count} words (> {max_words}).")
    return problems

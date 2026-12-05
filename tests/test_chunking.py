import re

from rag.chunking import (Chunk, check_chunks, chunk_document, count_words, parse_document,
                          split_sentences)


def test_split_sentences_keeps_abbreviations_together():
    text = "Treatment worth Rs. 1,80,435 crore was provided. B.Sc. Nursing seats rose by 53%. Next sentence here."
    parts = split_sentences(text)
    assert parts == [
        "Treatment worth Rs. 1,80,435 crore was provided.",
        "B.Sc. Nursing seats rose by 53%.",
        "Next sentence here.",
    ]


def test_count_words_ignores_bullets_and_dashes():
    assert count_words("- one two – three") == 3


def test_all_chunks_within_assignment_limits(snapshot_text):
    result = chunk_document(snapshot_text, 200, 260, 320)
    assert result.warnings == []
    assert len(result.chunks) >= 15
    for chunk in result.chunks:
        assert 200 <= chunk.word_count <= 500, chunk.id
        assert chunk.word_count == count_words(chunk.text)
    assert check_chunks(result.chunks, 200, 500) == []


def test_no_content_lost_or_duplicated(snapshot_text):
    _, atoms = parse_document(snapshot_text)
    result = chunk_document(snapshot_text)
    assert sum(c.word_count for c in result.chunks) == sum(a.words for a in atoms)

    def norm(s):
        return re.sub(r"[\s\-–#]+", "", s)

    joined = norm("".join(c.text for c in result.chunks))
    original = norm("".join(a.text for a in atoms))
    assert joined == original


def test_chunks_never_end_on_heading_or_leadin(snapshot_text):
    result = chunk_document(snapshot_text)
    headings = {line.lstrip("# ").strip() for line in snapshot_text.splitlines() if line.startswith("#")}
    for chunk in result.chunks:
        last_line = chunk.text.strip().splitlines()[-1].strip()
        assert last_line not in headings, f"{chunk.id} ends with heading {last_line!r}"
        assert not last_line.endswith(":"), f"{chunk.id} ends with a lead-in line"


def test_chunks_are_cut_on_structure_not_mid_paragraph(snapshot_text):
    from rag.chunking import _partition

    _, atoms = parse_document(snapshot_text)
    spans = _partition(atoms, 200, 260, 320)
    mid = [i for i, _ in spans[1:] if not atoms[i].first_in_block]
    assert mid == []


def test_each_chunk_has_title_and_section(snapshot_text):
    for chunk in chunk_document(snapshot_text).chunks:
        assert chunk.title and chunk.section and chunk.headings


def test_key_topics_are_findable(snapshot_text):
    chunks = chunk_document(snapshot_text).chunks
    for phrase in ["AB-PMJAY", "Ayushman Arogya Mandirs", "PM-ABHIM", "ABDM", "Mission Indradhanush", "NHM"]:
        assert any(phrase in c.text for c in chunks), phrase


def test_deterministic(snapshot_text):
    a = [c.to_dict() for c in chunk_document(snapshot_text).chunks]
    b = [c.to_dict() for c in chunk_document(snapshot_text).chunks]
    assert a == b


def test_tiny_document_gives_single_chunk():
    result = chunk_document("# T\n\n## H\n\nJust a few words here.")
    assert len(result.chunks) == 1
    assert result.warnings


def test_overlong_sentence_is_hard_split():
    long_sentence = " ".join(["word"] * 700) + "."
    text = f"# T\n\n## H\n\n{long_sentence}\n\nAnother sentence follows here."
    result = chunk_document(text, 200, 260, 320)
    assert all(c.word_count <= 320 for c in result.chunks)
    assert any("Hard-split" in w for w in result.warnings)


def test_chunk_roundtrip_dict(snapshot_text):
    chunk = chunk_document(snapshot_text).chunks[0]
    assert Chunk.from_dict(chunk.to_dict()) == chunk

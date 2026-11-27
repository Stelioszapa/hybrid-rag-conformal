import pytest

from src.indexing.chunking import RecursiveChunker, SemanticChunker, chunk_corpus
from src.indexing.embedders import HashingEmbedder


def make_doc(n_sent=120, per_par=10):
    sents = [f"Sentence number {i} discusses topic {i % 7} with several extra words." for i in range(n_sent)]
    pars = [" ".join(sents[i:i + per_par]) for i in range(0, n_sent, per_par)]
    return "\n\n".join(pars)


def test_chunks_respect_size_limit():
    for size in (64, 128, 256):
        ch = RecursiveChunker(size, size // 8).chunk_document("d", "T", make_doc())
        assert ch and max(c.n_tokens for c in ch) <= size


def test_char_offsets_reproduce_text():
    doc = make_doc()
    for c in RecursiveChunker(100, 12).chunk_document("d", "T", doc):
        assert doc[c.char_start:c.char_end] == c.text


def test_chunks_cover_whole_document():
    doc = make_doc()
    ch = RecursiveChunker(100, 12).chunk_document("d", "T", doc)
    covered = set()
    for c in ch:
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i in range(len(doc.rstrip())))


def test_overlap_shares_text_between_neighbours():
    ch = RecursiveChunker(100, 30).chunk_document("d", "T", make_doc())
    assert any(a.char_end > b.char_start for a, b in zip(ch, ch[1:]))
    no = RecursiveChunker(100, 0 + 1).chunk_document("d", "T", make_doc())
    assert sum(a.char_end > b.char_start for a, b in zip(no, no[1:])) < sum(a.char_end > b.char_start for a, b in zip(ch, ch[1:]))


def test_metadata_is_preserved():
    ch = RecursiveChunker(100, 10).chunk_document("doc42", "My title", make_doc(), start_id=7)
    assert [c.chunk_index for c in ch] == list(range(len(ch)))
    assert ch[0].chunk_id == 7 and all(c.doc_id == "doc42" and c.title == "My title" for c in ch)
    assert ch[0].index_text.startswith("My title\n")


def test_larger_window_gives_fewer_chunks():
    corpus = {"a": {"title": "", "text": make_doc()}}
    n256 = len(chunk_corpus(corpus, RecursiveChunker(256, 32)))
    n512 = len(chunk_corpus(corpus, RecursiveChunker(512, 64)))
    n64 = len(chunk_corpus(corpus, RecursiveChunker(64, 8)))
    assert n64 > n256 >= n512 >= 1


def test_invalid_overlap_raises_and_empty_doc_is_empty():
    with pytest.raises(ValueError):
        RecursiveChunker(10, 10)
    assert RecursiveChunker(50, 5).chunk_document("d", "", "") == []


def test_semantic_chunker_respects_max_size_and_offsets():
    doc = make_doc(40)
    sc = SemanticChunker(HashingEmbedder(128), size=60, overlap=10, threshold=0.0)
    ch = sc.chunk_document("d", "T", doc)
    assert ch and max(c.n_tokens for c in ch) <= 60
    assert all(doc[c.char_start:c.char_end] == c.text for c in ch)


def test_single_long_word_stream_is_hard_split():
    ch = RecursiveChunker(20, 2).chunk_document("d", "", " ".join(["w"] * 100))
    assert len(ch) >= 5 and max(c.n_tokens for c in ch) <= 20

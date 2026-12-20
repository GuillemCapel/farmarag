from farmarag.ingest.chunking import chunk_text
from farmarag.ingest.html import html_to_text
from farmarag.ingest.pipeline import read_corpus, write_corpus
from farmarag.text import normalize, split_sentences, tokenize


def test_normalize_removes_accents_and_case():
    assert normalize("  Ácido  ACETILSALICÍLICO ") == "acido acetilsalicilico"


def test_tokenize_stems_and_drops_stopwords():
    tokens = tokenize("¿Cuáles son las contraindicaciones del ibuprofeno?")
    assert "las" not in tokens and "son" not in tokens
    assert tokenize("contraindicaciones")[0] == tokenize("contraindicación")[0]


def test_split_sentences_keeps_abbreviations():
    sents = split_sentences("Tomar aprox. 2 comprimidos al día. No superar la dosis máxima.")
    assert len(sents) == 2
    assert sents[0].startswith("Tomar aprox. 2")


def test_html_to_text_flattens_tables_lists_and_drops_heading():
    html = (
        "<h3>4.8 Reacciones adversas</h3><p>Texto inicial.</p>"
        "<table><tr><th>Frecuencia</th><th>Reacción</th></tr>"
        "<tr><td>Frecuentes</td><td>Náuseas</td></tr></table>"
        "<ul><li>Uno</li><li>Dos</li></ul>"
    )
    text = html_to_text(html, title="Reacciones adversas")
    lines = text.splitlines()
    assert lines[0] == "Texto inicial."
    assert "Frecuentes | Náuseas" in lines
    assert "• Uno" in lines and "• Dos" in lines


def test_html_to_text_empty():
    assert html_to_text("") == ""


def test_chunk_text_respects_limits_and_overlaps():
    paragraphs = [f"Párrafo número {i} con algo de texto clínico relevante." for i in range(30)]
    chunks = chunk_text("\n".join(paragraphs), max_chars=300, overlap_chars=80)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    # consecutive chunks share at least one paragraph (overlap)
    assert set(chunks[0].splitlines()) & set(chunks[1].splitlines())


def test_chunk_text_splits_huge_paragraph_by_sentence():
    para = " ".join(f"Frase {i} sobre la dosis recomendada." for i in range(100))
    chunks = chunk_text(para, max_chars=200, overlap_chars=0)
    assert all(len(c) <= 200 for c in chunks)
    assert "Frase 99" in chunks[-1]


def test_chunks_never_cross_sections(chunks):
    by_id = {c.id: c for c in chunks}
    assert len(by_id) == len(chunks)  # ids are unique
    for c in chunks:
        assert c.id.startswith(f"{c.nregistro}:{c.section}:")
        assert c.url.endswith(f"/{c.section}")
    # empty parent section "4 DATOS CLÍNICOS" produces no chunk
    assert not any(c.section == "4" for c in chunks)


def test_corpus_roundtrip(tmp_path, chunks):
    path = tmp_path / "corpus.jsonl"
    write_corpus(chunks, path)
    assert read_corpus(path) == chunks

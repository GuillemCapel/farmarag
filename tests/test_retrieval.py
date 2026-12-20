import numpy as np
import pytest

from farmarag.retrieval.embeddings import HashingEmbedder, build_embedder
from farmarag.retrieval.fusion import reciprocal_rank_fusion
from farmarag.retrieval.index import Index, IndexMismatchError
from farmarag.retrieval.query import (
    DrugResolver,
    is_possible_emergency,
    predict_sections,
    section_matches,
    unknown_drug_mentions,
)
from farmarag.retrieval.retriever import RetrievalConfig, Retriever


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60)
    assert fused[1] == pytest.approx(fused[2])
    assert fused[1] > fused[3] > 0
    assert 4 in fused


def test_rrf_weights_length_checked():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], weights=[1.0, 2.0])


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=512)
    a = emb.embed_query("dosis máxima de ibuprofeno")
    b = emb.embed_query("dosis máxima de ibuprofeno")
    assert np.allclose(a, b)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    sim_close = float(a @ emb.embed_query("dosis maxima del ibuprofeno"))
    sim_far = float(a @ emb.embed_query("conservar en nevera"))
    assert sim_close > sim_far


def test_build_embedder_specs():
    assert build_embedder("none") is None
    assert build_embedder("hashing:256").dim == 256
    with pytest.raises(ValueError):
        build_embedder("unknown:x")


@pytest.mark.parametrize(
    "query,expected",
    [
        ("¿Puedo tomar Nolotil con Sintrom?", ["metamizol", "acenocumarol"]),
        ("dosis de ibuprofreno", ["ibuprofeno"]),  # typo
        ("efectos adversos de la aspirina", ["ácido acetilsalicílico"]),
        ("ácido acetilsalicílico y embarazo", ["ácido acetilsalicílico"]),
        ("¿Quién ganó la liga?", []),
        # different molecules that differ only by a prefix must NOT be "typo-corrected"
        ("dosis de esomeprazol", []),
        ("desloratadina y sueño", []),
        ("contraindicaciones del ketoprofeno", []),  # regression: was matched across "del"
        ("omeprasol y embarazo", ["omeprazol"]),
    ],
)
def test_drug_resolver(query, expected):
    resolver = DrugResolver(
        [
            "ibuprofeno",
            "metamizol",
            "acenocumarol",
            "ácido acetilsalicílico",
            "omeprazol",
            "loratadina",
        ]
    )
    assert resolver.resolve(query) == expected


def test_unknown_drug_detection():
    resolver = DrugResolver(["ibuprofeno"])
    assert unknown_drug_mentions("¿Qué dosis de sildenafilo se usa?", resolver) == ["sildenafilo"]
    assert unknown_drug_mentions("dosis de ibuprofeno", resolver) == []


@pytest.mark.parametrize(
    "query,section",
    [
        ("¿Cada cuántas horas se toma?", "4.2"),
        ("¿Se puede tomar dando el pecho?", "4.6"),
        ("¿Puedo conducir?", "4.7"),
        ("efectos secundarios", "4.8"),
        ("¿Qué hago si me he tomado demasiadas?", "4.9"),
        ("¿Lleva lactosa?", "6.1"),
        ("¿Para qué sirve?", "4.1"),
    ],
)
def test_section_prediction(query, section):
    assert section in predict_sections(query)


def test_section_matches_prefix():
    assert section_matches("4.8.1", ["4.8"])
    assert not section_matches("4.80", ["4.8"])


def test_emergency_detection():
    assert is_possible_emergency("Mi hijo se ha tomado 10 pastillas de ficticiol")
    assert is_possible_emergency("Me he tomado toda la caja")
    assert not is_possible_emergency("¿Cuál es la dosis máxima?")


def test_hybrid_retrieval_finds_right_section(index, embedder):
    retriever = Retriever(index, embedder)
    res = retriever.retrieve("¿Cuál es la dosis máxima diaria de ficticiol?", top_k=3)
    assert res.detected_drugs == ["ficticiol"]
    assert res.results[0].chunk.section == "4.2"
    assert res.results[0].chunk.drug_key == "ficticiol"


def test_drug_filter_restricts_results(index, embedder):
    retriever = Retriever(index, embedder)
    res = retriever.retrieve("contraindicaciones de inventamida", top_k=5)
    assert {r.chunk.drug_key for r in res.results} == {"inventamida"}
    assert res.results[0].chunk.section == "4.3"


def test_bm25_only_mode(index):
    retriever = Retriever(index, embedder=None)
    res = retriever.retrieve(
        "excipientes ficticiol lactosa", top_k=2, config=RetrievalConfig(mode="bm25", rerank=False)
    )
    assert res.results[0].chunk.section == "6.1"


def test_dense_mode_requires_embedder(index):
    with pytest.raises(RuntimeError):
        Retriever(index, embedder=None).retrieve("x y z", config=RetrievalConfig(mode="dense"))


class _FakeReranker:
    name = "fake"

    def score(self, query, texts):
        # pretend the reranker loves passages about storage temperature
        return np.array([5.0 if "25 ºC" in t else -5.0 for t in texts])


def test_reranker_reorders_and_sets_confidence(index, embedder):
    retriever = Retriever(index, embedder, reranker=_FakeReranker())
    res = retriever.retrieve("ficticiol", top_k=3, config=RetrievalConfig(section_prior=False))
    assert res.results[0].chunk.section == "6.4"
    assert res.confidence > 0.99
    assert res.confidence_source == "reranker"
    assert "rerank" in res.results[0].scores


def test_index_save_load_roundtrip(tmp_path, index):
    index.save(tmp_path)
    loaded = Index.load(tmp_path, expected_embedder=index.embedder_name)
    assert len(loaded) == len(index)
    assert np.allclose(loaded.embeddings, index.embeddings)
    with pytest.raises(IndexMismatchError):
        Index.load(tmp_path, expected_embedder="fastembed:other")


def test_index_load_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path / "nope")


def test_two_drugs_imply_interaction_section(index, embedder):
    res = Retriever(index, embedder).retrieve(
        "¿Puedo tomar ficticiol si tomo inventamida?", top_k=3
    )
    assert set(res.detected_drugs) == {"ficticiol", "inventamida"}
    assert "4.5" in res.predicted_sections
    assert res.results[0].chunk.section == "4.5"


class _RecordingReranker:
    name = "recording"

    def __init__(self):
        self.queries = []

    def score(self, query, texts):
        self.queries.append(query)
        return np.zeros(len(texts))


def test_models_see_canonical_drug_names(chunks, embedder):
    from farmarag.retrieval.query import DrugResolver

    index = Index.build(chunks, embedder)
    resolver = DrugResolver(index.drug_keys, aliases={"testolin": "ficticiol"})
    reranker = _RecordingReranker()
    Retriever(index, embedder, reranker, resolver).retrieve("¿Puedo tomar Testolin?")
    assert "ficticiol" in reranker.queries[0] and "testolin" not in reranker.queries[0]


def test_interaction_queries_carry_drug_classes():
    from farmarag.retrieval.query import DrugResolver, drug_classes
    from farmarag.retrieval.retriever import canonicalize

    assert "anticoagulantes orales" in drug_classes("acenocumarol")
    assert drug_classes("no-existe") == []
    resolver = DrugResolver(["metamizol", "acenocumarol"])
    q = "¿Puedo tomar Nolotil si tomo Sintrom?"
    text = canonicalize(q, resolver.mentions(q), with_classes=True)
    assert "metamizol (pirazolonas" in text and "acenocumarol (anticoagulantes orales" in text

import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from farmarag.api import create_app
from farmarag.eval.dataset import EvalQuestion
from farmarag.eval.metrics import hit_at_k, ndcg_at_k, reciprocal_rank
from farmarag.eval.runner import run_full_evaluation
from farmarag.ingest.cima import CimaClient, CimaError
from farmarag.ingest.pipeline import run_ingestion

BASE = "https://cima.test/rest"


# ----------------------------------------------------------------------------- API
def test_api_endpoints(rag):
    client = TestClient(create_app(rag=rag))
    assert client.get("/health").json()["status"] == "ok"
    drugs = client.get("/api/drugs").json()
    assert {d["drug_key"] for d in drugs} == {"ficticiol", "inventamida"}
    r = client.post("/api/ask", json={"question": "¿Cuál es la dosis máxima diaria de ficticiol?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["section"] == "4.2"
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert "FarmaRAG" in client.get("/").text


# ----------------------------------------------------------------------------- CIMA client
@respx.mock
def test_cima_ingestion_end_to_end(tmp_path, labels):
    product = labels["products"][0]
    respx.get(f"{BASE}/medicamentos").mock(
        return_value=httpx.Response(
            200,
            json={
                "totalFilas": 2,
                "resultados": [
                    {
                        "nregistro": "1",
                        "nombre": "OTRO/FICTICIOL",
                        "docs": [{"tipo": 1, "secc": True}],
                    },
                    {
                        "nregistro": product["nregistro"],
                        "nombre": product["nombre"],
                        "docs": [{"tipo": 1, "secc": True, "fecha": 1700000000000}],
                    },
                ],
            },
        )
    )
    respx.get(f"{BASE}/medicamento").mock(
        return_value=httpx.Response(
            200,
            json={
                "nregistro": product["nregistro"],
                "nombre": product["nombre"],
                "labtitular": "Testlab",
                "principiosActivos": product["principiosActivos"],
                "docs": [{"tipo": 1, "secc": True, "fecha": 1700000000000}],
            },
        )
    )
    respx.get(f"{BASE}/docSegmentado/contenido/1").mock(
        return_value=httpx.Response(200, json=product["sections"])
    )
    client = CimaClient(BASE, cache_dir=tmp_path / "cache", delay_s=0)
    manifest = run_ingestion(["ficticiol"], client, tmp_path / "corpus.jsonl")
    assert manifest["drugs"][0]["nregistro"] == product["nregistro"]
    assert manifest["drugs"][0]["chunks"] > 5
    assert json.loads((tmp_path / "manifest.json").read_text())["failed"] == []

    # second run is served from the on-disk cache (no network)
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=AssertionError("network used"))
        run_ingestion(["ficticiol"], client, tmp_path / "corpus2.jsonl")


@respx.mock
def test_cima_errors_are_reported(tmp_path):
    respx.get(f"{BASE}/medicamentos").mock(return_value=httpx.Response(500))
    client = CimaClient(BASE, delay_s=0, max_retries=2)
    with pytest.raises(CimaError):
        client.search(nombre="x")
    manifest = run_ingestion(["x"], client, tmp_path / "c.jsonl")
    assert manifest["failed"][0]["drug_key"] == "x"


# ----------------------------------------------------------------------------- eval
def test_metrics():
    rel = [False, True, False, True]
    assert hit_at_k(rel, 1) == 0 and hit_at_k(rel, 2) == 1
    assert reciprocal_rank(rel) == 0.5
    assert 0 < ndcg_at_k(rel, 4) < 1
    assert ndcg_at_k([True, True], 2) == pytest.approx(1.0)


def test_eval_question_relevance(chunks):
    q = EvalQuestion(id="q", question="?", drugs=["Ficticiol"], sections=["4.2"])
    assert any(q.is_relevant(c) for c in chunks)
    assert not EvalQuestion(id="n", question="?", type="out_of_scope").is_relevant(chunks[0])


def test_full_evaluation_runs(tmp_path, rag, settings):
    qs = [
        {
            "id": "a1",
            "question": "¿Cuál es la dosis máxima de ficticiol?",
            "drugs": ["ficticiol"],
            "sections": ["4.2"],
        },
        {
            "id": "a2",
            "question": "¿Inventamida está contraindicada en el embarazo?",
            "drugs": ["inventamida"],
            "sections": ["4.3", "4.6"],
            "style": "lay",
        },
        {
            "id": "a3",
            "question": "dosis de un fármaco que no está",
            "drugs": ["paracetamol"],
            "sections": ["4.2"],
        },
        {"id": "n1", "question": "¿Quién ganó la liga?", "type": "out_of_scope"},
        {
            "id": "n2",
            "question": "Dosis de sildenafilo",
            "type": "not_in_corpus",
            "drugs": ["sildenafilo"],
        },
    ]
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in qs), encoding="utf-8")
    summary = run_full_evaluation(settings, path, tmp_path / "out", generation=True, rag=rag)
    assert summary["skipped_questions"] == 1
    assert "BM25" in summary["retrieval"] and "Hybrid (RRF)" in summary["retrieval"]
    assert summary["abstention"]["metrics"]["correct_abstention_rate"] == 1.0
    assert summary["generation"]["metrics"]["answer_rate"] == 1.0
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Retrieval ablation" in report and "End-to-end answers" in report

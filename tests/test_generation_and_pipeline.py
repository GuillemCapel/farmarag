import pytest

from farmarag.generation.citations import check_grounding, parse_citations, strip_citations
from farmarag.generation.llm import LLMError
from farmarag.generation.prompts import NO_ANSWER, build_user_prompt
from farmarag.guardrails import DISCLAIMER, EMERGENCY_WARNING
from farmarag.pipeline import FarmaRAG


def test_parse_citations_formats():
    assert parse_citations("A [1]. B [2][3]. C [1, 4]. D [2; 5]") == [1, 2, 3, 4, 5]
    assert strip_citations("Dosis 500 mg [1].") == "Dosis 500 mg."


def test_grounding_supported_and_unsupported(rag):
    passages = rag.retrieve("dosis máxima diaria de ficticiol").results
    ok = check_grounding("La dosis máxima diaria es de 1.500 mg [1].", passages)
    assert ok.score == 1.0
    # wrong number -> unsupported even though the words match
    bad = check_grounding("La dosis máxima diaria es de 4.000 mg [1].", passages)
    assert bad.score == 0.0
    # sentence without any citation -> unsupported
    nocite = check_grounding("La dosis máxima diaria es de 1.500 mg.", passages)
    assert nocite.unsupported
    invalid = check_grounding("La dosis máxima diaria es de 1.500 mg [9].", passages)
    assert invalid.invalid == [9]


def test_prompt_contains_numbered_sources(rag):
    passages = rag.retrieve("contraindicaciones de ficticiol").results
    prompt = build_user_prompt("¿Contraindicaciones?", passages)
    assert "[1] FICTICIOL TESTLAB" in prompt and "sección 4.3" in prompt


def test_extractive_answer_is_cited_and_grounded(rag):
    ans = rag.ask("¿Cuál es la dosis máxima diaria de ficticiol?")
    assert not ans.abstained
    assert ans.generator == "extractive"
    assert "1.500 mg" in ans.answer
    assert ans.citations and ans.citations[0].section == "4.2"
    assert ans.grounding == 1.0
    assert DISCLAIMER in ans.warnings


def test_out_of_scope_is_refused(rag):
    ans = rag.ask("¿Quién ganó el mundial de fútbol de 2010?")
    assert ans.abstained and ans.abstain_reason == "out_of_scope"
    assert not ans.citations


def test_unknown_drug_is_refused(rag):
    ans = rag.ask("¿Cuál es la dosis de sildenafilo?")
    assert ans.abstained and ans.abstain_reason == "unknown_drug"
    assert "sildenafilo" in ans.answer


def test_emergency_warning_is_added(rag):
    ans = rag.ask("Mi hijo se ha tomado 10 comprimidos de ficticiol, ¿qué hago? sobredosis")
    assert EMERGENCY_WARNING in ans.warnings


class _ScriptedLLM:
    name = "scripted"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _rag_with(llm, index, embedder, settings):
    return FarmaRAG(index, embedder=embedder, llm=llm, settings=settings)


def test_llm_answer_with_invalid_citation_is_cleaned(index, embedder, settings):
    llm = _ScriptedLLM("La dosis máxima diaria es de 1.500 mg [1]. Dato inventado [7].")
    ans = _rag_with(llm, index, embedder, settings).ask("dosis máxima de ficticiol")
    assert "[7]" not in ans.answer
    assert any("inválidas" in w for w in ans.warnings)
    assert [c.index for c in ans.citations] == [1]


def test_llm_no_answer_token_becomes_abstention(index, embedder, settings):
    llm = _ScriptedLLM(f"{NO_ANSWER}.")
    ans = _rag_with(llm, index, embedder, settings).ask("¿Cuánto cuesta el ficticiol?")
    assert ans.abstained and ans.abstain_reason == "not_in_context"


def test_llm_failure_falls_back_to_extractive(index, embedder, settings):
    llm = _ScriptedLLM(LLMError("connection refused"))
    ans = _rag_with(llm, index, embedder, settings).ask("dosis máxima diaria de ficticiol")
    assert ans.generator == "extractive"
    assert any("no está disponible" in w for w in ans.warnings)


def test_llm_failure_raises_when_fallback_disabled(index, embedder, settings):
    settings.llm_fallback_to_extractive = False
    llm = _ScriptedLLM(LLMError("boom"))
    with pytest.raises(LLMError):
        _rag_with(llm, index, embedder, settings).ask("dosis máxima diaria de ficticiol")


def test_scope_thresholds_depend_on_confidence_source(rag):
    from farmarag.guardrails import pre_generation_check

    res = rag.retrieve("dosis máxima diaria de ficticiol")
    low = res.model_copy(update={"confidence": 0.01})
    kwargs = {"min_confidence": 0.2, "min_rerank_confidence": 0.005}
    reranked = low.model_copy(update={"confidence_source": "reranker"})
    assert not pre_generation_check("q", reranked, rag.resolver, **kwargs).abstain
    lexical = low.model_copy(update={"confidence_source": "lexical"})
    assert pre_generation_check("q", lexical, rag.resolver, **kwargs).abstain
    no_drug = reranked.model_copy(update={"detected_drugs": [], "confidence": 0.4})
    assert pre_generation_check("q", no_drug, rag.resolver, **kwargs).reason == "out_of_scope"


def test_prompt_notes_explain_brands_and_classes():
    from farmarag.models import RetrievalResult
    from farmarag.pipeline import drug_notes

    r = RetrievalResult(
        query="q",
        results=[],
        detected_drugs=["metamizol", "acenocumarol"],
        drug_aliases={"nolotil": "metamizol", "sintrom": "acenocumarol"},
    )
    notes = drug_notes(r)
    assert "«nolotil» se refiere a metamizol (nombre comercial o variante)." in notes
    assert any(n.startswith("acenocumarol pertenece a: anticoagulantes orales") for n in notes)
    assert drug_notes(RetrievalResult(query="q", results=[], detected_drugs=["x"])) == []


def test_grounding_maps_brand_names_to_active_ingredient(rag):
    passages = rag.retrieve("dosis máxima diaria de ficticiol").results
    sentence = "La dosis máxima diaria de Testolin es de 1.500 mg [1]."
    strict = check_grounding(sentence, passages, min_support=0.9)
    aliased = check_grounding(
        sentence, passages, min_support=0.9, aliases={"testolin": "ficticiol"}
    )
    assert strict.score == 0.0 and aliased.score == 1.0

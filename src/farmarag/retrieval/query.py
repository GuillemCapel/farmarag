"""Query understanding: which drug(s) and which label section(s) is the user asking about?

Everything here is deterministic and explainable (no LLM call), so it is cheap, testable and
its contribution can be measured in the ablation study.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from rapidfuzz import fuzz, process

from farmarag.text import STOPWORDS, normalize

# ----------------------------------------------------------------------------- drugs


def load_brand_aliases() -> dict[str, str]:
    raw = resources.files("farmarag.data").joinpath("brand_aliases.json").read_text("utf-8")
    return {normalize(k): v for k, v in json.loads(raw)["aliases"].items()}


def _is_prefixed_variant(a: str, b: str) -> bool:
    """True for different molecules that only differ by a prefix: esomeprazol / omeprazol,
    desloratadina / loratadina, levocetirizina / cetirizina. Typos never look like this."""
    short, long_ = sorted((a, b), key=len)
    return len(long_) - len(short) >= 2 and long_.endswith(short)


@dataclass(frozen=True)
class DrugMention:
    drug_key: str
    surface: str
    score: float


class DrugResolver:
    """Maps free text (generic names, brand names, typos) to drug keys present in the index."""

    def __init__(
        self,
        drug_keys: Iterable[str],
        aliases: dict[str, str] | None = None,
        *,
        fuzzy_threshold: float = 88.0,
        min_fuzzy_len: int = 6,
    ) -> None:
        self.drug_keys = sorted(set(drug_keys))
        known = {normalize(k): k for k in self.drug_keys}
        self.vocab: dict[str, str] = dict(known)
        for alias, target in (aliases if aliases is not None else load_brand_aliases()).items():
            if normalize(target) in known:
                self.vocab[normalize(alias)] = known[normalize(target)]
        self.fuzzy_threshold = fuzzy_threshold
        self.min_fuzzy_len = min_fuzzy_len
        self._max_ngram = max((len(v.split()) for v in self.vocab), default=1)

    def mentions(self, query: str) -> list[DrugMention]:
        words = re.findall(r"[a-z0-9]+", normalize(query))
        found: list[DrugMention] = []
        used: set[int] = set()
        for n in range(self._max_ngram, 0, -1):
            for i in range(len(words) - n + 1):
                span = set(range(i, i + n))
                if span & used:
                    continue
                gram = " ".join(words[i : i + n])
                if n == 1 and gram in STOPWORDS:
                    continue
                target = self.vocab.get(gram)
                score = 100.0
                # Fuzzy matching only on spans made of content words: "del ketoprofeno" must not
                # be "corrected" to "dexketoprofeno".
                has_stopword = any(w in STOPWORDS for w in words[i : i + n])
                if target is None and not has_stopword and len(gram) >= self.min_fuzzy_len:
                    match = process.extractOne(
                        gram,
                        self.vocab.keys(),
                        scorer=fuzz.ratio,
                        score_cutoff=self.fuzzy_threshold,
                    )
                    if match and not _is_prefixed_variant(gram, match[0]):
                        target, score = self.vocab[match[0]], float(match[1])
                if target is not None:
                    found.append(DrugMention(target, gram, score))
                    used |= span
        # de-duplicate, keep order of first appearance
        seen: set[str] = set()
        ordered = []
        for m in sorted(found, key=lambda m: words.index(m.surface.split()[0])):
            if m.drug_key not in seen:
                seen.add(m.drug_key)
                ordered.append(m)
        return ordered

    def resolve(self, query: str) -> list[str]:
        return [m.drug_key for m in self.mentions(query)]


# INN-style suffixes: a word ending like this is very likely a drug name.
_DRUG_SUFFIXES = (
    "prazol",
    "pril",
    "sartan",
    "statina",
    "olol",
    "dipino",
    "azepam",
    "azolam",
    "cilina",
    "micina",
    "floxacino",
    "ciclina",
    "tidina",
    "afilo",
    "afil",
    "mab",
    "inib",
    "ciclovir",
    "triptan",
    "fenaco",
    "profeno",
    "coxib",
    "gliptina",
    "gliflozina",
    "parina",
    "xaban",
    "gatran",
    "setron",
    "lukast",
    "tiazida",
    "semida",
    "tiapina",
    "peridona",
    "oxetina",
    "pramina",
    "glutida",
    "dronato",
    "conazol",
    "barbital",
    "metasona",
    "sona",
    "triptilina",
    "tadina",
    "astina",
    "izina",
    "zolam",
    "dazol",
    "lukast",
    "tropio",
    "terol",
    "fibrato",
)


def unknown_drug_mentions(query: str, resolver: DrugResolver) -> list[str]:
    """Drug-looking words that the index does not know about (e.g. 'sildenafilo')."""
    known = set(resolver.vocab)
    out = []
    for word in re.findall(r"[a-z]+", normalize(query)):
        if len(word) < 6 or word in known:
            continue
        stem = word[:-1] if word.endswith(("o", "a")) else word
        if (
            word.endswith(_DRUG_SUFFIXES) or stem.endswith(_DRUG_SUFFIXES)
        ) and not resolver.resolve(word):
            out.append(word)
    return out


# ----------------------------------------------------------------------------- sections

# (section, patterns on accent-free lower-case text). Order matters only for readability.
SECTION_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    (
        "4.1",
        (
            r"\bindicaci",
            r"para que (sirve|se usa|se utiliza|esta indicad)",
            r"\bse usa para\b",
            r"\bsirve para\b",
            r"\butiliza para\b",
            r"\btrata(r|miento)? (de|el|la)\b",
        ),
    ),
    (
        "4.2",
        (
            r"\bdosis\b",
            r"\bposolog",
            r"cuant[oa]s? (pastillas|comprimidos|capsulas|mg|veces)",
            r"cada cuant",
            r"como (se )?(toma|tomar|administra)",
            r"\bdosificaci",
            r"\bpauta\b",
            r"\bal dia\b",
            r"en ayunas",
            r"con comida",
            r"antes o despues de",
            r"\b(niños|ninos|pediatric|ancianos|insuficiencia renal|insuficiencia hepatica)\b",
        ),
    ),
    (
        "4.3",
        (
            r"contraindica",
            r"no (debe|puede|se puede|deberia) (tomar|usar|utilizar)",
            r"quien no (debe|puede)",
            r"\bprohibid",
        ),
    ),
    ("4.4", (r"\badvertencia", r"\bprecauci", r"\bcuidado\b", r"\briesgo", r"\balcohol\b")),
    (
        "4.5",
        (
            r"\binteracci",
            r"\bjunto (con|a)\b",
            r"\bcombinar\b",
            r"\bmezclar\b",
            r"tomar (con|a la vez)",
            r"\bcon otros medicamentos\b",
            r"\bal mismo tiempo\b",
            r"\bpomelo\b",
            r"\balcohol\b",
        ),
    ),
    (
        "4.6",
        (
            r"\bembaraz",
            r"\blactancia\b",
            r"(dar|dando|doy|da) (el )?pecho",
            r"\bamamant",
            r"\bfertilidad\b",
            r"\bgestaci",
            r"\bbebe\b",
        ),
    ),
    ("4.7", (r"\bconduc", r"\bmaquinas?\b", r"\bvolante\b", r"\bcoche\b")),
    (
        "4.8",
        (
            r"efectos? (adversos?|secundarios?|indeseables?)",
            r"reacciones? adversas?",
            r"\bproduce\b",
            r"\bprovoca\b",
            r"\bda (sueño|sueno|nauseas|dolor)",
            r"\bsomnolencia\b",
            r"\bme (da|sienta)\b",
            r"\bengord",
            r"\bmare(a|o)",
            r"\b(da|dar|provoca|produce|causa) (sueno|hambre|mareos?|nauseas|dolor)",
            r"\bpesadilla",
            r"\b(sube|baja|bajar|subir)\b",
            r"\bhinch",
            r"\bes malo para\b",
            r"\bacelera",
            r"\bquita (el|la|las|los)\b",
        ),
    ),
    (
        "4.9",
        (
            r"\bsobredosis\b",
            r"\bintoxica",
            r"\bdemasiad[oa]s?\b",
            r"\bme he tomado\b",
            r"dosis (excesiva|alta)",
            r"\bse ha tomado\b",
        ),
    ),
    ("5.1", (r"mecanismo de accion", r"como (actua|funciona)", r"\bfarmacodinami")),
    (
        "5.2",
        (
            r"\bsemivida\b",
            r"vida media",
            r"\babsorci",
            r"\bmetaboli",
            r"\beliminaci",
            r"\bfarmacocineti",
            r"\bbiodisponibilidad\b",
            r"cuanto tarda",
            r"cuanto dura",
        ),
    ),
    (
        "6.1",
        (
            r"\bexcipientes?\b",
            r"\blactosa\b",
            r"\bgluten\b",
            r"\bsacarosa\b",
            r"\bque (lleva|contiene)\b",
            r"\bcomposici",
        ),
    ),
    ("6.3", (r"\bcaducidad\b", r"periodo de validez", r"\bcaduca")),
    ("6.4", (r"\bconserva", r"\bnevera\b", r"\btemperatura\b", r"\bguardar\b", r"\bfrigorifico\b")),
]

_COMPILED = [(sec, tuple(re.compile(p) for p in pats)) for sec, pats in SECTION_PATTERNS]


def predict_sections(query: str) -> list[str]:
    """Label sections the question most likely targets (may be empty or several)."""
    text = normalize(query)
    return [sec for sec, pats in _COMPILED if any(p.search(text) for p in pats)]


def section_matches(section: str, targets: Iterable[str]) -> bool:
    return any(section == t or section.startswith(f"{t}.") for t in targets)


# ----------------------------------------------------------------------------- drug classes


@lru_cache(maxsize=1)
def _drug_classes() -> dict[str, list[str]]:
    raw = resources.files("farmarag.data").joinpath("drug_classes.json").read_text("utf-8")
    return {normalize(k): v for k, v in json.loads(raw)["classes"].items()}


def drug_classes(drug_key: str) -> list[str]:
    """Pharmacological classes of a drug, as labels name them ("anticoagulantes orales")."""
    return _drug_classes().get(normalize(drug_key), [])


# ----------------------------------------------------------------------------- lay language


@lru_cache(maxsize=1)
def _thesaurus() -> list[tuple[re.Pattern, str]]:
    raw = resources.files("farmarag.data").joinpath("lay_thesaurus.json").read_text("utf-8")
    return [(re.compile(k), v) for k, v in json.loads(raw)["expansions"].items()]


def expand_query(query: str) -> str:
    """Append clinical vocabulary for patient-language expressions ("engorda" -> "aumento de
    peso"). Used for the lexical retriever only."""
    text = normalize(query)
    extra = [terms for pattern, terms in _thesaurus() if pattern.search(text)]
    return f"{query} {' '.join(extra)}" if extra else query


# ----------------------------------------------------------------------------- safety

_EMERGENCY = [
    re.compile(p)
    for p in (
        r"\b(me|se|nos|le) (he|ha|han|hemos) (tomado|tragado|bebido)\b.*\b(\d{2,}|muchas|muchos|"
        r"demasiad|toda la caja|todo el bote|el bote|la caja)",
        r"\bsobredosis\b",
        r"\bintoxica(do|da|cion)\b",
        r"\bse ha tragado\b",
        r"\b(nino|nina|bebe|hijo|hija) .*\b(se ha tomado|ha tomado|se ha comido|ha comido)\b",
    )
]


def is_possible_emergency(query: str) -> bool:
    text = normalize(query)
    return any(p.search(text) for p in _EMERGENCY)

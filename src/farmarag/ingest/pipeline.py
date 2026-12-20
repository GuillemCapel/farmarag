"""End-to-end ingestion: active ingredient list -> CIMA labels -> section-aware chunks (JSONL)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

from farmarag.ingest.chunking import Section, chunk_sections
from farmarag.ingest.cima import FICHA_TECNICA, SECTION_URL, CimaClient
from farmarag.ingest.html import html_to_text
from farmarag.models import Chunk

log = logging.getLogger(__name__)


def read_drug_list(path: Path) -> list[str]:
    """One active ingredient per line; '#' starts a comment."""
    drugs: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            drugs.append(line.lower())
    return drugs


def sections_from_cima(raw_sections: Iterable[dict]) -> list[Section]:
    out = []
    for raw in raw_sections:
        title = (raw.get("titulo") or "").strip()
        out.append(
            Section(
                number=str(raw.get("seccion", "")).strip(),
                title=title,
                text=html_to_text(raw.get("contenido") or "", title=title),
                order=int(raw.get("orden") or 0),
            )
        )
    return sorted(out, key=lambda s: s.order)


def ingest_drug(
    client: CimaClient, active_ingredient: str, *, max_chars: int, overlap_chars: int
) -> tuple[list[Chunk], dict]:
    product = client.find_reference_product(active_ingredient)
    if product is None:
        raise LookupError(f"No marketed product with a segmented label for '{active_ingredient}'")
    nregistro = str(product["nregistro"])
    raw = client.section_content(nregistro, FICHA_TECNICA)
    sections = sections_from_cima(raw)
    actives = [p.get("nombre", "").lower() for p in product.get("principiosActivos") or []]
    chunks = chunk_sections(
        sections,
        nregistro=nregistro,
        drug_name=product.get("nombre", ""),
        drug_key=active_ingredient,
        active_ingredients=actives or [active_ingredient],
        url_template=SECTION_URL,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    ft = next((d for d in product.get("docs") or [] if d.get("tipo") == FICHA_TECNICA), {})
    manifest_entry = {
        "drug_key": active_ingredient,
        "nregistro": nregistro,
        "name": product.get("nombre"),
        "lab": product.get("labtitular"),
        "label_updated": ft.get("fecha"),
        "sections": len([s for s in sections if s.text]),
        "chunks": len(chunks),
    }
    return chunks, manifest_entry


def run_ingestion(
    drugs: list[str],
    client: CimaClient,
    corpus_path: Path,
    *,
    max_chars: int = 1200,
    overlap_chars: int = 200,
    on_progress: Callable[[str, int | None, str | None], None] | None = None,
) -> dict:
    all_chunks: list[Chunk] = []
    manifest: dict = {
        "source": "AEMPS CIMA (https://cima.aemps.es)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "drugs": [],
        "failed": [],
    }
    for drug in drugs:
        try:
            chunks, entry = ingest_drug(
                client, drug, max_chars=max_chars, overlap_chars=overlap_chars
            )
        except Exception as exc:  # keep going: one bad drug must not kill the run
            log.warning("Skipping %s: %s", drug, exc)
            manifest["failed"].append({"drug_key": drug, "error": str(exc)})
            if on_progress:
                on_progress(drug, None, str(exc))
            continue
        all_chunks.extend(chunks)
        manifest["drugs"].append(entry)
        if on_progress:
            on_progress(drug, len(chunks), None)

    write_corpus(all_chunks, corpus_path)
    manifest_path = corpus_path.with_name("manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def write_corpus(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def read_corpus(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]

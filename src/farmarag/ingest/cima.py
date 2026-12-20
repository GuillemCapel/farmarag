"""Minimal client for the public AEMPS CIMA REST API.

Docs: https://cima.aemps.es/cima/resources/docs/CIMA_REST_API.pdf

Responses are cached on disk, so re-running the ingestion is fast, works offline and is polite
to a public service.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from farmarag.text import normalize

log = logging.getLogger(__name__)

FICHA_TECNICA = 1
PROSPECTO = 2
SECTION_URL = "https://cima.aemps.es/cima/dochtml/ft/{nregistro}/{section}/FichaTecnica.html"
DOC_URL = "https://cima.aemps.es/cima/dochtml/ft/{nregistro}/FichaTecnica.html"


class CimaError(RuntimeError):
    pass


class CimaClient:
    def __init__(
        self,
        base_url: str = "https://cima.aemps.es/cima/rest",
        *,
        cache_dir: Path | None = None,
        delay_s: float = 0.25,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.delay_s = delay_s
        self.max_retries = max_retries
        self._client = client or httpx.Client(
            timeout=timeout_s,
            headers={
                "User-Agent": "farmarag/0.1 (research prototype)",
                "Accept": "application/json",
            },
            follow_redirects=True,
        )
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ low level
    def _cache_path(self, path: str, params: dict[str, Any]) -> Path | None:
        if not self.cache_dir:
            return None
        key = json.dumps([path, sorted(params.items())], ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def get(self, path: str, **params: Any) -> Any:
        params = {k: v for k, v in params.items() if v is not None}
        cache = self._cache_path(path, params)
        if cache and cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))

        url = f"{self.base_url}/{path.lstrip('/')}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.get(url, params=params)
                resp.raise_for_status()
                if resp.status_code == 204 or not resp.content:
                    data: Any = None
                else:
                    data = resp.json()
                break
            except (httpx.HTTPError, ValueError) as exc:  # network, HTTP or JSON errors
                last_error = exc
                log.warning(
                    "CIMA %s failed (attempt %d/%d): %s", path, attempt, self.max_retries, exc
                )
                time.sleep(self.delay_s * 2**attempt)
        else:
            raise CimaError(f"CIMA request failed: {url} {params}") from last_error

        if cache is not None:
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        time.sleep(self.delay_s)
        return data

    # ------------------------------------------------------------------ endpoints
    def search(self, **params: Any) -> list[dict[str, Any]]:
        data = self.get("medicamentos", **params)
        if data is None:
            return []
        if isinstance(data, dict):
            return list(data.get("resultados") or [])
        return list(data)

    def medicamento(self, nregistro: str) -> dict[str, Any]:
        data = self.get("medicamento", nregistro=nregistro)
        if not data:
            raise CimaError(f"Unknown nregistro {nregistro}")
        return data

    def sections(self, nregistro: str, tipo_doc: int = FICHA_TECNICA) -> list[dict[str, Any]]:
        return self.get(f"docSegmentado/secciones/{tipo_doc}", nregistro=nregistro) or []

    def section_content(
        self, nregistro: str, tipo_doc: int = FICHA_TECNICA, seccion: str | None = None
    ) -> list[dict[str, Any]]:
        data = self.get(f"docSegmentado/contenido/{tipo_doc}", nregistro=nregistro, seccion=seccion)
        if data is None:
            return []
        return data if isinstance(data, list) else [data]

    # ------------------------------------------------------------------ helpers
    def find_reference_product(
        self, active_ingredient: str, *, max_pages: int = 3
    ) -> dict[str, Any] | None:
        """Pick one representative, marketed product whose label is available by sections.

        Preference: single-ingredient generic named after the molecule, with a segmented
        "ficha técnica", most recently updated.
        """
        target = normalize(active_ingredient)
        # CIMA names some ingredients differently (e.g. "ACETILSALICILICO ACIDO"), so fall back to
        # searching by the most distinctive word when the full name returns nothing.
        terms = [
            active_ingredient,
            *sorted((w for w in target.split() if len(w) >= 6), key=len, reverse=True),
        ]
        candidates: list[tuple[tuple, dict[str, Any]]] = []
        for term in terms:
            self._collect_candidates(term, target, candidates, max_pages)
            if candidates:
                break

        fallback: dict[str, Any] | None = None
        for _, item in sorted(candidates, key=lambda c: c[0], reverse=True)[:5]:
            detail = self.medicamento(item["nregistro"])
            if len(detail.get("principiosActivos") or []) == 1:
                return detail
            fallback = fallback or detail
        return fallback

    def _collect_candidates(self, term: str, target: str, candidates: list, max_pages: int) -> None:
        for page in range(1, max_pages + 1):
            results = self.search(practiv1=term, comerc=1, autorizados=1, pagina=page)
            if not results:
                break
            for item in results:
                ft = next(
                    (d for d in item.get("docs") or [] if d.get("tipo") == FICHA_TECNICA), None
                )
                if not ft or not ft.get("secc"):
                    continue
                name = normalize(item.get("nombre", ""))
                rank_key = (
                    name.startswith(target),
                    "/" not in name and " y " not in name,
                    ft.get("fecha") or 0,
                )
                candidates.append((rank_key, item))
            if len(results) < 25:
                break

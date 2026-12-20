"""Convert CIMA section HTML into clean, paragraph-structured plain text.

Tables are flattened row by row ("cell | cell | cell") so that dosing tables and adverse
reaction frequency tables stay searchable, and list items keep a bullet so that the chunker
can respect their boundaries.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from farmarag.text import normalize

_BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "section"}
_MULTI_NL = re.compile(r"\n{2,}")
_SPACES = re.compile(r"[ \t\u00a0]+")


def _table_to_text(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_SPACES.sub(" ", c.get_text(" ", strip=True)) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def html_to_text(html: str, *, title: str | None = None) -> str:
    """Return clean text with one paragraph per line."""
    if not html or not html.strip():
        return ""
    soup = BeautifulSoup(html, "lxml")
    for bad in soup(["script", "style", "img"]):
        bad.decompose()

    # Flatten tables first so that their cells do not get merged into one paragraph.
    for table in soup.find_all("table"):
        table.replace_with(NavigableString(f"\n{_table_to_text(table)}\n"))

    for li in soup.find_all("li"):
        li.insert(0, NavigableString("• "))

    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before(NavigableString("\n"))
        tag.insert_after(NavigableString("\n"))

    text = soup.get_text()
    lines = [_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    # CIMA repeats the section heading inside the content: drop it.
    if title and lines:
        norm_title = normalize(title)
        while lines and norm_title and normalize(lines[0]).endswith(norm_title):
            lines.pop(0)

    return _MULTI_NL.sub("\n", "\n".join(lines)).strip()

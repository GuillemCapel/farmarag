"""Command line interface: ``farmarag --help``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from farmarag.config import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """FarmaRAG: grounded, cited Q&A over Spanish drug labels."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def ingest(
    drugs: Path = typer.Option(Path("data/drugs.txt"), help="Active ingredients, one per line"),
    out: Path = typer.Option(None, help="Output corpus (JSONL)"),
    limit: int = typer.Option(0, help="Only the first N drugs (0 = all)"),
) -> None:
    """Download drug labels from AEMPS CIMA and chunk them by section."""
    from farmarag.ingest.cima import CimaClient
    from farmarag.ingest.pipeline import read_drug_list, run_ingestion

    s = get_settings()
    out = out or s.corpus_path
    names = read_drug_list(drugs)
    if limit:
        names = names[:limit]
    client = CimaClient(s.cima_base_url, cache_dir=s.cache_dir, delay_s=s.cima_request_delay_s)

    def progress(drug: str, n: int | None, err: str | None) -> None:
        mark = typer.style("✓", fg="green") if n is not None else typer.style("✗", fg="red")
        typer.echo(f"  {mark} {drug:<24} {f'{n} chunks' if n is not None else err}")

    typer.echo(f"Ingesting {len(names)} drugs from CIMA…")
    manifest = run_ingestion(
        names,
        client,
        out,
        max_chars=s.chunk_max_chars,
        overlap_chars=s.chunk_overlap_chars,
        on_progress=progress,
    )
    total = sum(d["chunks"] for d in manifest["drugs"])
    typer.echo(f"Done: {len(manifest['drugs'])} drugs, {total} chunks -> {out}")


@app.command()
def index(
    corpus: Path = typer.Option(None, help="Corpus JSONL (default: settings.corpus_path)"),
    out: Path = typer.Option(None, help="Index directory"),
    embedder: str = typer.Option(None, help="Embedder spec, e.g. 'hashing' or 'fastembed:<model>'"),
) -> None:
    """Build the retrieval index (BM25 + dense embeddings)."""
    from farmarag.ingest.pipeline import read_corpus
    from farmarag.retrieval.embeddings import build_embedder
    from farmarag.retrieval.index import Index

    s = get_settings()
    chunks = read_corpus(corpus or s.corpus_path)
    emb = build_embedder(embedder or s.embedder)
    typer.echo(f"Embedding {len(chunks)} chunks with {emb.name if emb else 'no embedder'}…")
    idx = Index.build(chunks, emb)
    idx.save(out or s.index_dir)
    typer.echo(f"Index saved to {out or s.index_dir} ({idx.meta['build_seconds']} s)")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question in Spanish"),
    top_k: int = typer.Option(None, help="Passages to use"),
    as_json: bool = typer.Option(False, "--json", help="Print the raw JSON answer"),
) -> None:
    """Ask a question from the terminal."""
    from farmarag.pipeline import FarmaRAG

    rag = FarmaRAG.from_settings()
    answer = rag.ask(question, top_k)
    if as_json:
        typer.echo(answer.model_dump_json(indent=2))
        return
    typer.echo()
    typer.echo(typer.style(answer.answer, bold=True))
    typer.echo()
    for c in answer.citations:
        typer.echo(f"  [{c.index}] {c.drug_name} · {c.section} {c.section_title}")
        typer.echo(f"      {c.url}")
    for w in answer.warnings:
        typer.echo(typer.style(f"  ⚠ {w}", fg="yellow"))
    meta = f"generator={answer.generator or '-'} confidence={answer.confidence:.2f}"
    if answer.grounding is not None:
        meta += f" grounding={answer.grounding:.2f}"
    typer.echo(typer.style(f"  {meta} timings={answer.timings_ms}", dim=True))


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Start the API and the web UI (http://127.0.0.1:8000)."""
    import uvicorn

    from farmarag.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


@app.command(name="eval")
def evaluate(
    questions: Path = typer.Option(Path("eval/questions.jsonl")),
    out: Path = typer.Option(Path("eval/results")),
    generation: bool = typer.Option(False, help="Also evaluate end-to-end answers"),
    limit: int = typer.Option(0, help="Limit questions for the generation eval (0 = all)"),
) -> None:
    """Run the retrieval ablation (and optionally the end-to-end answer evaluation)."""
    from farmarag.eval.runner import run_full_evaluation

    summary = run_full_evaluation(
        get_settings(), questions, out, generation=generation, limit=limit
    )
    typer.echo((out / "report.md").read_text(encoding="utf-8"))
    typer.echo(f"\nSaved {out / 'report.md'} and {out / 'results.json'}")
    if summary.get("skipped_questions"):
        typer.echo(f"({summary['skipped_questions']} questions skipped: drug not in index)")


@app.command()
def info() -> None:
    """Show what is in the index."""
    from farmarag.retrieval.index import Index

    s = get_settings()
    idx = Index.load(s.index_dir)
    typer.echo(json.dumps(idx.meta, indent=2))
    typer.echo(f"Drugs ({len(idx.drug_keys)}): {', '.join(idx.drug_keys)}")


if __name__ == "__main__":  # pragma: no cover
    app()

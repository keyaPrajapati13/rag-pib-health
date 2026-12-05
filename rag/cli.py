"""Command-line interface:  python -m rag <command>"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from .config import PROJECT_ROOT, Config


def _rel(path: Path) -> str:
    """Path relative to the project root when possible (custom data dirs may be elsewhere)."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _print_answer(answer, show_context: bool) -> None:
    print("\nAnswer:")
    print(answer.text)
    if answer.llm_error:
        print(f"  [LLM error: {answer.llm_error}]")
    if answer.sources:
        print(f"\nSources used (top {len(answer.sources)} chunks by cosine similarity):")
        for hit in answer.sources:
            chunk = hit.chunk
            print(f"  [{hit.rank}] score={hit.score:.3f}  {chunk.title}  ({chunk.id}, {chunk.word_count} words)")
            if show_context:
                print("      " + chunk.text.replace("\n", "\n      "))
            else:
                snippet = " ".join(chunk.text.split())[:160]
                print(f"      \"{snippet}...\"")
    print()


# ------------------------------------------------------------------ commands
def cmd_ingest(cfg: Config, args) -> int:
    from .ingest import IngestError, run_ingest

    try:
        result = run_ingest(cfg, url=args.url, from_file=args.from_file, allow_fallback=not args.no_fallback)
    except IngestError as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    for note in result.notes:
        print(f"NOTE: {note}")
    print(f"Ingestion method : {result.method}")
    print(f"Words extracted  : {result.words}")
    print(f"Processed text   : {_rel(result.text_path)}")
    return 0


def cmd_chunks(cfg: Config, args) -> int:
    from .chunking import check_chunks, chunk_document

    path = cfg.processed_text_path
    if not path.exists():
        print("No processed text found. Run:  python -m rag ingest", file=sys.stderr)
        return 1
    result = chunk_document(path.read_text(encoding="utf-8"), cfg.chunk_min_words,
                            cfg.chunk_target_words, cfg.chunk_max_words)
    print(f"{len(result.chunks)} chunks (allowed {cfg.chunk_min_words}-{cfg.chunk_max_words} words)\n")
    for chunk in result.chunks:
        print(f"{chunk.id}  {chunk.word_count:>3} words  {chunk.title}")
        if args.show_text:
            print("\n" + chunk.text + "\n" + "-" * 80)
    problems = result.warnings + check_chunks(result.chunks, cfg.chunk_min_words, cfg.chunk_max_words)
    for p in problems:
        print(f"WARNING: {p}")
    return 0


def cmd_index(cfg: Config, args) -> int:
    from .index import IndexNotReadyError, build_and_save_index

    try:
        index, warnings = build_and_save_index(cfg)
    except IndexNotReadyError as exc:
        print(exc, file=sys.stderr)
        return 1
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"Indexed {index.meta['num_chunks']} chunks with {index.meta['embedding_model']} "
          f"(dim={index.meta['dimension']}) -> {_rel(cfg.index_dir)}")
    return 0


def cmd_build(cfg: Config, args) -> int:
    args.url, args.from_file, args.no_fallback = None, None, False
    code = cmd_ingest(cfg, args)
    return code or cmd_index(cfg, args)


def _load_pipeline(cfg: Config, use_llm: bool):
    from .index import IndexNotReadyError
    from .llm import LLMError
    from .pipeline import RAGPipeline

    try:
        return RAGPipeline.from_config(cfg, use_llm=use_llm)
    except (IndexNotReadyError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None


def cmd_ask(cfg: Config, args) -> int:
    pipeline = _load_pipeline(cfg, use_llm=not args.no_llm)
    if pipeline is None:
        return 1
    try:
        answer = pipeline.answer(" ".join(args.question), k=args.top_k)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Question: {answer.question}")
    _print_answer(answer, args.show_context)
    return 0


def cmd_chat(cfg: Config, args) -> int:
    pipeline = _load_pipeline(cfg, use_llm=not args.no_llm)
    if pipeline is None:
        return 1
    print("India's Health Transformation - RAG Q&A (source: PIB backgrounder).")
    print("Type a question and press Enter. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            return 0
        _print_answer(pipeline.answer(question, k=args.top_k), args.show_context)


def cmd_eval(cfg: Config, args) -> int:
    from .evaluate import evaluate_retrieval, summarise

    pipeline = _load_pipeline(cfg, use_llm=False)
    if pipeline is None:
        return 1
    k = args.top_k or cfg.top_k
    rows = evaluate_retrieval(pipeline, Path(args.questions), k)
    for row in rows:
        mark = f"rank {row.rank}" if row.rank else "MISS"
        print(f"{mark:>7}  {row.question}")
    stats = summarise(rows, k)
    print(f"\n{stats['questions']} questions | hit@{k} = {stats[f'hit@{k}']:.0%} | "
          f"hit@1 = {stats['hit@1']:.0%} | MRR = {stats['mrr']:.3f}")
    return 0


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag", description="RAG Q&A over the PIB 'India's Health Transformation' page")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="download the PIB page and convert it to text")
    p.add_argument("--url", help="override the source URL")
    p.add_argument("--from-file", type=Path, help="parse a locally saved copy of the page (.html) instead of downloading")
    p.add_argument("--no-fallback", action="store_true", help="fail instead of using the bundled snapshot")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("chunks", help="show how the document is chunked (no model needed)")
    p.add_argument("--show-text", action="store_true", help="print the full text of every chunk")
    p.set_defaults(func=cmd_chunks)

    p = sub.add_parser("index", help="chunk the text, compute embeddings, save the index")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("build", help="ingest + index in one step")
    p.set_defaults(func=cmd_build)

    for name, func, helptext in (("ask", cmd_ask, "ask one question"), ("chat", cmd_chat, "interactive question loop")):
        p = sub.add_parser(name, help=helptext)
        if name == "ask":
            p.add_argument("question", nargs="+", help="the question (quotes optional)")
        p.add_argument("--top-k", type=int, default=None, help="number of chunks to retrieve")
        p.add_argument("--show-context", action="store_true", help="print full text of the retrieved chunks")
        p.add_argument("--no-llm", action="store_true", help="retrieval only, skip answer generation")
        p.set_defaults(func=func)

    p = sub.add_parser("eval", help="measure retrieval quality on eval/questions.json")
    p.add_argument("--questions", default=str(PROJECT_ROOT / "eval" / "questions.json"))
    p.add_argument("--top-k", type=int, default=None)
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: avoid UnicodeEncodeError
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    try:
        cfg = Config.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "top_k", None) is not None and args.top_k < 1:
        print("--top-k must be >= 1", file=sys.stderr)
        return 2
    return args.func(cfg, args)

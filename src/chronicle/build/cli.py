"""CLI entrypoint for Chronicle v0.5: 64 sources, v2 FineWeb/Dolma pipeline, 10B/50B recipes & benchmarks."""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .audit import audit_built_archive
from .connectors import (
    CONNECTOR_REGISTRY,
    REAL_CONNECTORS,
    generate_demo_corpus,
    get_connector,
    write_raw_jsonl,
)
from .eval_suite import build_temporal_eval_pack
from .export import export_binary_shards, export_hf_dataset_card, export_jsonl_zst
from .quality_scorer import train_causal_classifier_from_base_era
from .tokenizer import CausalBPETokenizer
from .index import TimeGatedIndex
from .pipeline import build_causal_archive, load_year_split
from .recipes import load_recipe, run_recipe as execute_recipe
from .schema import ANCHOR_END, BASE_ERA_END, BASE_ERA_START, parse_token_budget

app = typer.Typer(help="Chronicle: High-Throughput Open-Source 1980-2026 internet archive")
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"chronicle {__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show installed Chronicle version and exit.",
    ),
) -> None:
    """Chronicle CLI."""


@app.command()
def list_connectors() -> None:
    """Display all registered connectors, throughput tiers, precision, auth requirements, and 1980-2026 coverage."""
    table = Table(title=f"Chronicle Connectors ({len(CONNECTOR_REGISTRY)} total, 1980–2026)")
    table.add_column("Connector", style="bold cyan")
    table.add_column("Tier", justify="center")
    table.add_column("Precision", justify="center")
    table.add_column("Years", justify="center")
    table.add_column("Domain", style="magenta")
    table.add_column("Auth", justify="center")
    table.add_column("Description")

    for name, cls in CONNECTOR_REGISTRY.items():
        tier_style = {"bulk": "[bold green]bulk[/bold green]", "stream": "[yellow]stream[/yellow]"}.get(
            cls.throughput_tier, "api"
        )
        prec_style = {
            "second": "[bold green]second[/bold green]",
            "minute": "[green]minute[/green]",
            "day": "[cyan]day[/cyan]",
        }.get(cls.native_precision, cls.native_precision)
        auth = f"[yellow]{cls.requires_api_key}[/yellow]" if cls.requires_api_key else "[green]free[/green]"
        table.add_row(
            name,
            tier_style,
            prec_style,
            f"{cls.start_year}–{cls.end_year}",
            cls.domain.value,
            auth,
            cls.description,
        )
    console.print(table)


@app.command()
def harvest(
    connectors: str = typer.Option(
        "all",
        help="Comma-separated connector names, 'all' (all zero-auth real sources), or 'bulk' (high-throughput sources)",
    ),
    out: Path = typer.Option(Path("./data"), help="Output data directory"),
    start_year: int = typer.Option(BASE_ERA_START, help="Start year (1980-2026)"),
    end_year: int = typer.Option(ANCHOR_END, help="End year (1980-2026)"),
    per_year: int = typer.Option(10, help="Max documents per connector per year"),
    max_tokens_per_year: int | None = typer.Option(None, help="Optional token cap per connector per year"),
    workers: int = typer.Option(6, min=1, max=16, help="Concurrent connector workers"),
    resume: bool = typer.Option(True, help="Skip (connector, year) slices already checkpointed"),
) -> None:
    """Harvest real historical internet data concurrently into zstd year-partitioned raw shards."""
    sel = connectors.strip().lower()
    if sel == "all":
        names = REAL_CONNECTORS
    elif sel == "bulk":
        names = [n for n in REAL_CONNECTORS if CONNECTOR_REGISTRY[n].throughput_tier in ("bulk", "stream")]
    else:
        names = [c.strip() for c in connectors.split(",") if c.strip()]

    def _run_one(name: str) -> tuple[str, int, int, str | None]:
        conn = get_connector(name)
        try:
            docs, toks = conn.harvest(
                out_dir=out,
                start_year=start_year,
                end_year=end_year,
                per_year=per_year,
                max_tokens_per_year=max_tokens_per_year,
                resume=resume,
            )
            return name, docs, toks, None
        except Exception as e:
            return name, 0, 0, str(e)

    console.print(
        f"[cyan]Harvesting {len(names)} connectors ({start_year}–{end_year}, "
        f"per_year={per_year}, workers={workers})...[/cyan]"
    )
    total_docs, total_toks = 0, 0
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(names)))) as pool:
        futures = {pool.submit(_run_one, name): name for name in names}
        for fut in as_completed(futures):
            name, docs, toks, err = fut.result()
            if err is None:
                total_docs += docs
                total_toks += toks
                console.print(f"  [green]✓ {name:18s}: {docs:6,d} docs ({toks:10,d} tokens)[/green]")
            else:
                console.print(f"  [red]✗ {name:18s}: {err}[/red]")

    console.print(
        f"[bold green]Harvest complete: {total_docs:,} docs ({total_toks:,} tokens) -> {out}/raw/[/bold green]"
    )


@app.command()
def run_recipe(
    recipe_path: Path = typer.Argument(..., help="Path to YAML recipe (e.g. recipes/speedrun_10b.yaml)"),
    out: Path = typer.Option(Path("./data_recipe"), help="Output data directory"),
    resume: bool = typer.Option(True, help="Resume from checkpoints"),
    build_after: bool = typer.Option(True, help="Run causal build & FTS5 index after harvesting"),
) -> None:
    """Execute a declarative YAML recipe (10B, 50B, or custom) end-to-end."""
    recipe = load_recipe(recipe_path)
    console.print(
        f"[bold cyan]Running recipe '{recipe.name}'[/bold cyan] "
        f"(budget={recipe.total_token_budget}, {len(recipe.sources)} sources, workers={recipe.workers})"
    )
    res = execute_recipe(recipe, out_dir=out, resume=resume, build_after=build_after)
    for name, info in sorted(res["sources"].items()):
        if info["error"]:
            console.print(f"  [red]✗ {name:18s}: {info['error']}[/red]")
        else:
            console.print(f"  [green]✓ {name:18s}: {info['docs']:6,d} docs ({info['tokens']:10,d} tokens)[/green]")
    if res["build_stats"] is not None:
        st = res["build_stats"]
        console.print(
            f"[bold green]Recipe built:[/bold green] {st.kept_docs:,} kept / {st.total_input_docs:,} raw "
            f"({st.total_tokens:,} tokens across {len(st.per_year)} years, {st.elapsed_sec:.2f}s). "
            f"Indexed {res['indexed_docs']:,} docs."
        )


@app.command()
def ingest_demo(
    out: Path = typer.Option(Path("./data"), help="Output data directory"),
    docs_per_year: int = typer.Option(12, help="Documents per year (1980-2026)"),
) -> None:
    """Generate a deterministic 1980-2026 local corpus for offline testing."""
    raw_file = out / "raw" / "demo_1980_2026.jsonl"
    if raw_file.exists():
        raw_file.unlink()
    count = write_raw_jsonl(generate_demo_corpus(docs_per_year=docs_per_year), raw_file, compress=False)
    console.print(f"[green]Ingested {count} demo documents (1980-2026) -> {raw_file}[/green]")


@app.command()
def build(
    data_dir: Path = typer.Option(Path("./data"), help="Data directory"),
    budget: str = typer.Option("10b", help="Token budget preset ('mini', '1b', '10b', '50b') or number"),
    quality_preset: str = typer.Option("high", help="Data cleanliness & quality tier: 'standard', 'high' (FineWeb-Edu/DCLM), or 'strict'"),
    min_quality: float | None = typer.Option(None, help="Override minimum composite quality score in [0, 1]"),
    min_edu: float | None = typer.Option(None, help="Override minimum educational/information-density score in [0, 1]"),
    causal_scorer: Path | None = typer.Option(None, help="Optional path to Base-Era CausalQualityClassifier JSON"),
    eval_ratio: float = typer.Option(0.15, help="Fraction of docs per year held out for eval"),
    near_dedup: bool = typer.Option(True, help="Enable vectorized chronological 16x4 MinHash LSH near-dedup"),
    paragraph_dedup: bool = typer.Option(True, help="Enable Dolma-style cross-document recurring paragraph boilerplate stripping"),
    leakage_filter: bool = typer.Option(True, help="Enable temporal leakage & anachronism filter"),
    quality_filter: bool = typer.Option(True, help="Enable FineWeb/Gopher/C4/zlib quality heuristics"),
    require_english: bool | None = typer.Option(None, help="Override English-only filter (defaults from --quality-preset)"),
    redact_pii: bool = typer.Option(False, help="Redact email, SSN, and phone PII"),
    domain_balance: bool = typer.Option(True, help="Enforce balanced per-year domain mixing caps"),
) -> None:
    """Run O(single-year) streaming causal build v3: deep cleaner, FineWeb/Gopher/Edu gates, multi-layer dedup & FTS5."""
    max_tokens = parse_token_budget(budget)
    stats = build_causal_archive(
        data_dir=data_dir,
        max_tokens=max_tokens,
        eval_ratio=eval_ratio,
        enable_near_dedup=near_dedup,
        enable_paragraph_dedup=paragraph_dedup,
        enable_leakage_filter=leakage_filter,
        enable_quality_filter=quality_filter,
        quality_preset=quality_preset,
        min_quality_score=min_quality,
        min_edu_score=min_edu,
        require_english=require_english,
        causal_scorer_path=causal_scorer,
        redact_pii=redact_pii,
        enable_domain_balance=domain_balance,
    )
    indexed = TimeGatedIndex(data_dir / "index.sqlite").build_from_shards(data_dir)
    console.print(
        f"[green]Built causal archive ({stats.elapsed_sec:.2f}s, preset={quality_preset}):[/green] {stats.kept_docs:,} kept / "
        f"{stats.total_input_docs:,} raw (leakage={stats.leakage_dropped_docs}, "
        f"quality={stats.quality_dropped_docs}, url_dedup={stats.url_dedup_dropped_docs}, "
        f"exact_dedup={stats.exact_dedup_dropped_docs}, near_dedup={stats.near_dedup_dropped_docs}, "
        f"stripped_paras={stats.stripped_boilerplate_paragraphs}, budget={stats.budget_dropped_docs}). "
        f"{stats.total_tokens:,} tokens across {len(stats.per_year)} years. Indexed {indexed:,} docs."
    )


@app.command()
def train_scorer(
    data_dir: Path = typer.Option(Path("./data"), help="Built archive directory containing Base-Era (1980-2000) shards"),
    out: Path | None = typer.Option(None, help="Output JSON path (default: data_dir/causal_scorer.json)"),
    base_era_end: int = typer.Option(BASE_ERA_END, help="Causal cutoff year (must be <= 2000)"),
) -> None:
    """Train a strictly causal Base-Era-Only (1980-2000) DCLM-style quality classifier (zero future leakage)."""
    base_docs = []
    for y in range(BASE_ERA_START, base_era_end + 1):
        base_docs.extend(load_year_split(data_dir, y, "train"))
    if not base_docs:
        console.print(f"[red]No Base-Era (1980-{base_era_end}) train shards found in {data_dir}.[/red]")
        raise typer.Exit(code=1)
    clf = train_causal_classifier_from_base_era(base_docs, base_era_end=base_era_end)
    target = out or (data_dir / "causal_scorer.json")
    clf.save(target)
    console.print(
        f"[green]Trained strictly causal Base-Era quality classifier:[/green] "
        f"{len(base_docs):,} docs (years={clf.trained_years[0]}–{clf.trained_years[-1]}) -> {target}"
    )


@app.command()
def audit(
    data_dir: Path = typer.Option(Path("./data"), help="Built archive directory to audit"),
    sample_worst: int = typer.Option(5, help="Number of lowest-scoring kept samples to inspect"),
) -> None:
    """Run a full cleanliness, quality-distribution & zero-contamination canary audit on a built archive."""
    rep = audit_built_archive(data_dir, sample_worst=sample_worst)
    status_str = "[bold green]PASS (0 violations)[/bold green]" if rep["passed_canary"] else f"[bold red]FAIL ({rep['violations']})[/bold red]"
    console.print(f"[bold cyan]Chronicle Data Quality & Contamination Audit[/bold cyan] — Canary: {status_str}")
    console.print(f"Total Docs: {rep['total_docs']:,} | Total Tokens: {rep['total_tokens']:,}")

    q_table = Table(title="Quality, Educational Density & Entropy Distribution")
    q_table.add_column("Metric", style="bold")
    for col in ("mean", "p10", "p25", "p50", "p75", "p90"):
        q_table.add_column(col, justify="right")
    for label, key in (
        ("Composite Quality", "quality_quantiles"),
        ("Educational Density", "edu_quantiles"),
        ("Zlib Compression", "compression_quantiles"),
    ):
        q = rep[key]
        q_table.add_row(label, *(f"{q[c]:.3f}" for c in ("mean", "p10", "p25", "p50", "p75", "p90")))
    console.print(q_table)

    if rep["lowest_kept_samples"]:
        s_table = Table(title=f"Bottom-{len(rep['lowest_kept_samples'])} Kept Docs (Floor Cleanliness Inspection)")
        s_table.add_column("Score", justify="right", style="yellow")
        s_table.add_column("Year", justify="center")
        s_table.add_column("Source")
        s_table.add_column("Title & Snippet")
        for item in rep["lowest_kept_samples"]:
            s_table.add_row(
                f"{item['quality_score']:.3f}",
                str(item["year"]),
                item["source"],
                f"[bold]{item['title']}[/bold] — {item['snippet'][:110]}",
            )
        console.print(s_table)


@app.command()
def train_tokenizer(
    data_dir: Path = typer.Option(Path("./data"), help="Built archive directory"),
    out: Path | None = typer.Option(None, help="Output JSON path (default: data_dir/causal_bpe.json)"),
    vocab_size: int = typer.Option(1024, min=257, max=32768, help="Target causal BPE vocab size"),
    base_era_end: int = typer.Option(BASE_ERA_END, help="Causal cutoff year (must be <= 2000)"),
    max_chars: int = typer.Option(2_000_000, help="Max Base Era chars sampled for BPE training"),
) -> None:
    """Train a strictly causal Base-Era-Only (1980-2000) byte-level BPE tokenizer (zero future vocab leakage)."""
    tok = CausalBPETokenizer.train_from_base_era(
        data_dir=data_dir,
        vocab_size=vocab_size,
        base_era_end=base_era_end,
        max_chars=max_chars,
    )
    target = out or (data_dir / "causal_bpe.json")
    tok.save(target)
    console.print(
        f"[green]Trained strictly causal Base-Era BPE tokenizer:[/green] "
        f"vocab={tok.vocab_size} ({len(tok.merges)} merges, years={tok.trained_years[0]}–{tok.trained_years[-1]}) -> {target}"
    )


@app.command()
def export(
    data_dir: Path = typer.Option(Path("./data"), help="Built archive directory"),
    fmt: str = typer.Option("bin", help="Export format: 'bin' (nanoGPT uint16), 'jsonl' (.jsonl.zst), 'hf-card', or 'eval-pack'"),
    out: Path | None = typer.Option(None, help="Output directory/file (defaults inside data_dir/exports/)"),
    tokenizer: str = typer.Option("byte", help="Tokenizer for 'bin': 'byte', 'gpt2', or path to causal_bpe.json"),
) -> None:
    """Export built archive to nanoGPT binary token shards, JSONL.zst, or a Hugging Face Dataset Card."""
    f = fmt.strip().lower()
    if f == "bin":
        tag = tokenizer if tokenizer in ("byte", "gpt2") else Path(tokenizer).stem
        target = out or (data_dir / "exports" / f"bin_{tag}")
        res = export_binary_shards(data_dir, target, tokenizer=tokenizer)
        console.print(
            f"[green]Exported {res['files']} binary shards ({res['tokens']:,} tokens, "
            f"{res['utf8_bytes']:,} UTF-8 bytes, vocab={res['vocab_size']}) -> {target}[/green]"
        )
    elif f == "jsonl":
        target = out or (data_dir / "exports" / "jsonl")
        res = export_jsonl_zst(data_dir, target)
        console.print(f"[green]Exported {res['files']} zstd JSONL files ({res['docs']:,} docs) -> {target}[/green]")
    elif f == "hf-card":
        card_path = export_hf_dataset_card(data_dir, out)
        console.print(f"[green]Generated Hugging Face Dataset Card -> {card_path}[/green]")
    elif f == "eval-pack":
        res = build_temporal_eval_pack(data_dir, out)
        console.print(f"[green]Generated Temporal Eval Pack: {res['items']} items across {res['years']} years -> {res['path']}[/green]")
    else:
        console.print(f"[red]Unknown format '{fmt}'. Choose from: bin, jsonl, hf-card, eval-pack.[/red]")
        raise typer.Exit(code=1)


@app.command()
def inspect(
    data_dir: Path = typer.Option(Path("./data"), help="Data directory"),
) -> None:
    """Inspect archive statistics, quality scores, hygiene audit, repost lag & yearly topic clusters."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        console.print(f"[red]No manifest.json found in {data_dir}. Run `chronicle build` first.[/red]")
        raise typer.Exit(code=1)

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = Table(
        title=f"Chronicle Archive Audit ({m['total_tokens']:,} tokens, {m['kept_docs']:,} docs)"
    )
    table.add_column("Year", style="bold cyan", justify="center")
    table.add_column("Docs (Tr/Ev)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Qual", justify="right")
    table.add_column("Domains")
    table.add_column("Top Topic Clusters")

    for y_str, info in sorted(m.get("per_year", {}).items()):
        doms = ", ".join(f"{k}:{v}" for k, v in sorted(info.get("domains", {}).items()))
        clusters = ", ".join(f"{k} ({v})" for k, v in list(info.get("topic_clusters", {}).items())[:3])
        table.add_row(
            y_str,
            f"{info['total_docs']} ({info['train_docs']}/{info['eval_docs']})",
            f"{info['tokens']:,}",
            f"{info.get('avg_quality_score', 1.0):.2f}",
            doms,
            clusters,
        )
    console.print(table)
    if m.get("drop_reasons"):
        console.print("[yellow]Hygiene & Dedup Drop Breakdown:[/yellow]", m["drop_reasons"])
    if m.get("repost_lag_years"):
        console.print("[cyan]Cross-Year Repost Lag (years):[/cyan]", m["repost_lag_years"])


@app.command()
def bench(
    docs_per_year: int = typer.Option(200, help="Synthetic docs per year across 1980-2026 (200 * 47 = 9,400 docs)"),
) -> None:
    """Benchmark end-to-end processing throughput (hygiene + vectorized MinHash LSH + clustering + Parquet)."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        t_gen0 = time.monotonic()
        total_raw = 0
        for year in range(BASE_ERA_START, ANCHOR_END + 1):
            raw_path = td / "raw" / f"year={year}" / "bench.jsonl.zst"
            total_raw += write_raw_jsonl(
                generate_demo_corpus(start_year=year, end_year=year, docs_per_year=docs_per_year),
                raw_path,
                compress=True,
            )
        gen_sec = time.monotonic() - t_gen0

        stats = build_causal_archive(td, enable_near_dedup=True, redact_pii=True)
        t_idx0 = time.monotonic()
        indexed = TimeGatedIndex(td / "index.sqlite").build_from_shards(td)
        idx_sec = time.monotonic() - t_idx0

        docs_per_sec = stats.total_input_docs / max(stats.elapsed_sec, 1e-6)
        toks_per_sec = stats.total_tokens / max(stats.elapsed_sec, 1e-6)

        table = Table(title="Chronicle Engine Throughput Benchmark")
        table.add_column("Stage", style="bold")
        table.add_column("Metric", justify="right")
        table.add_row("Raw Zstd Staging", f"{total_raw:,} docs in {gen_sec:.2f}s ({total_raw/max(gen_sec,1e-6):,.0f} docs/s)")
        table.add_row("Causal Pipeline (Hygiene+PII+MinHash+Cluster+Parquet)", f"{stats.elapsed_sec:.2f}s ({docs_per_sec:,.0f} docs/s | {toks_per_sec:,.0f} tok/s)")
        table.add_row("SQLite FTS5 Indexing", f"{indexed:,} docs in {idx_sec:.2f}s ({indexed/max(idx_sec,1e-6):,.0f} docs/s)")
        console.print(table)


try:  # watch / serve / demo-speedrun belong to the pre-1.0 snapshot server and are not in the public release
    from . import legacy_commands  # noqa: F401
except ImportError:
    pass

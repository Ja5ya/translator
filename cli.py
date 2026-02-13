"""CLI: translate and report. No raw note text printed to console."""

from pathlib import Path

import click

from translator.config import load_config
from translator.pipeline import process_folder, print_summary


def _default_input() -> Path:
    return Path(__file__).parent / "input"


def _default_output() -> Path:
    return Path(__file__).parent / "output"


@click.group()
def main() -> None:
    """Romanian → English translation pipeline for psychiatry clinical notes."""
    pass


@main.command()
@click.option(
    "--input-dir",
    "input_dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help="Folder of UTF-8 .txt files (Romanian notes).",
)
@click.option(
    "--output-dir",
    "output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output folder for EN, RO back-translation, and JSON reports.",
)
@click.option(
    "--model",
    type=click.Choice(["nllb"], case_sensitive=False),
    default="nllb",
    help="Translation model (nllb; more can be added).",
)
@click.option(
    "--backtranslate/--no-backtranslate",
    default=True,
    help="Whether to run EN→RO back-translation for validation.",
)
@click.option(
    "--batch-size",
    type=int,
    default=8,
    help="Batch size for inference.",
)
def translate(
    input_dir: Path | None,
    output_dir: Path | None,
    model: str,
    backtranslate: bool,
    batch_size: int,
) -> None:
    """Translate RO→EN and optionally EN→RO; write outputs and JSON reports."""
    base = Path(__file__).parent
    input_dir = input_dir or _default_input()
    output_dir = output_dir or _default_output()
    config_path = base / "config.yaml"

    summary = process_folder(
        input_dir,
        output_dir,
        model_key=model,
        backtranslate=backtranslate,
        batch_size=batch_size,
        config_path=config_path,
    )
    print(f"Output written to: {output_dir}")
    print_summary(summary)


@main.command()
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help="Folder containing .report.json files (e.g. from translate).",
)
@click.option(
    "--top",
    type=int,
    default=50,
    help="Number of most divergent files to list (by chrF or flags).",
)
def report(output_dir: Path | None, top: int) -> None:
    """Aggregate summary stats and list top N most divergent files."""
    output_dir = output_dir or _default_output()
    if not output_dir.exists():
        click.echo(f"Output dir does not exist: {output_dir}")
        return

    import json
    reports = []
    for p in sorted(output_dir.glob("*.report.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["_path"] = str(p.name)
            reports.append(data)
        except Exception:
            continue

    if not reports:
        click.echo("No .report.json files found.")
        return

    n = len(reports)
    chrf_sum = sum(r.get("chrf", 0) for r in reports)
    flag_counts: dict[str, int] = {}
    for r in reports:
        for f in r.get("flags", []):
            flag_counts[f] = flag_counts.get(f, 0) + 1

    click.echo(f"Files: {n}")
    click.echo(f"Mean chrF (round-trip): {chrf_sum / n:.4f}")
    click.echo("Flags:", flag_counts)

    # Most divergent: most flags first, then lowest chrF
    with_flags = [(r.get("chrf", 0), len(r.get("flags", [])), r.get("file", r.get("_path", ""))) for r in reports]
    with_flags.sort(key=lambda x: (-x[1], x[0]))
    click.echo(f"\nTop {top} most divergent (lowest chrF, then most flags):")
    for chrf, nflags, name in with_flags[:top]:
        click.echo(f"  {name}  chrf={chrf:.4f}  flags={nflags}")


if __name__ == "__main__":
    main()

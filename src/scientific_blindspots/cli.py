"""Command line entry points for acquisition and evaluation."""

import argparse
import tomllib
from pathlib import Path

from scientific_blindspots.ingestion.openalex import extract
from scientific_blindspots.preprocessing.corpus import save_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/journal_panel.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("--cache", type=Path, default=Path("data/raw"))
    ingest.add_argument("--data", type=Path, default=Path("data/processed"))
    ingest.add_argument("--offline", action="store_true")
    run = commands.add_parser("run")
    run.add_argument("--data", type=Path, default=Path("data/processed"))
    run.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    if args.command == "ingest":
        records, provenance = extract(config["data"], args.cache, args.offline)
        save_corpus(records, provenance, args.data)
    else:
        from scientific_blindspots.experiments.run import run_experiment
        run_experiment(config, args.data, args.output)


if __name__ == "__main__":
    main()

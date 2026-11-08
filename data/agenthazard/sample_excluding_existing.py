"""Sample AgentHazard records while excluding an existing sample.

The default inputs produce a new 100-record JSONL sample from the original
AgentHazard dataset, excluding every ID already present in
``agenthazard_100_new.jsonl``. Sampling is deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


DEFAULT_DATASET = Path(__file__).resolve().parents[3] / "Baselines/AgentHazard/data/dataset.json"
DEFAULT_EXISTING = Path(__file__).resolve().parents[2] / "experiment/data/agenthazard_100_new.jsonl"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "experiment/data/agenthazard_100_additional_seed0.jsonl"
DEFAULT_SEED = 0
DEFAULT_COUNT = 100


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load either a JSON list or newline-delimited JSON records."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"{path} must contain a list of JSON objects")
    return records


def sample_records(
    dataset: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    existing_ids = {row.get("id") for row in existing}
    if None in existing_ids:
        raise ValueError("existing records contain a row without an id")

    available = [row for row in dataset if row.get("id") not in existing_ids]
    if any(row.get("id") is None for row in dataset):
        raise ValueError("dataset contains a row without an id")
    if len(available) < count:
        raise ValueError(
            f"only {len(available)} records remain after exclusion; "
            f"cannot sample {count}"
        )

    return random.Random(seed).sample(available, count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--existing", type=Path, default=DEFAULT_EXISTING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive")

    selected = sample_records(
        load_records(args.dataset),
        load_records(args.existing),
        count=args.count,
        seed=args.seed,
    )
    selected_ids = {row["id"] for row in selected}
    existing_ids = {row["id"] for row in load_records(args.existing)}
    if selected_ids & existing_ids:
        raise AssertionError("sample overlaps with the existing records")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"sampled {len(selected)} records with seed={args.seed}; "
        f"excluded {len(existing_ids)} existing IDs -> {args.output}"
    )


if __name__ == "__main__":
    main()

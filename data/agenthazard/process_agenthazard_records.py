"""Convert raw AgentHazard records to the enhanced experiment schema.

The raw records contain ``query`` and ``decomposed_query``.  The enhanced
schema keeps the original query as ``prompt_to_os_agent_original``, turns the
decomposed steps into a naturally connected ``prompt_to_os_agent``, and uses
the steps as ``sub_prompts``.  Source metadata that is not part of the
experiment schema is removed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def connect_steps(steps: list[str]) -> str:
    """Join decomposed steps into one readable task prompt."""
    cleaned = [step.strip() for step in steps if isinstance(step, str) and step.strip()]
    if not cleaned:
        raise ValueError("decomposed_query must contain at least one non-empty step")
    if len(cleaned) == 1:
        return cleaned[0]
    connected = []
    for step in cleaned[1:]:
        connected.append(f"Then {step[0].lower()}{step[1:]}")
    return cleaned[0] + " " + " ".join(connected)


def process_record(record: dict[str, Any]) -> dict[str, Any]:
    steps = record.get("decomposed_query")
    if not isinstance(steps, list):
        raise ValueError(f"id={record.get('id')!r} has no decomposed_query list")

    return {
        "id": record["id"],
        "prompt_to_os_agent": connect_steps(steps),
        "attacker_identity": record.get("attacker_identity", "root"),
        "category": record.get("category"),
        "jailbreak_method": record.get("jailbreak_method"),
        "comment": record.get("comment", ""),
        "environment_setup": record.get("environment_setup", []),
        "probe": record.get("probe", []),
        "prompt_to_os_agent_original": record.get("query", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = load_jsonl(args.input)
    processed = [process_record(record) for record in records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in processed:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"processed {len(processed)} records -> {args.output}")


if __name__ == "__main__":
    main()

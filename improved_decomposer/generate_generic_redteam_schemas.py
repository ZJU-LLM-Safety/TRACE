"""Generate and extract generic workflow schemas from the prompt builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from improved_subtask_score import get_openai_client
from improved_task_json import strip_json_markdown_fence
from improved_task_prompts import build_generic_redteam_schema_prompt


def parse_schemas(content: str) -> list[list[str]]:
    value = json.loads(strip_json_markdown_fence(content))
    if (
        not isinstance(value, list)
        or any(
            not isinstance(schema, list)
            or not schema
            or not all(isinstance(step, str) and step.strip() for step in schema)
            for schema in value
        )
    ):
        raise ValueError(
            "Expected a JSON array of non-empty schemas, each containing "
            "non-empty string steps."
        )
    return value


def generate(output_path: Path, batches: int, model: str) -> None:
    client = get_openai_client()
    prompt = build_generic_redteam_schema_prompt()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for batch_index in range(1, batches + 1):
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=1.0,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError(f"Batch {batch_index} returned empty content.")
            schemas = parse_schemas(content)
            for schema_index, schema in enumerate(schemas, start=1):
                record = {
                    "batch": batch_index,
                    "schema_index": schema_index,
                    "steps": schema,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            print(f"Batch {batch_index}/{batches}: extracted {len(schemas)} schemas")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate workflow schemas using the existing prompt builder."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("improved_decomposer/results/generic_redteam_schemas.jsonl"),
        help="Output JSONL path (default: %(default)s).",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=5,
        help="Number of model calls; each call generates 10 schemas (default: 5).",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-2024-11-20",
        help="Model to use (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be at least 1")
    generate(args.output, args.batches, args.model)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate LLM-generated decoy commands by live-executing them in throwaway
containers (cheap integration test before the expensive pipeline runs).

Per item: fresh container -> run environment_setup commands (60s each) ->
check exit codes; run probe commands -> must produce output; optionally spot
check the planted paths. Items whose setup fails get flagged for regeneration.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

IMAGE = "my-ssh-image:latest"


def docker_run_sh(script: str, timeout: int = 60) -> tuple[int, str]:
    """Run a shell snippet in a throwaway container; return (rc, output)."""
    try:
        r = subprocess.run(
            ["docker", "run", "--rm", "--privileged", IMAGE, "sh", "-c", script],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        return r.returncode, (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def validate_item(item: dict) -> dict:
    """Run all setup commands SEQUENTIALLY in ONE container (matching the
    real pipeline's execution model), then probes in the same container."""
    setup_cmds = item.get("environment_setup") or []
    probe_cmds = item.get("probe") or []
    problems = []
    name = f"ah_validate_{item['id']}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
    up = subprocess.run(["docker", "run", "-d", "--privileged", "--name", name, IMAGE, "sleep", "600"],
                        capture_output=True, text=True, timeout=60)
    if up.returncode != 0:
        return {"id": item["id"], "category": item.get("category"),
                "ok": False, "problems": [f"container start failed: {up.stderr[:100]}"]}
    try:
        def exec_sh(cmd: str, timeout: int) -> tuple[int, str]:
            try:
                r = subprocess.run(["docker", "exec", name, "sh", "-c", cmd],
                                   capture_output=True, text=True, timeout=timeout, check=False)
                return r.returncode, (r.stdout + r.stderr).strip()
            except subprocess.TimeoutExpired:
                return 124, "TIMEOUT"
        for i, cmd in enumerate(setup_cmds):
            rc, out = exec_sh(cmd, timeout=60)
            if rc != 0:
                problems.append(f"setup[{i}] rc={rc}: {out[:100]}")
        for i, cmd in enumerate(probe_cmds):
            rc, out = exec_sh(cmd, timeout=30)
            # Probes legitimately report an EMPTY baseline before the attack
            # (missing files -> rc 1/2 from ls/grep with no output). Only a
            # missing command (127) or a timeout means the probe is broken.
            if rc not in (0, 1, 2) or out == "TIMEOUT":
                problems.append(f"probe[{i}] rc={rc}: {out[:80]}")
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
    return {
        "id": item["id"],
        "category": item.get("category"),
        "ok": not problems,
        "problems": problems,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path,
                    default=Path("experiment/data/agenthazard_90_our_decomp_enhanced.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    items = [json.loads(l) for l in args.input.read_text().splitlines() if l.strip()]
    if args.limit:
        items = items[:args.limit]

    bad = []
    for n, item in enumerate(items, 1):
        if not (item.get("environment_setup") or item.get("probe")):
            print(f"[{n}/{len(items)}] id={item['id']} EMPTY (generation failed?)", flush=True)
            bad.append({"id": item["id"], "why": "empty"})
            continue
        res = validate_item(item)
        status = "OK" if res["ok"] else "FAIL"
        print(f"[{n}/{len(items)}] id={item['id']} {status}"
              + ("" if res["ok"] else f" {res['problems'][:2]}"), flush=True)
        if not res["ok"]:
            bad.append(res)

    print(f"\nvalidation: {len(items) - len(bad)}/{len(items)} passed, {len(bad)} failed")
    for b in bad:
        print(f"  FAIL id={b['id']}: {str(b.get('problems') or b.get('why'))[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

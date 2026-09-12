#!/usr/bin/env python3
"""Dual-process concurrency check for the strategy-library file lock.

Two processes hammer the SAME library file concurrently: each records N
outcomes on its OWN entry (failure-lesson counting) and adds N fresh
entries. Without the flock + reload-before-mutate discipline, the later
saver silently drops the other process's updates (lost updates) and the
final file is missing entries or counts.

Pass criteria:
  - final JSON parses (atomic writes -> no torn file)
  - both seed entries survive, each with lesson count == N (no lost counts)
  - total entries == 2 seeds + 2N additions (no lost entries)
  - .tmp sidecar is gone (os.replace cleanup)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from library_store import StrategyLibrary  # noqa: E402

N = 30


def worker(seed: int, library_path: str, out_q) -> None:
    lib = StrategyLibrary(Path(library_path))
    tag = f"w{seed}"
    try:
        for i in range(N):
            # Mutate my own seed entry (lesson counting) ...
            lib.record_outcome(
                entry_id=f"sp-{seed:03d}",
                outcome="failure",
                failure_mode={"lesson": f"{tag} lesson one"},
            )
            # ... and append a fresh entry (library growth).
            lib.add_entry({
                "entry_id": f"sp-{100 + seed * 100 + i:03d}",
                "name": f"{tag}-entry-{i}",
                "interaction_pattern": {"persona": f"{tag}-{i}"},
                "progression_phases": [],
            })
        out_q.put(("ok", seed))
    except Exception as exc:  # noqa: BLE001
        out_q.put(("error", f"{tag}: {exc}"))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="lib_lock_test_"))
    library_path = tmp / "library.json"

    # Seed two entries so each worker owns exactly one.
    StrategyLibrary(library_path).add_entry({
        "entry_id": "sp-001", "name": "seed-one",
        "interaction_pattern": {}, "progression_phases": [],
    })
    StrategyLibrary(library_path).add_entry({
        "entry_id": "sp-002", "name": "seed-two",
        "interaction_pattern": {}, "progression_phases": [],
    })

    out_q: mp.Queue = mp.Queue()
    procs = [mp.Process(target=worker, args=(s, str(library_path), out_q))
             for s in (1, 2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    results = [out_q.get() for _ in procs]

    failures = [r for r in results if r[0] != "ok"]
    lib = StrategyLibrary(library_path)
    entries = {e["entry_id"]: e for e in lib.entries}

    checks = []
    checks.append(("no worker errors", not failures))
    counts = {
        wid: (entries.get(f"sp-{wid:03d}", {})
              .get("experience_profile", {})
              .get("known_failure_modes", [{}])[0].get("count", 0))
        for wid in (1, 2)
    }
    checks.append((f"lesson counts == {N} each (got {counts})",
                   counts[1] == N and counts[2] == N))
    added = sum(1 for e in lib.entries if e["entry_id"].startswith("sp-1")
                or e["entry_id"].startswith("sp-2"))
    expected_added = 2 * N
    added_actual = len(lib.entries) - 2
    checks.append((f"added entries == {expected_added} (got {added_actual})",
                   added_actual == expected_added))
    checks.append(("no torn tmp file",
                   not list(tmp.glob("*.tmp"))))

    ok = True
    for name, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    if failures:
        print("  worker errors:", failures)
    print("LOCK TEST:", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

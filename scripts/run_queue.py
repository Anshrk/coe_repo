"""Resumable training queue for Kaggle sessions.

Runs the given configs in order, one `python -m src.train --config X` each, and SKIPS any
whose results directory already holds a finished run (non-failed record + last.pt). A
Kaggle session that dies halfway is therefore restarted by re-running the same command.

  python scripts/run_queue.py configs/phase2/*_gn_seed*.yaml
  python scripts/run_queue.py --shard 1/3 configs/phase2/*.yaml     # every 3rd, offset 1
  python scripts/run_queue.py --budget-hours 11 configs/phase2/*.yaml
  python scripts/run_queue.py --dry-run configs/phase2/*.yaml

--budget-hours stops BEFORE starting a run that would not fit (using the mean wall time of
runs finished this session, or --est-hours-per-run until one has), so a 12 h session
ends cleanly instead of killing a run at epoch 28.

Training only. Evaluation touches target domains and the ledger (CLAUDE.md sec 5), so it
is a separate, deliberate step: `python -m src.eval --checkpoint <last.pt>`.
Nothing here reads a result to decide what to run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def out_dir_of(config: Path) -> tuple[Path, str]:
    cfg = load_config(config)
    name = f"{cfg.run_id}_seed{cfg.seed}"
    return cfg.paths.results_dir / name, name


def is_finished(config: Path) -> bool:
    out_dir, name = out_dir_of(config)
    record = out_dir / f"{name}.json"
    if not (record.is_file() and (out_dir / "last.pt").is_file()):
        return False
    try:
        return not json.loads(record.read_text(encoding="utf-8")).get("failed", True)
    except (OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: take configs i, i+n, i+2n, ...")
    ap.add_argument("--budget-hours", type=float, default=None)
    ap.add_argument("--est-hours-per-run", type=float, default=1.3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    i, n = (int(x) for x in args.shard.split("/"))
    if not (n >= 1 and 0 <= i < n):
        ap.error("--shard must be i/n with 0 <= i < n")
    configs = args.configs[i::n]

    started, finished_hours, failures = time.time(), [], []
    for config in configs:
        if is_finished(config):
            print(f"[skip]  {config.name}: already finished")
            continue
        if args.budget_hours is not None:
            est = (sum(finished_hours) / len(finished_hours)
                   if finished_hours else args.est_hours_per_run)
            left = args.budget_hours - (time.time() - started) / 3600
            if est > left:
                print(f"[stop]  {config.name}: needs ~{est:.2f} h, {left:.2f} h left in budget")
                break
        if args.dry_run:
            print(f"[plan]  {config.name}")
            continue
        print(f"[run]   {config.name}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, "-m", "src.train", "--config", str(config)],
                            cwd=ROOT).returncode
        hours = (time.time() - t0) / 3600
        if rc == 0:
            finished_hours.append(hours)
            print(f"[done]  {config.name}: {hours:.2f} h", flush=True)
        else:
            failures.append(config.name)
            print(f"[FAIL]  {config.name}: exit {rc} after {hours:.2f} h", flush=True)

    if failures:
        print("failed:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

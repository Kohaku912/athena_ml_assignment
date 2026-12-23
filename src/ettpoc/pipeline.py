"""Run the full PoC pipeline in order (documents the single reproducible sequence).

Usage:
    python -m ettpoc.pipeline            # all stages
    python -m ettpoc.pipeline eda report # selected stages
"""

from __future__ import annotations

import subprocess
import sys
import time

STAGES = ("eda", "experiment", "extended", "advanced", "extra_models", "analysis", "anomaly", "prob_alerts", "cost_alerts", "report", "visual_audit")


def run_stage(stage: str) -> None:
    module = "ettpoc." + stage
    t0 = time.time()
    print(f"[pipeline] >>> {module}", flush=True)
    subprocess.run([sys.executable, "-m", module], check=True)
    print(f"[pipeline] <<< {module} ({time.time() - t0:.1f}s)", flush=True)


def main(argv: list[str]) -> int:
    stages = argv or list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        print(f"unknown stages: {unknown}; valid: {STAGES}", file=sys.stderr)
        return 2
    for s in stages:
        run_stage(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

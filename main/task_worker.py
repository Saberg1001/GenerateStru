#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run all stages of one task in a single process.

The batch orchestrator writes a small plan with one argv list per stage.
This worker loads the MLIP once (via generate_stru's potential cache) and
runs the stages sequentially, so a batch does not reload the model for every
stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_stru
from mlip_env import ensure_mlip_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a GenerateStru task plan")
    parser.add_argument("--plan", required=True, help="task plan JSON")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    stages = plan.get("stages") or []
    if not stages:
        print("[TaskWorker] empty plan", file=sys.stderr)
        return 2

    stage_parser = generate_stru.build_parser()
    parsed_stages = []
    for item in stages:
        stage_argv = item.get("argv") or []
        parsed_stages.append(stage_parser.parse_args(stage_argv))
    mlips = {stage.mlip for stage in parsed_stages}
    if len(mlips) != 1:
        print(
            f"[TaskWorker] plan must use one MLIP, got {sorted(mlips)}",
            file=sys.stderr,
        )
        return 2
    ensure_mlip_env(parsed_stages[0].mlip)

    for index, item in enumerate(stages, start=1):
        argv = item.get("argv") or []
        output_dir = item.get("output_dir")
        print(
            f"[TaskWorker] stage {index}/{len(stages)} {output_dir}",
            flush=True,
        )
        try:
            generate_stru.main(argv)
        except BaseException as exc:
            print(
                f"[TaskWorker] stage {index} failed: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

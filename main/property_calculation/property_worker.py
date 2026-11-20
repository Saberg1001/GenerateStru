#!/usr/bin/env python3
"""Run one property over many structures, sharing one MLIP calculator."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Dict

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, MAIN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import property_common as common
from mlip_env import ensure_mlip_env
from property_jobs import (
    PropertyJob,
    capture_output,
    effective_config,
    validate_result,
    write_job_status,
)

PROPERTY_MODULES = {name: name for name in ("gas_stability", "thermo_stability", "ec_window", "elastic", "msd")}


def _fail(job: PropertyJob, message: str, config=None, gases=None) -> None:
    with capture_output(job.log_path):
        print(f"[property-worker] FAILED {message}", file=sys.stderr)
    write_job_status(job, "failed", error=message, return_code=1, gases=gases, config=config)


def run_plan(plan: Dict) -> int:
    jobs = [PropertyJob.from_dict(item) for item in plan.get("jobs") or []]
    if not jobs:
        return 0
    property_name = str(plan["property"])
    try:
        if plan.get("mlip"):
            ensure_mlip_env(str(plan["mlip"]))
        module = importlib.import_module(PROPERTY_MODULES[property_name])
        args = common.build_parser(module).parse_args([str(item) for item in plan.get("arguments") or []])
    except BaseException as exc:
        for job in jobs:
            _fail(job, f"worker initialization failed: {type(exc).__name__}: {exc}")
        return 2

    context = None
    init_error = ""
    any_failed = False
    config = effective_config(args)
    for index, job in enumerate(jobs, start=1):
        job_config = dict(config)
        if property_name == "gas_stability" and job.requested_gases:
            args.gases = list(job.requested_gases)
            job_config["gases"] = list(job.requested_gases)
        if init_error:
            _fail(job, init_error, job_config)
            any_failed = True
            continue
        write_job_status(job, "running", config=job_config)
        with capture_output(job.log_path):
            print(f"\n[property-worker] job {index}/{len(jobs)} {job.formula}/{property_name}")
            try:
                if context is None:
                    try:
                        context = common.create_context(args, module.NEEDS_MP)
                    except Exception as exc:
                        init_error = f"shared initialization failed: {type(exc).__name__}: {exc}"
                        raise
                common.execute(module, job.structure, job.output_dir, args, context, job.formula)
                error = ""
            except Exception as exc:
                error = init_error or f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            valid, validation_error, details = validate_result(
                property_name, job.output_dir, job.requested_gases
            )
            error = error or ("" if valid else validation_error)
            print(f"[property-worker] {'FAILED ' + error if error else 'DONE'}")
        if error:
            write_job_status(job, "failed", error=error, return_code=1,
                             gases=details.get("gases"), config=job_config)
            any_failed = True
        else:
            write_job_status(job, "done", return_code=0, gases=details.get("gases"), config=job_config)
    return 1 if any_failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    try:
        return run_plan(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    except Exception as exc:
        print(f"[property-worker] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

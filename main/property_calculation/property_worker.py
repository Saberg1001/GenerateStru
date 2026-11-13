#!/usr/bin/env python3
"""Run one property over many structures with persistent per-job state."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, MAIN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mlip_env import ensure_mlip_env
from property_jobs import (
    PropertyJob,
    capture_output,
    effective_config,
    read_json,
    validate_result,
    write_job_status,
    write_json_atomic,
)

PROPERTY_MODULES = {
    "gas_stability": "gas_stability_from_output",
    "thermo_stability": "thermo_stability_from_output",
    "ec_window": "ec_window_from_output",
    "elastic": "elastic_from_output",
    "msd": "msd_from_output",
}


def _write_failure(job: PropertyJob, message: str, config: Optional[Dict] = None) -> None:
    with capture_output(job.log_path):
        print(f"[property-worker] {message}", file=sys.stderr)
    previous = job.previous_status
    matching = (
        previous.get("structure_fingerprint") == job.structure_fingerprint
        and previous.get("config_fingerprint") == job.config_fingerprint
    )
    gases = previous.get("gases") if matching else None
    write_job_status(
        job,
        "failed",
        error=message,
        return_code=1,
        gases=gases,
        config=config,
    )


def _initialize(module, property_name: str, args):
    if property_name in {"elastic", "msd"}:
        calculator, device = module.build_calculator(
            args.mlip, args.model, args.device
        )
        print(f"[property-worker] calculator ready: {args.mlip}, device={device}")
        return (calculator, device)
    if hasattr(module, "load_env"):
        module.load_env()
    api_key = module.resolve_api_key(args.api_key)
    if not api_key:
        raise RuntimeError("missing MP API key; set MP_API_KEY or use --api-key")
    if property_name == "gas_stability":
        args.pressures = module.parse_pressure_items(args.pressure)
        return (api_key,)
    if property_name == "thermo_stability":
        return (api_key, {})
    if property_name == "ec_window":
        return (api_key, {}, [])
    raise ValueError(f"unsupported property: {property_name}")


def _merge_gas_results(job: PropertyJob) -> None:
    """Retain successful gases from the matching previous invocation."""
    previous_status = job.previous_status
    matching = (
        previous_status.get("structure_fingerprint") == job.structure_fingerprint
        and previous_status.get("config_fingerprint") == job.config_fingerprint
    )
    if not matching:
        return
    # The caller saves this before replacing status with running.
    previous_result = read_json(job.output_dir / ".previous_gas_stability.json")
    if not previous_result:
        return
    current = read_json(job.result_path)
    previous_gases = previous_result.get("gases") or {}
    current_gases = current.get("gases") or {}
    previous_states = previous_status.get("gases") or {}
    for gas in job.requested_gases:
        if gas in job.run_gases:
            continue
        if (previous_states.get(gas) or {}).get("status") == "done":
            current_gases[gas] = previous_gases.get(gas)
    current["gases"] = current_gases
    write_json_atomic(job.result_path, current)


def run_plan(plan: Dict) -> int:
    jobs = [PropertyJob.from_dict(item) for item in plan.get("jobs") or []]
    if not jobs:
        return 0
    property_name = str(plan["property"])
    try:
        if plan.get("mlip"):
            ensure_mlip_env(str(plan["mlip"]))
        module = importlib.import_module(PROPERTY_MODULES[property_name])
        args = module.build_parser().parse_args([str(item) for item in plan.get("arguments") or []])
    except Exception as exc:
        message = f"worker initialization failed: {type(exc).__name__}: {exc}"
        for job in jobs:
            _write_failure(job, message)
            try:
                (job.output_dir / ".previous_gas_stability.json").unlink()
            except FileNotFoundError:
                pass
        return 2

    context = None
    initialization_error = ""
    any_failed = False
    config = effective_config(args)
    for index, job in enumerate(jobs, start=1):
        job.output_dir.mkdir(parents=True, exist_ok=True)
        job_config = dict(config)
        if job.property == "gas_stability":
            args.gases = list(job.run_gases)
            job_config["requested_gases"] = list(job.requested_gases)
            job_config["run_gases"] = list(job.run_gases)
        write_job_status(job, "running", config=job_config)
        args.explicit_structure = job.explicit_structure
        with capture_output(job.log_path):
            print(
                f"\n[property-worker] job {index}/{len(jobs)} "
                f"{job.formula}/{job.property}"
            )
            print(f"[property-worker] structure: {job.structure}")
            if initialization_error:
                print(f"[property-worker] {initialization_error}", file=sys.stderr)
                write_job_status(
                    job,
                    "failed",
                    error=initialization_error,
                    return_code=1,
                    config=job_config,
                )
                any_failed = True
                continue
            try:
                if context is None:
                    context = _initialize(module, property_name, args)
                module.run_one(job.target(), args, *context)
                if job.property == "gas_stability":
                    _merge_gas_results(job)
                valid, validation_error, details = validate_result(
                    job.property, job.output_dir, job.requested_gases
                )
                if not valid:
                    raise RuntimeError(validation_error)
                write_job_status(
                    job,
                    "done",
                    return_code=0,
                    gases=details.get("gases"),
                    config=job_config,
                )
                print(f"[property-worker] DONE {job.formula}/{job.property}")
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if context is None:
                    initialization_error = f"shared initialization failed: {message}"
                    message = initialization_error
                print(f"[property-worker] FAILED {message}", file=sys.stderr)
                traceback.print_exc()
                _details = {}
                if job.property == "gas_stability":
                    try:
                        _merge_gas_results(job)
                        _valid, _error, _details = validate_result(
                            job.property, job.output_dir, job.requested_gases
                        )
                    except Exception:
                        _details = {}
                write_job_status(
                    job,
                    "failed",
                    error=message,
                    return_code=1,
                    gases=_details.get("gases"),
                    config=job_config,
                )
                any_failed = True
                print(f"[property-worker] recorded failed status for {job.formula}")
        temporary = job.output_dir / ".previous_gas_stability.json"
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return 1 if any_failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    try:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        return run_plan(plan)
    except Exception as exc:
        print(f"[property-worker] {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

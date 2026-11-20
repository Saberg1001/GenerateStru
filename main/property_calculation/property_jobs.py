#!/usr/bin/env python3
"""Persistent, per-structure property jobs and result validation."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

PROPERTY_GASES = ("O2", "CO2", "H2O")
PROPERTY_NAMES = ("gas_stability", "ec_window", "thermo_stability", "elastic", "msd")
RESULT_FILENAMES = {name: f"{name}.json" for name in PROPERTY_NAMES}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Dict:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def write_json_atomic(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _hash_payload(payload: Dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def structure_fingerprint(structure: Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(structure).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return ""
    return digest.hexdigest()


@dataclass
class PropertyJob:
    formula: str
    property: str
    structure: Path
    output_dir: Path
    arguments: List[str] = field(default_factory=list)
    requested_gases: List[str] = field(default_factory=list)
    structure_fingerprint: str = ""
    config_fingerprint: str = ""

    def __post_init__(self) -> None:
        self.structure = Path(self.structure).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        self.requested_gases = list(self.requested_gases)
        if not self.structure_fingerprint:
            self.structure_fingerprint = structure_fingerprint(self.structure)
        if not self.config_fingerprint:
            self.config_fingerprint = _hash_payload(
                {
                    "property": self.property,
                    "arguments": self.arguments,
                    "requested_gases": self.requested_gases,
                }
            )

    @property
    def result_path(self) -> Path:
        return self.output_dir / RESULT_FILENAMES[self.property]

    @property
    def status_path(self) -> Path:
        return self.output_dir / "status.json"

    @property
    def log_path(self) -> Path:
        return self.output_dir / "run.log"

    def to_dict(self) -> Dict:
        return {
            "formula": self.formula,
            "property": self.property,
            "structure": str(self.structure),
            "output_dir": str(self.output_dir),
            "arguments": self.arguments,
            "requested_gases": self.requested_gases,
            "structure_fingerprint": self.structure_fingerprint,
            "config_fingerprint": self.config_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload: Dict) -> "PropertyJob":
        return cls(
            formula=str(payload["formula"]),
            property=str(payload["property"]),
            structure=Path(payload["structure"]),
            output_dir=Path(payload["output_dir"]),
            arguments=[str(item) for item in payload.get("arguments") or []],
            requested_gases=[str(item) for item in payload.get("requested_gases") or []],
            structure_fingerprint=str(payload.get("structure_fingerprint") or ""),
            config_fingerprint=str(payload.get("config_fingerprint") or ""),
        )


def write_job_status(
    job: PropertyJob,
    status: str,
    *,
    error: str = "",
    return_code: Optional[int] = None,
    gases: Optional[Dict] = None,
    config: Optional[Dict] = None,
) -> Dict:
    previous = read_json(job.status_path)
    if status in {"pending", "running"}:
        started_at = utc_now()
    else:
        started_at = previous.get("started_at") or utc_now()
    payload = {
        "formula": job.formula,
        "property": job.property,
        "status": status,
        "structure": str(job.structure),
        "structure_fingerprint": job.structure_fingerprint,
        "config_fingerprint": job.config_fingerprint,
        "requested_gases": job.requested_gases,
        "result_file": str(job.result_path),
        "run_log": str(job.log_path),
        "return_code": return_code,
        "error": error,
        "gases": gases or {},
        "started_at": started_at,
        "finished_at": utc_now() if status in {"done", "failed"} else None,
    }
    if config is not None:
        payload["config"] = config
    elif previous.get("config"):
        payload["config"] = previous["config"]
    write_json_atomic(job.status_path, payload)
    return payload


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_result(property_name: str, output_dir: Path) -> Dict:
    """Return the ``result`` object of a successful property JSON, else {}."""
    payload = read_json(Path(output_dir) / RESULT_FILENAMES[property_name])
    if payload.get("status") != "ok" or not isinstance(payload.get("result"), dict):
        return {}
    return payload["result"]


def validate_result(
    property_name: str,
    output_dir: Path,
    requested_gases: Optional[Sequence[str]] = None,
) -> Tuple[bool, str, Dict]:
    path = Path(output_dir) / RESULT_FILENAMES[property_name]
    payload = read_json(path)
    if payload.get("status") == "error":
        return False, str(payload.get("error") or "property failed"), {}
    result = load_result(property_name, output_dir)
    if not result:
        return False, f"missing or invalid result JSON: {path}", {}

    if property_name == "gas_stability":
        gases = result.get("gases") or {}
        states, errors = {}, []
        for gas in requested_gases or PROPERTY_GASES:
            data = gases.get(gas)
            error = ""
            if not isinstance(data, dict):
                error = "missing result"
            elif data.get("error"):
                error = str(data["error"])
            elif "stable" not in data or not _number(data.get("reaction_energy_eV_per_atom")):
                error = "incomplete result"
            states[gas] = {"status": "failed" if error else "done", "error": error}
            if error:
                errors.append(f"{gas}: {error}")
        return not errors, "; ".join(errors), {"gases": states}

    required = {
        "thermo_stability": ("formation_energy_eV_per_atom",),
        "elastic": ("elastic_constants_GPa", "youngs_modulus_GPa"),
        "msd": ("species",),
        "ec_window": ("window",),
    }[property_name]
    missing = [key for key in required if result.get(key) is None]
    if missing:
        return False, f"incomplete result fields: {', '.join(missing)}", {}
    if property_name == "thermo_stability" and not _number(result["formation_energy_eV_per_atom"]):
        return False, "invalid formation energy", {}
    return True, "", {}


def job_is_done(job: PropertyJob) -> bool:
    if not job.structure_fingerprint:
        return False
    status = read_json(job.status_path)
    if (
        status.get("status") != "done"
        or status.get("structure_fingerprint") != job.structure_fingerprint
        or status.get("config_fingerprint") != job.config_fingerprint
    ):
        return False
    return validate_result(job.property, job.output_dir, job.requested_gases)[0]


def effective_config(args) -> Dict:
    config = {}
    for key, value in sorted(vars(args).items()):
        if key == "api_key":
            continue
        if isinstance(value, Path):
            value = str(value)
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            value = str(value)
        config[key] = value
    return config


@contextlib.contextmanager
def capture_output(log_path: Path) -> Iterator[None]:
    """Capture Python and child-process output for one sequential job."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_streams = (sys.stdout, sys.stderr)
    saved_fds = (os.dup(1), os.dup(2))
    with log_path.open("a", encoding="utf-8", buffering=1) as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        sys.stdout = handle
        sys.stderr = handle
        try:
            yield
        finally:
            handle.flush()
            os.fsync(handle.fileno())
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])
            sys.stdout, sys.stderr = saved_streams


def _summary_values(property_name: str, result: Dict) -> Dict:
    if property_name == "gas_stability":
        row = {}
        for gas, data in (result.get("gases") or {}).items():
            row[f"{gas}_stable"] = data.get("stable")
            row[f"{gas}_reaction_energy_eV_per_atom"] = data.get("reaction_energy_eV_per_atom")
        return row
    if property_name == "thermo_stability":
        return {
            "formation_energy_eV_per_atom": result.get("formation_energy_eV_per_atom"),
            "e_above_hull_eV_per_atom": result.get("e_above_hull_eV_per_atom"),
            "thermo_stable": result.get("stable"),
        }
    if property_name == "elastic":
        return {"young_vrh_GPa": (result.get("youngs_modulus_GPa") or {}).get("vrh")}
    if property_name == "msd":
        first = next(iter((result.get("species") or {}).values()), {})
        return {
            "msd_D_cm2_s": first.get("diffusion_coefficient_cm2_s"),
            "msd_conductivity_S_cm": first.get("conductivity_S_cm"),
        }
    if property_name == "ec_window":
        window = result.get("window") or {}
        return {"ec_v_red": window.get("reduction_V"), "ec_v_ox": window.get("oxidation_V")}
    return {}


def write_property_indexes(property_root: Path) -> Tuple[int, int]:
    property_root = Path(property_root)
    statuses = []
    for path in sorted(property_root.glob("*/*/status.json")):
        payload = read_json(path)
        if payload.get("property") in RESULT_FILENAMES:
            payload["_status_path"] = str(path)
            statuses.append(payload)

    progress_fields = [
        "formula", "property", "status", "structure",
        "structure_fingerprint", "config_fingerprint", "return_code",
        "started_at", "finished_at", "result_file", "run_log", "error",
    ]
    property_root.mkdir(parents=True, exist_ok=True)
    with (property_root / "property_progress.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=progress_fields)
        writer.writeheader()
        for status in statuses:
            writer.writerow({key: status.get(key, "") for key in progress_fields})

    grouped: Dict[str, Dict] = {}
    for status in statuses:
        formula = str(status.get("formula", ""))
        row = grouped.setdefault(
            formula,
            {"formula": formula, "output_dir": str(Path(status["_status_path"]).parent.parent)},
        )
        name = status["property"]
        row[f"{name}_status"] = status.get("status", "")
        if status.get("status") == "done":
            row.update(_summary_values(name, load_result(name, Path(status["_status_path"]).parent)))

    summary_fields = [
        "formula",
        *[f"{gas}_{suffix}" for gas in PROPERTY_GASES for suffix in ("stable", "reaction_energy_eV_per_atom")],
        "formation_energy_eV_per_atom", "e_above_hull_eV_per_atom", "thermo_stable",
        "young_vrh_GPa", "msd_D_cm2_s", "msd_conductivity_S_cm", "ec_v_red", "ec_v_ox",
        *[f"{name}_status" for name in PROPERTY_NAMES],
        "output_dir",
    ]
    rows = list(grouped.values())
    with (property_root / "property_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in summary_fields})
    write_json_atomic(property_root / "property_summary.json", rows)
    return len(statuses), len(rows)

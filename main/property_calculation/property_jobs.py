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
RESULT_FILENAMES = {
    "gas_stability": "gas_stability.json",
    "thermo_stability": "thermo_stability.json",
    "ec_window": "ec_window.json",
    "elastic": "elastic.json",
    "msd": "msd.json",
}
SUMMARY_ENERGY_KEYS = (
    "best_energy_ev",
    "best_energy_per_atom_ev",
    "mlip",
    "model",
    "model_choice",
    "structure_source",
    "mp_id",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Dict:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def write_json_atomic(path: Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _hash_payload(payload: Dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def structure_fingerprint(structure: Path) -> str:
    structure = Path(structure)
    digest = hashlib.sha256()
    try:
        with structure.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return ""
    summary = read_json(structure.parent / "summary.json")
    energy = {key: summary.get(key) for key in SUMMARY_ENERGY_KEYS}
    digest.update(
        json.dumps(energy, sort_keys=True, default=str).encode("utf-8")
    )
    return digest.hexdigest()


@dataclass
class PropertyJob:
    formula: str
    property: str
    structure: Path
    output_dir: Path
    arguments: List[str] = field(default_factory=list)
    requested_gases: List[str] = field(default_factory=list)
    run_gases: Optional[List[str]] = None
    explicit_structure: bool = False
    structure_fingerprint: str = ""
    config_fingerprint: str = ""
    previous_status: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.structure = Path(self.structure).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()
        self.requested_gases = list(self.requested_gases)
        self.run_gases = list(
            self.requested_gases if self.run_gases is None else self.run_gases
        )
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

    def target(self) -> Dict:
        return {
            "dir": self.output_dir,
            "formula": self.formula,
            "cif": self.structure,
            "summary": read_json(self.structure.parent / "summary.json"),
        }

    def to_dict(self) -> Dict:
        return {
            "formula": self.formula,
            "property": self.property,
            "structure": str(self.structure),
            "output_dir": str(self.output_dir),
            "arguments": self.arguments,
            "requested_gases": self.requested_gases,
            "run_gases": self.run_gases,
            "explicit_structure": self.explicit_structure,
            "structure_fingerprint": self.structure_fingerprint,
            "config_fingerprint": self.config_fingerprint,
            "previous_status": self.previous_status,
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
            run_gases=[str(item) for item in payload.get("run_gases") or []],
            explicit_structure=bool(payload.get("explicit_structure", False)),
            structure_fingerprint=str(payload.get("structure_fingerprint") or ""),
            config_fingerprint=str(payload.get("config_fingerprint") or ""),
            previous_status=dict(payload.get("previous_status") or {}),
        )


def base_status(job: PropertyJob, status: str) -> Dict:
    return {
        "formula": job.formula,
        "property": job.property,
        "status": status,
        "structure": str(job.structure),
        "structure_fingerprint": job.structure_fingerprint,
        "config_fingerprint": job.config_fingerprint,
        "requested_gases": job.requested_gases,
        "result_file": str(job.result_path),
        "run_log": str(job.log_path),
        "return_code": None,
        "error": "",
        "gases": {},
    }


def write_job_status(
    job: PropertyJob,
    status: str,
    *,
    error: str = "",
    return_code: Optional[int] = None,
    gases: Optional[Dict] = None,
    config: Optional[Dict] = None,
    started_at: Optional[str] = None,
) -> Dict:
    previous = read_json(job.status_path)
    payload = base_status(job, status)
    if (
        status not in {"pending", "running"}
        and previous.get("started_at")
        and not started_at
    ):
        started_at = previous["started_at"]
    payload.update(
        {
            "started_at": started_at or (
                previous.get("started_at")
                if status not in {"pending", "running"}
                else None
            ) or utc_now(),
            "finished_at": utc_now() if status in {"done", "failed"} else None,
            "return_code": return_code,
            "error": error,
            "gases": gases or {},
        }
    )
    if config is not None:
        payload["config"] = config
    elif previous.get("config"):
        payload["config"] = previous["config"]
    write_json_atomic(job.status_path, payload)
    return payload


def _valid_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_result(
    property_name: str,
    output_dir: Path,
    requested_gases: Optional[Sequence[str]] = None,
) -> Tuple[bool, str, Dict]:
    filename = RESULT_FILENAMES[property_name]
    path = Path(output_dir) / filename
    payload = read_json(path)
    if not payload:
        return False, f"missing or invalid result JSON: {path}", {}
    if payload.get("error"):
        return False, str(payload["error"]), {}

    if property_name == "gas_stability":
        gas_results = payload.get("gases")
        if not isinstance(gas_results, dict):
            return False, "gas_stability.json has no gases object", {}
        states: Dict[str, Dict] = {}
        errors = []
        for gas in requested_gases or PROPERTY_GASES:
            data = gas_results.get(gas)
            if not isinstance(data, dict):
                states[gas] = {"status": "failed", "error": "missing gas result"}
                errors.append(f"{gas}: missing result")
                continue
            error = str(data.get("error") or "")
            energy_key = (
                "e_above_hull_eV_per_atom"
                if gas == "O2"
                else "reaction_energy_eV_per_atom"
            )
            if error or "stable" not in data or not _valid_number(data.get(energy_key)):
                if not error:
                    error = f"incomplete {gas} result"
                states[gas] = {"status": "failed", "error": error}
                errors.append(f"{gas}: {error}")
            else:
                states[gas] = {"status": "done", "error": ""}
        return not errors, "; ".join(errors), {"gases": states}

    required = {
        "thermo_stability": ("formation_energy_eV_per_atom",),
        "elastic": ("elastic_constants_GPa", "youngs_modulus_GPa"),
        "msd": ("species", "dat_file"),
        "ec_window": ("dft_0k",),
    }[property_name]
    missing = [key for key in required if key not in payload or payload[key] is None]
    if missing:
        return False, f"incomplete result fields: {', '.join(missing)}", {}
    if property_name == "thermo_stability" and not _valid_number(
        payload.get("formation_energy_eV_per_atom")
    ):
        return False, "invalid formation energy", {}
    return True, "", {}


def job_is_done(job: PropertyJob) -> bool:
    if not job.structure_fingerprint:
        return False
    status = read_json(job.status_path)
    if status.get("status") != "done":
        return False
    if status.get("structure_fingerprint") != job.structure_fingerprint:
        return False
    if status.get("config_fingerprint") != job.config_fingerprint:
        return False
    valid, _error, _details = validate_result(
        job.property, job.output_dir, job.requested_gases
    )
    return valid


def effective_config(args) -> Dict:
    hidden = {"api_key"}
    config = {}
    for key, value in sorted(vars(args).items()):
        if key in hidden:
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
    progress_path = property_root / "property_progress.csv"
    property_root.mkdir(parents=True, exist_ok=True)
    with progress_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=progress_fields)
        writer.writeheader()
        for status in statuses:
            writer.writerow({key: status.get(key, "") for key in progress_fields})

    grouped: Dict[str, Dict] = {}
    for status in statuses:
        formula = str(status.get("formula", ""))
        row = grouped.setdefault(
            formula,
            {
                "formula": formula,
                "output_dir": str(Path(status["_status_path"]).parent.parent),
            },
        )
        property_name = status["property"]
        row[f"{property_name}_status"] = status.get("status", "")
        if status.get("status") != "done":
            continue
        result = read_json(Path(status.get("result_file", "")))
        if property_name == "gas_stability":
            for gas, data in (result.get("gases") or {}).items():
                row[f"{gas}_stable"] = data.get("stable")
                row[f"{gas}_value"] = data.get(
                    "e_above_hull_eV_per_atom"
                    if gas == "O2"
                    else "reaction_energy_eV_per_atom"
                )
        elif property_name == "thermo_stability":
            row["formation_energy_eV_per_atom"] = result.get(
                "formation_energy_eV_per_atom"
            )
            row["e_above_hull_eV_per_atom"] = result.get(
                "e_above_hull_eV_per_atom"
            )
            row["thermo_stable"] = result.get("stable")
        elif property_name == "elastic":
            row["young_vrh_GPa"] = (result.get("youngs_modulus_GPa") or {}).get("vrh")
        elif property_name == "msd":
            species = result.get("species") or {}
            first = next(iter(species.values()), {})
            row["msd_D_cm2_s"] = first.get("diffusion_coefficient_cm2_s")
            row["msd_conductivity_S_cm"] = first.get("conductivity_S_cm")
        elif property_name == "ec_window":
            voltage = (result.get("dft_0k") or {}).get("voltage_window")
            row["ec_v_red"] = voltage[0] if voltage else None
            row["ec_v_ox"] = voltage[1] if voltage else None

    rows = list(grouped.values())
    summary_fields = [
        "formula", "O2_stable", "O2_value", "CO2_stable", "CO2_value",
        "H2O_stable", "H2O_value", "formation_energy_eV_per_atom",
        "e_above_hull_eV_per_atom", "thermo_stable", "young_vrh_GPa",
        "msd_D_cm2_s", "msd_conductivity_S_cm", "ec_v_red", "ec_v_ox",
        "gas_stability_status", "thermo_stability_status", "ec_window_status",
        "elastic_status", "msd_status", "output_dir",
    ]
    csv_path = property_root / "property_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in summary_fields})
    write_json_atomic(property_root / "property_summary.json", rows)
    return len(statuses), len(rows)

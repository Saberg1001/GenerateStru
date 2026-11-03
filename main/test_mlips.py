#!/usr/bin/env python3
"""Smoke-test the configured MLIP backends on CPU or GPU.

Examples:
    uv run main/test_mlips.py --device auto
    uv run main/test_mlips.py --device cuda --relax-steps 2
    uv run main/test_mlips.py --mlips orb mace --device cuda

Results are written to output/testgpu by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "main"
sys.path.insert(0, str(MAIN))

from mlip_env import resolve_mlip_python  # noqa: E402

DEFAULT_STRUCTURE = MAIN / "basestru" / "Li3InCl6.cif"
DEFAULT_OUTPUT = ROOT / "output" / "testgpu"
DEFAULT_MLIPS = ("mattersim", "mace", "chgnet", "sevenn", "grace", "orb")
DEFAULT_MODELS = {
    "mattersim": "models/mattersim-v1.0.0-1M.pth",
    "mace": "models/mace-mpa-0-medium.model",
    "chgnet": "models/chgnet_0.3.0_e29f68s314m37.pth.tar",
    "grace": "models/GRACE-2L-OMAT-large-ft-AM-model.tar.gz",
    "orb": "models/orb-v3-direct-20-omat-20250404.ckpt",
}


def default_model(mlip):
    if mlip == "sevenn":
        return "7net-0"
    relative = DEFAULT_MODELS.get(mlip)
    if not relative:
        return None
    path = ROOT / relative
    return str(path) if path.is_file() else None


def torch_info():
    info = {
        "torch_version": None,
        "cuda_available": False,
        "gpu": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def tensorflow_info():
    info = {
        "tf_version": None,
        "tf_gpu_devices": [],
    }
    try:
        import tensorflow as tf

        info["tf_version"] = tf.__version__
        info["tf_gpu_devices"] = [
            device.name for device in tf.config.list_physical_devices("GPU")
        ]
    except Exception:
        pass
    return info


def run_worker(args):
    result = {
        "backend": args.worker,
        "status": "fail",
        "device_requested": args.device,
        "resolved_device": None,
        "model": args.model or default_model(args.worker),
        "structure": str(Path(args.structure).resolve()),
        "num_atoms": None,
        "formula": None,
        "energy_eV": None,
        "energy_per_atom_eV": None,
        "seconds": None,
        "relax_steps": args.relax_steps,
        "relax_energy_per_atom_eV": None,
        "relax_converged": None,
        "error": None,
        "traceback": None,
    }
    result.update(torch_info())
    if args.worker == "grace":
        result.update(tensorflow_info())

    started = time.monotonic()
    try:
        from pymatgen.core import Structure

        from potentials import create_potential

        structure = Structure.from_file(args.structure)
        result["num_atoms"] = len(structure)
        result["formula"] = structure.composition.reduced_formula

        potential = create_potential(
            args.worker,
            device=args.device,
            model=result["model"],
        )
        result["resolved_device"] = getattr(potential, "device", None)

        energy, energy_per_atom = potential.screen(
            [structure], batch_size=1
        )[0]
        result.update(
            {
                "status": "ok",
                "energy_eV": float(energy),
                "energy_per_atom_eV": float(energy_per_atom),
            }
        )

        if args.relax_steps > 0:
            relax_result = potential.relax(
                [structure],
                fmax=args.fmax,
                steps=args.relax_steps,
                relax_cell=False,
                max_natoms_per_batch=128,
                timeout=args.relax_timeout,
                label="test",
            )[0]
            result.update(
                {
                    "relax_energy_per_atom_eV": relax_result.get(
                        "energy_per_atom"
                    ),
                    "relax_converged": relax_result.get("converged"),
                    "relax_error": relax_result.get("error"),
                }
            )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        result["seconds"] = round(time.monotonic() - started, 2)

    result_path = Path(args.result_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="测试所有 MLIP 后端能否在 CPU/GPU 上加载和计算",
    )
    parser.add_argument(
        "--structure",
        default=str(DEFAULT_STRUCTURE),
        help="测试用 CIF 结构",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出目录",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="传给各后端的设备；GPU 测试建议用 cuda 或 auto",
    )
    parser.add_argument(
        "--mlips",
        nargs="+",
        choices=DEFAULT_MLIPS,
        default=list(DEFAULT_MLIPS),
        help="要测试的后端",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="覆盖所有后端的模型；通常保持默认",
    )
    parser.add_argument(
        "--relax-steps",
        type=int,
        default=0,
        help="每个模型额外跑多少步弛豫；0 表示只做单点能",
    )
    parser.add_argument("--fmax", type=float, default=0.5)
    parser.add_argument("--relax-timeout", type=float, default=0.0)
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="单个后端子进程的墙钟超时秒数",
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="有后端失败时仍返回 0",
    )
    parser.add_argument("--worker", choices=DEFAULT_MLIPS)
    parser.add_argument("--result-file")
    return parser


def run_orchestrator(args, parser):
    structure = Path(args.structure).expanduser()
    if not structure.is_absolute():
        structure = ROOT / structure
    if not structure.is_file():
        parser.error(f"测试结构不存在: {structure}")

    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    shutil.copy2(structure, output / "input.cif")

    run_log = output / "run.log"
    rows = []
    lines = [
        f"timestamp={datetime.now().isoformat(timespec='seconds')}",
        f"structure={structure}",
        f"device={args.device}",
        f"relax_steps={args.relax_steps}",
    ]
    print("\n".join(lines), flush=True)

    for mlip in args.mlips:
        interpreter = resolve_mlip_python(mlip, default=sys.executable)
        result_file = output / f"{mlip}.json"
        log_file = logs / f"{mlip}.log"
        command = [
            interpreter,
            str(Path(__file__).resolve()),
            "--worker",
            mlip,
            "--structure",
            str(structure),
            "--device",
            args.device,
            "--result-file",
            str(result_file),
            "--relax-steps",
            str(args.relax_steps),
            "--fmax",
            str(args.fmax),
            "--relax-timeout",
            str(args.relax_timeout),
        ]
        if args.model:
            command += ["--model", args.model]

        print(f"\n=== {mlip} ({interpreter}) ===", flush=True)
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
            returncode = completed.returncode
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            returncode = -1
        log_file.write_text(stdout + stderr, encoding="utf-8")

        if result_file.is_file():
            result = json.loads(result_file.read_text(encoding="utf-8"))
        else:
            result = {
                "backend": mlip,
                "status": "fail",
                "error": f"worker 没有生成结果文件 (returncode={returncode})",
                "seconds": round(time.monotonic() - started, 2),
            }
        result["interpreter"] = interpreter
        result["worker_returncode"] = returncode
        result["log"] = str(log_file)
        rows.append(result)
        print(
            f"{mlip}: {result.get('status')} "
            f"energy_per_atom={result.get('energy_per_atom_eV')} "
            f"error={result.get('error')}",
            flush=True,
        )

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "structure": str(structure),
        "device": args.device,
        "relax_steps": args.relax_steps,
        "results": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_fields = [
        "backend",
        "status",
        "device_requested",
        "resolved_device",
        "torch_version",
        "cuda_available",
        "gpu",
        "tf_version",
        "tf_gpu_devices",
        "model",
        "num_atoms",
        "formula",
        "energy_eV",
        "energy_per_atom_eV",
        "seconds",
        "relax_steps",
        "relax_energy_per_atom_eV",
        "relax_converged",
        "error",
        "interpreter",
        "log",
    ]
    with open(output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in csv_fields})

    summary_lines = [
        "",
        "=" * 78,
        f"MLIP test finished: {len(rows)} backend(s)",
        f"output: {output}",
        "=" * 78,
    ]
    for row in rows:
        summary_lines.append(
            f"{row.get('backend'):10s} {row.get('status'):4s} "
            f"device={row.get('resolved_device')} "
            f"torch={row.get('torch_version')} "
            f"cuda={row.get('cuda_available')} "
            f"gpu={row.get('gpu')} "
            f"tf_gpu={row.get('tf_gpu_devices')} "
            f"E/atom={row.get('energy_per_atom_eV')} "
            f"error={row.get('error')}"
        )
    text = "\n".join(summary_lines)
    print(text)
    run_log.write_text("\n".join(lines) + "\n" + text + "\n", encoding="utf-8")

    failures = [row for row in rows if row.get("status") != "ok"]
    if failures and not args.allow_failures:
        return 1
    return 0


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        if not args.result_file:
            parser.error("--worker 需要 --result-file")
        return run_worker(args)
    return run_orchestrator(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())

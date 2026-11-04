#!/usr/bin/env python3
"""在 CPU/GPU 上测试 MLIP 的完整掺杂流程。

默认流程：
  base  main/basestru/Li6PS5Cl.cif
  target Li6PS4ClO
  host  S  ->  dopant O
  生成 3 个候选 -> 单点能筛选 -> 取 Top-1 做弛豫

示例：
    uv run main/test_mlips.py --device auto
    uv run main/test_mlips.py --device cuda --relax-steps 20
    uv run main/test_mlips.py --mlips orb mace --device cuda

结果默认写入 output/testgpu。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "main"
sys.path.insert(0, str(MAIN))

from mlip_env import resolve_mlip_python  # noqa: E402

DEFAULT_BASE = MAIN / "basestru" / "Li6PS5Cl.cif"
DEFAULT_TARGET = "Li6PS4ClO"
DEFAULT_OUTPUT = ROOT / "output" / "testgpu"
DEFAULT_MLIPS = ("mattersim", "mace", "chgnet", "sevenn", "grace", "orb")


def tail(path, lines=20):
    try:
        content = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def read_backend_summary(backend_output):
    path = backend_output / "summary.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_backend(args, mlip):
    interpreter = resolve_mlip_python(mlip, default=sys.executable)
    backend_output = args.output_root / mlip
    backend_output.mkdir(parents=True, exist_ok=True)
    log_file = args.output_root / "logs" / f"{mlip}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    command = [
        interpreter,
        str(MAIN / "generate_stru.py"),
        "--base-structure",
        str(args.base_structure),
        "--target-formula",
        args.target_formula,
        "--host",
        args.host,
        "--dopant",
        args.dopant,
        "--n-candidates",
        str(args.n_candidates),
        "--n-relax",
        str(args.n_relax),
        "--relax-steps",
        str(args.relax_steps),
        "--fmax",
        str(args.fmax),
        "--mlip",
        mlip,
        "--device",
        args.device,
        "--output",
        str(backend_output),
    ]
    if not args.relax_cell:
        command.append("--no-relax-cell")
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
    seconds = round(time.monotonic() - started, 2)
    summary = read_backend_summary(backend_output)

    if summary is None:
        return {
            "backend": mlip,
            "status": "fail",
            "seconds": seconds,
            "returncode": returncode,
            "interpreter": interpreter,
            "output_dir": str(backend_output),
            "log": str(log_file),
            "error": "未生成 summary.json\n" + tail(log_file),
        }

    candidate_count = int(summary.get("candidate_count") or 0)
    screened_count = int(summary.get("screened_count") or 0)
    selected = int(summary.get("selected_for_relaxation") or 0)
    relaxed = int(summary.get("relaxed_count") or 0)
    converged = int(summary.get("converged_count") or 0)
    best_energy = summary.get("best_energy_per_atom_ev")

    errors = []
    if candidate_count < args.n_candidates:
        errors.append(
            f"候选数 {candidate_count}/{args.n_candidates}"
        )
    if screened_count < candidate_count:
        errors.append(f"筛选 {screened_count}/{candidate_count}")
    if relaxed < args.n_relax:
        errors.append(f"弛豫 {relaxed}/{args.n_relax}")
    if best_energy is None:
        errors.append("没有最低能量")

    if relaxed >= args.n_relax and best_energy is not None:
        status = "ok" if not errors else "partial"
    elif candidate_count or screened_count:
        status = "partial"
    else:
        status = "fail"

    return {
        "backend": mlip,
        "status": status,
        "candidate_count": candidate_count,
        "candidate_target": args.n_candidates,
        "screened_count": screened_count,
        "selected_for_relaxation": selected,
        "relaxed_count": relaxed,
        "converged_count": converged,
        "best_candidate_id": summary.get("best_candidate_id"),
        "best_energy_per_atom_ev": best_energy,
        "best_converged": summary.get("best_converged"),
        "formula": summary.get("formula"),
        "num_atoms": summary.get("num_atoms"),
        "seconds": seconds,
        "returncode": returncode,
        "interpreter": interpreter,
        "output_dir": str(backend_output),
        "log": str(log_file),
        "error": "；".join(errors) if errors else None,
    }


def write_outputs(args, rows):
    output = args.output_root
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "base_structure": str(args.base_structure),
        "target_formula": args.target_formula,
        "host": args.host,
        "dopant": args.dopant,
        "n_candidates": args.n_candidates,
        "n_relax": args.n_relax,
        "relax_steps": args.relax_steps,
        "fmax": args.fmax,
        "relax_cell": args.relax_cell,
        "device": args.device,
        "results": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fields = [
        "backend",
        "status",
        "candidate_count",
        "candidate_target",
        "screened_count",
        "selected_for_relaxation",
        "relaxed_count",
        "converged_count",
        "best_candidate_id",
        "best_energy_per_atom_ev",
        "best_converged",
        "formula",
        "num_atoms",
        "seconds",
        "returncode",
        "interpreter",
        "output_dir",
        "log",
        "error",
    ]
    with open(output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fields})

    lines = [
        "",
        "=" * 78,
        f"MLIP 掺杂测试完成：{len(rows)} 个后端",
        f"base={args.base_structure}",
        f"target={args.target_formula}  {args.host}->{args.dopant}",
        f"candidates={args.n_candidates}  relax_top={args.n_relax}",
        f"output={output}",
        "=" * 78,
    ]
    for row in rows:
        lines.append(
            f"{row.get('backend'):10s} {row.get('status'):7s} "
            f"candidates={row.get('candidate_count')}/"
            f"{row.get('candidate_target')} "
            f"screened={row.get('screened_count')} "
            f"relaxed={row.get('relaxed_count')}/{args.n_relax} "
            f"best={row.get('best_energy_per_atom_ev')} "
            f"error={row.get('error')}"
        )
    text = "\n".join(lines)
    print(text)
    (output / "run.log").write_text(text + "\n", encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(
        description="测试 MLIP 的掺杂生成、单点筛选和 Top-1 弛豫流程",
    )
    parser.add_argument(
        "--base-structure",
        default=str(DEFAULT_BASE),
        help="base CIF 结构",
    )
    parser.add_argument(
        "--target-formula",
        default=DEFAULT_TARGET,
        help="目标化学式",
    )
    parser.add_argument("--host", default="S", help="被替换元素")
    parser.add_argument("--dopant", default="O", help="掺杂元素")
    parser.add_argument(
        "--n-candidates",
        type=int,
        default=3,
        help="生成候选数",
    )
    parser.add_argument(
        "--n-relax",
        type=int,
        default=1,
        help="弛豫候选数；默认只弛豫单点能 Top-1",
    )
    parser.add_argument(
        "--relax-steps",
        type=int,
        default=5,
        help="每个结构的最大弛豫步数；冒烟测试默认 5",
    )
    parser.add_argument("--fmax", type=float, default=0.5)
    parser.add_argument(
        "--relax-cell",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="弛豫时是否优化晶胞",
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
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出目录",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="单个后端的墙钟超时秒数",
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="有后端失败时仍返回 0",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    base = Path(args.base_structure).expanduser()
    if not base.is_absolute():
        base = ROOT / base
    if not base.is_file():
        parser.error(f"base 结构不存在: {base}")
    args.base_structure = base.resolve()

    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    args.output_root = output
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    shutil.copy2(args.base_structure, output / "base_input.cif")

    rows = []
    for mlip in args.mlips:
        rows.append(run_backend(args, mlip))

    write_outputs(args, rows)
    failures = [row for row in rows if row.get("status") != "ok"]
    if failures and not args.allow_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

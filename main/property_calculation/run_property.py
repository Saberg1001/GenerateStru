#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单材料性质入口：确定一个 CIF，然后在同一进程内计算所选性质。

结构来源（任选其一，优先级从高到低）：
    1. ``--structure`` 直接给 CIF；
    2. ``--formula``：Materials Project 同化学式最低能相；
       （``--prefer-generated`` 时改为本地 ``best_structure.cif`` 优先）
    3. 本地结构生成输出 ``<root>/<formula>/best_structure.cif``；
    4. ``--generate``：调用 generate_stru.py 现场生成。

所有性质共用一个 MLIP（默认 CHGNet）做弛豫与能量，结果写到
``<output-dir>/<property>/<property>.json``。

用法：
    python main/property_calculation/run_property.py --structure my.cif \
        --properties ec gas thermo elastic msd

    python main/property_calculation/run_property.py --formula Li6PS5Cl \
        --properties elastic --mlip mace

    # 单性质时，-- 之后的参数原样传给该性质
    python main/property_calculation/run_property.py --structure my.cif \
        --properties msd -- --supercell 2 2 2 --steps 20000
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MAIN_DIR.parent
for _path in (SCRIPT_DIR, MAIN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import property_common as common
from mlip_env import ensure_mlip_env
from potentials import MLIP_CHOICES
from property_common import parse_structure, read_json, resolve_api_key  # noqa: F401  (re-exported)

PROPERTY_ALIASES = {
    "gas_stability": ("gas", "gas_stability", "o2", "co2", "h2o"),
    "ec_window": ("ec", "ec_window", "electrochemical_window", "electrochemical_stability"),
    "thermo_stability": ("thermo", "thermo_stability", "thermodynamic_stability",
                         "phase_stability", "formation_energy", "convex_hull"),
    "elastic": ("elastic", "youngs", "youngs_modulus", "mechanical_properties", "mechanics"),
    "msd": ("msd", "diffusion", "ionic_conductivity", "conductivity"),
}


def formula_dirname(formula: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.()+\-]+", "_", str(formula).strip())


# =============================================================================
# 结构解析
# =============================================================================

def mp_lookup(formula: str, api_key: str, out_dir: Path) -> Optional[Dict]:
    """MP 同化学式最低能相 -> 下载为 CIF。"""
    if not api_key:
        return None
    from mp_api.client import MPRester
    from pymatgen.core import Composition

    target = Composition(formula)
    try:
        entries = common.load_mp_entries(api_key, [str(el) for el in target.elements])
    except Exception as exc:
        print(f"  [MP] 查询失败: {type(exc).__name__}: {exc}")
        return None
    candidates = [e for e in entries if e.composition.reduced_formula == target.reduced_formula]
    if not candidates:
        print(f"  [MP] 没有与 {target.reduced_formula} 完全一致的相")
        return None
    chosen = min(candidates, key=lambda e: (e.energy_per_atom, str(e.entry_id)))
    print(f"  [MP] {len(candidates)} 个同化学式条目，选 {chosen.entry_id}")
    try:
        with MPRester(api_key) as mpr:
            structure = mpr.get_structure_by_material_id(str(chosen.entry_id))
    except Exception as exc:
        print(f"  [MP] 获取结构失败: {type(exc).__name__}: {exc}")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"structure_mp_{chosen.entry_id}.cif"
    structure.to(filename=str(path))
    return {"kind": "mp", "formula": target.reduced_formula, "structure": path,
            "mp_id": str(chosen.entry_id), "summary": {}}


def find_local(formula: str, roots: Sequence[Path]) -> Optional[Dict]:
    name = formula_dirname(formula)
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        candidates = [root / name / "best_structure.cif"]
        candidates += [p for p in root.rglob("best_structure.cif") if p.parent.name == name]
        candidates = [p for p in candidates if p.is_file()]
        if not candidates:
            continue
        path = min(candidates, key=lambda p: ("_stages" in p.parts, -p.stat().st_mtime))
        summary = read_json(path.parent / "summary.json")
        print(f"  [本地] 命中已有生成结构: {path}")
        return {"kind": "local", "formula": summary.get("target_formula") or formula,
                "structure": path, "summary": summary}
    return None


def find_base_in_tsv(formula: str) -> Optional[str]:
    for path in sorted((PROJECT_ROOT / "formula").glob("*.tsv")):
        try:
            with path.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if row.get("化学式") == formula and row.get("base"):
                        return row["base"].strip() or None
        except Exception:
            continue
    return None


def run_generation(formula: str, args: argparse.Namespace) -> Optional[Dict]:
    generation_dir = (
        Path(args.generation_dir).expanduser().resolve()
        if args.generation_dir
        else PROJECT_ROOT / "output" / "property_generated" / formula_dirname(formula)
    )
    cif_path = generation_dir / "best_structure.cif"
    result = {"kind": "generated", "formula": formula, "structure": cif_path}
    if cif_path.is_file() and not args.force_generate:
        print(f"  [生成] 复用已有结果: {cif_path}")
        return result
    base_formula = args.base_formula or find_base_in_tsv(formula)
    if not base_formula and not args.base_structure:
        print("  [生成] 缺少 base：请提供 --base-formula / --base-structure，或在 formula/*.tsv 中登记")
        return None
    command = [sys.executable, str(MAIN_DIR / "generate_stru.py"), "--target-formula", formula,
               "--output", str(generation_dir), "--mlip", args.generate_mlip]
    if base_formula:
        command += ["--base-formula", base_formula]
    if args.base_structure:
        command += ["--base-structure", args.base_structure]
    print("  [生成] " + " ".join(command), flush=True)
    if args.dry_run:
        return result
    if subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode != 0 or not cif_path.is_file():
        print("  [生成] 失败")
        return None
    return result


def resolve_structure(formula: str, args: argparse.Namespace, out_dir: Path) -> Optional[Dict]:
    roots = [Path(item) for item in (args.search_root or [MAIN_DIR / "output", PROJECT_ROOT / "output"])]
    local = find_local(formula, roots)
    if args.prefer_generated and local:
        return local
    resolved = mp_lookup(formula, resolve_api_key(), out_dir) or local
    if resolved is None and args.generate:
        resolved = run_generation(formula, args)
    return resolved


# =============================================================================
# 性质参数
# =============================================================================

def normalize_properties(names: Sequence[str]) -> List[str]:
    selected = []
    for name in names:
        key = str(name).strip().lower()
        for prop, aliases in PROPERTY_ALIASES.items():
            if key in aliases and prop not in selected:
                selected.append(prop)
    return selected


def requested_gases(names: Sequence[str], explicit: Optional[Sequence[str]]) -> List[str]:
    if explicit:
        return [str(gas).upper() for gas in explicit]
    gases = [str(n).upper() for n in names if str(n).upper() in ("O2", "CO2", "H2O")]
    return gases or ["O2", "CO2", "H2O"]


def property_arguments(prop: str, args: argparse.Namespace, gases: Sequence[str]) -> List[str]:
    command = ["--mlip", args.mlip, "--device", args.device]
    if args.model:
        command += ["--model", args.model]
    if args.no_relax:
        command.append("--no-relax")
    if prop == "gas_stability":
        command += ["--gases", *gases, "--temperature", str(args.gas_temperature)]
    elif prop == "elastic":
        command += ["--strain", str(args.elastic_strain)]
    elif prop == "msd":
        command += [
            "--temperature", str(args.msd_temperature),
            "--steps", str(args.msd_steps),
            "--equil-steps", str(args.msd_equil_steps),
            "--sample-interval", str(args.msd_sample_interval),
            "--ensemble", args.msd_ensemble,
        ]
        if args.msd_species:
            command += ["--species", *args.msd_species]
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="确定一个 CIF（直接给 / MP / 本地生成 / 现场生成）并计算所选性质",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--structure", default=None, help="输入 CIF，优先级最高")
    parser.add_argument("--formula", default=None, help="目标化学式（无 --structure 时用于找结构）")
    parser.add_argument("--properties", nargs="+", required=True,
                        help="ec / gas / o2 / co2 / h2o / thermo / elastic / msd")
    parser.add_argument("--output-dir", default=None, help="输出根目录；默认 results/<formula>")
    parser.add_argument("--mlip", default=common.DEFAULT_MLIP,
                        choices=[n for n in MLIP_CHOICES if n != "none"], help="性质计算 MLIP")
    parser.add_argument("--model", default=None, help="模型简称或权重路径")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument("--no-relax", action="store_true", help="跳过 MLIP 弛豫")
    parser.add_argument("--gases", nargs="+", default=None, choices=["O2", "CO2", "H2O"])
    parser.add_argument("--gas-temperature", type=float, default=300.0, help="气相稳定性温度 (K)")
    parser.add_argument("--elastic-strain", type=float, default=0.005, help="弹性应变幅度")
    parser.add_argument("--msd-temperature", type=float, default=600.0, help="MD 温度 (K)")
    parser.add_argument("--msd-steps", type=int, default=50000, help="MD 采样步数")
    parser.add_argument("--msd-equil-steps", type=int, default=2000, help="MD 平衡步数")
    parser.add_argument("--msd-sample-interval", type=int, default=10, help="MSD 记录间隔")
    parser.add_argument("--msd-ensemble", default="nvt", choices=["nvt", "npt", "nve"])
    parser.add_argument("--msd-species", nargs="+", default=None, help="MSD 跟踪元素")
    parser.add_argument("--search-root", action="append", default=None, help="查找已有生成结构的根目录")
    parser.add_argument("--prefer-generated", action="store_true", help="本地生成结构优先于 MP")
    parser.add_argument("--generate", action="store_true", help="MP/本地都没有时现场生成")
    parser.add_argument("--generate-mlip", default="mattersim", help="现场生成所用 MLIP")
    parser.add_argument("--base-formula", default=None, help="生成用 base 化学式")
    parser.add_argument("--base-structure", default=None, help="生成用 base 结构文件")
    parser.add_argument("--generation-dir", default=None, help="现场生成的结果目录")
    parser.add_argument("--force-generate", action="store_true", help="即使已有生成结果也重新生成")
    parser.add_argument("--dry-run", action="store_true", help="只解析结构并打印计划")
    return parser


def main() -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args()
    extra = extra[1:] if extra[:1] == ["--"] else extra
    props = normalize_properties(args.properties)
    if not props:
        parser.error("没有可识别的性质")
    if not args.structure and not args.formula:
        parser.error("请提供 --structure 或 --formula")
    if extra and len(props) > 1:
        parser.error("-- 之后的透传参数只支持单个性质")
    ensure_mlip_env(args.mlip)

    formula = args.formula or parse_structure(Path(args.structure)).composition.reduced_formula
    out_root = Path(args.output_dir or PROJECT_ROOT / "results" / formula_dirname(formula)).resolve()
    if args.structure:
        resolved = {"kind": "cif", "structure": Path(args.structure).expanduser().resolve()}
        if not resolved["structure"].is_file():
            parser.error(f"结构文件不存在: {resolved['structure']}")
    else:
        resolved = resolve_structure(formula, args, out_root)
        if resolved is None:
            print("没有找到可用结构：请用 --structure 提供 CIF，或 --generate --base-formula <base>",
                  file=sys.stderr)
            return 2
    print(f"[结构] {resolved['kind']}: {resolved['structure']}")
    print(f"[计划] {formula}: {', '.join(props)} | MLIP={args.mlip} | 输出 {out_root}")
    if args.dry_run:
        return 0

    gases = requested_gases(args.properties, args.gases)
    modules = {prop: __import__(prop) for prop in props}
    try:
        context = common.create_context(args, any(m.NEEDS_MP for m in modules.values()))
    except Exception as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        return 1
    failed = []
    for prop, module in modules.items():
        module_args = common.build_parser(module).parse_args(property_arguments(prop, args, gases) + extra)
        try:
            common.execute(module, resolved["structure"], out_root / prop, module_args, context, formula)
        except Exception as exc:
            print(f"[失败] {prop}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(prop)
    print(f"\n[完成] 成功 {len(props) - len(failed)}/{len(props)}" + (f"，失败: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

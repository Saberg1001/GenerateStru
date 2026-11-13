#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按化学式一键解析结构并调用性质计算。

解析优先级（默认）：

1. `--structure` 直接给结构 → 用它；
2. Materials Project 有完全同化学式的相 → 用能量最低的稳定多晶型；
3. 本地结构生成输出里已有该化学式 → 用 `<root>/<formula>/best_structure.cif`；
4. `--generate` 且给出/能推断 base → 调 `generate_stru.py` 生成；
5. 以上都没有 → 报错并提示上传 CIF 或指定 base。

然后调用对应的性质脚本：
    ec      -> ec_window_from_output.py
    gas     -> gas_stability_from_output.py
    thermo  -> thermo_stability_from_output.py
    elastic -> elastic_from_output.py
    msd     -> msd_from_output.py（含离子电导率）

用法：
    # MP 有 Li6PS5Cl，直接用 MP
    python main/property_calculation/run_property.py --formula Li6PS5Cl --property ec

    # MP 没有 Li5.7PS4.7Cl1.3，用已有生成结果或现场生成
    python main/property_calculation/run_property.py \
        --formula Li5.7PS4.7Cl1.3 --property elastic \
        --base-formula Li6PS5Cl --generate

    # 自己上传结构
    python main/property_calculation/run_property.py \
        --structure my.cif --property msd -- --temperature 600 --steps 20000

    # 只解析，不计算
    python main/property_calculation/run_property.py \
        --formula Li6PS5Cl --property ec --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from pymatgen.core import Structure
from pymatgen.io.cif import CifParser

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MAIN_DIR.parent
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))
from potentials import MLIP_CHOICES
for _path in (SCRIPT_DIR, MAIN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pymatgen.core import Composition

PROPERTY_SCRIPTS = {
    "ec": "ec_window_from_output.py",
    "gas": "gas_stability_from_output.py",
    "thermo": "thermo_stability_from_output.py",
    "elastic": "elastic_from_output.py",
    "msd": "msd_from_output.py",
}


def formula_dirname(formula: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.()+\-]+", "_", str(formula).strip())


def parse_structure(path: Path) -> Structure:
    if path.suffix.lower() in {".cif", ".mcif"}:
        parser = CifParser(str(path))
        if hasattr(parser, "parse_structures"):
            return parser.parse_structures(primitive=False)[0]
        return parser.get_structures()[0]
    return Structure.from_file(str(path))


def read_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except Exception:
        pass
    return os.environ.get("MP_API_KEY", "")


def mp_lookup(formula: str, api_key: str, out_dir: Path) -> Optional[Dict]:
    if not api_key:
        return None
    try:
        from mp_api.client import MPRester

        from gas_stability import _load_mp_entries
    except Exception:
        return None

    target = Composition(formula)
    try:
        entries = _load_mp_entries(
            api_key, [str(element) for element in target.elements]
        )
    except Exception as exc:
        print(f"  [MP] 查询失败: {type(exc).__name__}: {exc}")
        return None

    candidates = [
        entry
        for entry in entries
        if entry.composition.reduced_formula == target.reduced_formula
    ]
    if not candidates:
        print(f"  [MP] 没有与 {target.reduced_formula} 完全一致的相")
        return None

    chosen = min(candidates, key=lambda e: (e.energy_per_atom, str(e.entry_id)))
    print(
        f"  [MP] 找到 {len(candidates)} 个同化学式条目，"
        f"选 {chosen.entry_id} ({chosen.energy_per_atom:.4f} eV/atom)"
    )
    try:
        with MPRester(api_key) as mpr:
            structure = mpr.get_structure_by_material_id(str(chosen.entry_id))
    except Exception as exc:
        print(f"  [MP] 获取结构失败: {type(exc).__name__}: {exc}")
        return None
    if structure is None:
        print(f"  [MP] {chosen.entry_id} 没有可用结构")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    structure_file = out_dir / f"structure_mp_{chosen.entry_id}.cif"
    structure.to(filename=str(structure_file))
    return {
        "kind": "mp",
        "formula": target.reduced_formula,
        "structure": structure_file,
        "mp_id": str(chosen.entry_id),
        "energy_per_atom": float(chosen.energy_per_atom),
        "summary": {},
    }


def find_local(formula: str, roots: Sequence[Path]) -> Optional[Dict]:
    name = formula_dirname(formula)
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        direct = root / name / "best_structure.cif"
        candidates = [direct]
        candidates.extend(
            path
            for path in root.rglob("best_structure.cif")
            if path.parent.name == name
        )
        candidates = [path for path in candidates if path.is_file()]
        if not candidates:
            continue
        candidates.sort(
            key=lambda path: (
                "_stages" in path.parts,
                -path.stat().st_mtime,
            )
        )
        path = candidates[0]
        summary = read_json(path.parent / "summary.json")
        print(f"  [本地] 命中已有生成结构: {path}")
        return {
            "kind": "local",
            "formula": summary.get("target_formula") or formula,
            "structure": path,
            "summary": summary,
        }
    return None


def find_base_in_tsv(formula: str) -> Optional[str]:
    directory = PROJECT_ROOT / "formula"
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("*.tsv")):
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
    if cif_path.is_file() and not args.force_generate:
        print(f"  [生成] 复用已有结果: {cif_path}")
        return {
            "kind": "generated",
            "formula": formula,
            "structure": cif_path,
            "summary": read_json(generation_dir / "summary.json"),
        }

    base_formula = args.base_formula or find_base_in_tsv(formula)
    if not base_formula and not args.base_structure:
        print(
            "  [生成] 缺少 base：请提供 --base-formula / --base-structure，"
            "或在 formula/*.tsv 中登记该目标与其 base"
        )
        return None

    command = [
        sys.executable,
        str(MAIN_DIR / "generate_stru.py"),
        "--target-formula",
        formula,
        "--output",
        str(generation_dir),
        "--mlip",
        args.mlip,
    ]
    if args.model:
        command += ["--model", args.model]
    if args.base_formula:
        command += ["--base-formula", args.base_formula]
    elif base_formula:
        command += ["--base-formula", base_formula]
    if args.base_structure:
        command += ["--base-structure", args.base_structure]

    print("  [生成] " + " ".join(command), flush=True)
    if args.dry_run:
        return {
            "kind": "generated",
            "formula": formula,
            "structure": cif_path,
            "summary": {},
        }
    process = subprocess.run(command, cwd=str(PROJECT_ROOT))
    if process.returncode != 0:
        print(f"  [生成] 失败，exit={process.returncode}")
        return None
    if not cif_path.is_file():
        print(f"  [生成] 没有找到 {cif_path}")
        return None
    return {
        "kind": "generated",
        "formula": formula,
        "structure": cif_path,
        "summary": read_json(generation_dir / "summary.json"),
    }


def normalize_properties(names: Sequence[str]) -> List[str]:
    selected = []
    for name in names:
        key = str(name).strip().lower()
        if key in {"o2", "o2_stability", "co2", "co2_stability", "h2o", "h2o_stability"}:
            item = key.split("_")[0].upper()
        elif key in {
            "youngs", "youngs_modulus", "elastic",
            "mechanical_properties", "mechanics",
        }:
            item = "youngs"
        elif key in {"msd", "diffusion", "ionic_conductivity", "conductivity"}:
            item = "msd"
        elif key in {
            "ec", "ec_window", "electrochemical_window",
            "electrochemical_stability",
        }:
            item = "ec"
        elif key in {"gas", "gas_stability"}:
            item = "gas"
        elif key in {
            "thermo", "thermodynamic_stability", "phase_stability",
            "formation_energy", "convex_hull",
        }:
            item = "thermo"
        else:
            continue
        if item not in selected:
            selected.append(item)
    return selected


def load_request_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not args.config:
        return
    path = Path(args.config).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        parser.error(f"config 不存在: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        parser.error(f"读取 config 失败: {exc}")

    if data.get("formula"):
        args.formula = str(data["formula"])
    if data.get("structure"):
        args.structure = str(data["structure"])
    if data.get("properties"):
        args.properties = [str(item) for item in data["properties"]]
    if data.get("energy_source"):
        args.energy_source = str(data["energy_source"])
    if data.get("mlip"):
        args.mlip = str(data["mlip"])
    if data.get("model"):
        args.model = str(data["model"])

    conditions = data.get("conditions") or {}
    for key, attr, caster in (
        ("gas_temperature", "gas_temperature", float),
        ("msd_temperature", "msd_temperature", float),
        ("msd_steps", "msd_steps", int),
        ("msd_equil_steps", "msd_equil_steps", int),
        ("msd_sample_interval", "msd_sample_interval", int),
        ("elastic_strain", "elastic_strain", float),
        ("elastic_mlip", "elastic_mlip", str),
        ("msd_mlip", "msd_mlip", str),
        ("msd_ensemble", "msd_ensemble", str),
        ("msd_pressure_gpa", "msd_pressure_gpa", float),
        ("msd_charge", "msd_charge", float),
        ("msd_carrier_fraction", "msd_carrier_fraction", float),
        ("plots", "plots", bool),
    ):
        if key in conditions:
            setattr(args, attr, caster(conditions[key]))
    if "gas_pressures" in conditions:
        args.gas_pressures = {
            str(gas).upper(): float(value)
            for gas, value in dict(conditions["gas_pressures"]).items()
        }
    if "msd_species" in conditions:
        args.msd_species = [str(item) for item in conditions["msd_species"]]
    if "gases" in conditions:
        args.gases = [str(item).upper() for item in conditions["gases"]]


def _structure_command(
    args: argparse.Namespace, resolved: Dict, out_dir: Path, script_key: str
) -> List[str]:
    return [
        sys.executable,
        str(SCRIPT_DIR / PROPERTY_SCRIPTS[script_key]),
        "--structure",
        str(resolved["structure"]),
        "--output-dir",
        str(out_dir),
        "--formula",
        str(resolved["formula"]),
    ]


def _energy_source(args: argparse.Namespace, resolved: Dict) -> str:
    if args.energy_source:
        return str(args.energy_source)
    return "mp" if resolved["kind"] == "mp" else "auto"


def dispatch(
    args: argparse.Namespace,
    resolved: Dict,
    out_dir: Path,
    extra: Sequence[str],
) -> int:
    selected = args.properties
    gases = list(args.gases or [])
    if not gases:
        gases = [name for name in selected if name in {"O2", "CO2", "H2O"}]
    if "gas" in selected and not gases:
        gases = ["O2", "CO2", "H2O"]
    commands: List[List[str]] = []

    if gases:
        command = _structure_command(args, resolved, out_dir, "gas")
        command += [
            "--gases", *gases,
            "--temperature", str(args.gas_temperature),
            "--energy-source", _energy_source(args, resolved),
        ]
        for gas, value in (args.gas_pressures or {}).items():
            command += ["--pressure", f"{gas}={value}"]
        if args.plots:
            command.append("--plots")
        commands.append(command)

    if "youngs" in selected:
        command = _structure_command(args, resolved, out_dir, "elastic")
        command += [
            "--mlip", str(args.elastic_mlip or "chgnet"),
            "--strain", str(args.elastic_strain),
        ]
        if args.plots:
            command.append("--plots")
        commands.append(command)

    if "thermo" in selected:
        command = _structure_command(args, resolved, out_dir, "thermo")
        command += ["--energy-source", _energy_source(args, resolved)]
        commands.append(command)

    if "msd" in selected:
        command = _structure_command(args, resolved, out_dir, "msd")
        command += [
            "--mlip", str(args.msd_mlip or "chgnet"),
            "--temperature", str(args.msd_temperature),
            "--steps", str(args.msd_steps),
            "--equil-steps", str(args.msd_equil_steps),
            "--sample-interval", str(args.msd_sample_interval),
            "--ensemble", str(args.msd_ensemble),
            "--pressure-gpa", str(args.msd_pressure_gpa),
            "--charge", str(args.msd_charge),
            "--carrier-fraction", str(args.msd_carrier_fraction),
        ]
        if args.msd_species:
            command += ["--species", *[str(item) for item in args.msd_species]]
        if args.plots:
            command.append("--plots")
        commands.append(command)

    if "ec" in selected:
        command = _structure_command(args, resolved, out_dir, "ec")
        command += ["--energy-source", _energy_source(args, resolved)]
        commands.append(command)

    if extra:
        if len(commands) == 1:
            commands[0] += list(extra)
        else:
            print("  [提示] 多性质模式下忽略 -- 之后的参数；请用 --config conditions 指定。")

    exit_code = 0
    for command in commands:
        print("\n[调用] " + " ".join(command), flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=str(PROJECT_ROOT)).returncode
        if result != 0:
            exit_code = result
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按化学式解析结构（MP/本地生成/现场生成/CIF）并调用性质计算",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--formula", default=None, help="目标化学式")
    parser.add_argument(
        "--property",
        default=None,
        choices=list(PROPERTY_SCRIPTS),
        help="单个性质（兼容旧用法）；多个性质请用 --properties",
    )
    parser.add_argument(
        "--properties",
        nargs="+",
        default=None,
        help=(
            "一次计算多个性质，例如 --properties o2 co2 youngs msd；"
            "也支持 phase_stability / formation_energy / ionic_conductivity"
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="性质请求 JSON：{formula, structure, properties, conditions}",
    )
    parser.add_argument(
        "--structure",
        default=None,
        help="直接提供结构文件（CIF/POSCAR 等），优先级最高",
    )
    parser.add_argument("--output-dir", default=None, help="性质结果输出目录")
    parser.add_argument(
        "--search-root",
        action="append",
        default=None,
        help="查找已有生成结构的根目录，可重复；默认 main/output 和 output",
    )
    parser.add_argument(
        "--prefer-generated",
        action="store_true",
        help="优先使用本地生成结构，而不是 MP",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="MP/本地都没有时，调用 generate_stru.py 现场生成",
    )
    parser.add_argument("--base-formula", default=None, help="生成用 base 化学式")
    parser.add_argument("--base-structure", default=None, help="生成用 base 结构文件")
    parser.add_argument(
        "--generation-dir",
        default=None,
        help="现场生成的结果目录；默认 output/property_generated/<formula>",
    )
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help="即使已有生成结果也重新生成",
    )
    parser.add_argument(
        "--mlip",
        default="mattersim",
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="仅结构生成使用；性质计算默认 CHGNet（elastic 用 --elastic-mlip，msd 用 --msd-mlip）",
    )
    parser.add_argument("--model", default=None, help="模型简称或权重路径")
    parser.add_argument(
        "--energy-source",
        default=None,
        choices=["auto", "generated", "mp", "chgnet", "mace"],
        help="覆盖 EC/gas 的目标相能量来源；默认 MP 命中用 mp，否则 auto",
    )
    parser.add_argument("--gas-temperature", type=float, default=300.0, help="气体稳定性温度 (K)")
    parser.add_argument("--gas-pressures", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--msd-temperature", type=float, default=600.0, help="MSD 温度 (K)")
    parser.add_argument("--msd-steps", type=int, default=10000, help="MSD 采样步数")
    parser.add_argument("--msd-equil-steps", type=int, default=1000, help="MSD 平衡步数")
    parser.add_argument("--msd-sample-interval", type=int, default=10, help="MSD 记录间隔")
    parser.add_argument("--msd-species", nargs="+", default=None, help="MSD 跟踪元素")
    parser.add_argument(
        "--gases",
        nargs="+",
        default=None,
        choices=["O2", "CO2", "H2O"],
        help="气相稳定性包含的气体；默认全部",
    )
    parser.add_argument("--elastic-strain", type=float, default=0.005, help="弹性应变幅度")
    parser.add_argument(
        "--elastic-mlip",
        default="chgnet",
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="弹性计算 MLIP（默认 CHGNet）",
    )
    parser.add_argument(
        "--msd-mlip",
        default="chgnet",
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="MSD 计算 MLIP（默认 CHGNet）",
    )
    parser.add_argument(
        "--msd-ensemble",
        default="nvt",
        choices=["nvt", "npt", "nve"],
        help="MSD 系综",
    )
    parser.add_argument("--msd-pressure-gpa", type=float, default=0.0, help="NPT 压力 (GPa)")
    parser.add_argument("--msd-charge", type=float, default=1.0, help="载流子电荷数")
    parser.add_argument(
        "--msd-carrier-fraction",
        type=float,
        default=1.0,
        help="参与导电的载流子比例",
    )
    parser.add_argument("--plots", action="store_true", help="导出性质图")
    parser.add_argument("--dry-run", action="store_true", help="只打印解析和调用命令")
    return parser


def main() -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args()
    extra = list(extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    load_request_config(args, parser)
    if args.properties is None and args.property:
        args.properties = [args.property]
    if not args.properties:
        parser.error("请提供 --property、--properties 或 --config")
    args.properties = normalize_properties(args.properties)
    if not args.properties:
        parser.error("没有可识别的性质")

    if not args.formula and not args.structure:
        parser.error("请提供 --formula 或 --structure")
    if any(name in {"O2", "CO2", "H2O"} for name in args.properties) and args.energy_source == "mace":
        parser.error("--energy-source mace 只支持 EC 窗口")

    formula = args.formula
    if formula is None:
        path = Path(args.structure).expanduser().resolve()
        formula = parse_structure(path).composition.reduced_formula

    safe_formula = formula_dirname(formula)
    default_dir = "properties" if len(args.properties) > 1 else args.properties[0].lower()
    out_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else PROJECT_ROOT / "results" / safe_formula / default_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[解析] formula={formula}, properties={','.join(args.properties)}, "
        f"output={out_dir}",
        flush=True,
    )

    resolved: Optional[Dict] = None
    if args.structure:
        structure_path = Path(args.structure).expanduser().resolve()
        if not structure_path.is_file():
            print(f"结构文件不存在: {structure_path}", file=sys.stderr)
            return 2
        summary = read_json(structure_path.parent / "summary.json")
        resolved = {
            "kind": "cif",
            "formula": formula,
            "structure": structure_path,
            "summary": summary,
        }
    else:
        api_key = resolve_api_key()
        roots = args.search_root or [
            str(MAIN_DIR / "output"),
            str(PROJECT_ROOT / "output"),
        ]
        local_result = find_local(formula, [Path(item) for item in roots])
        mp_result = None
        if args.prefer_generated and local_result is not None:
            resolved = local_result
        else:
            mp_result = mp_lookup(formula, api_key, out_dir)
            if args.prefer_generated:
                resolved = local_result or mp_result
            else:
                resolved = mp_result or local_result
                if mp_result is not None and local_result is not None:
                    print(
                        "  [提示] 本地也有生成结果；如需优先使用请加 --prefer-generated"
                    )

        if resolved is None and args.generate:
            resolved = run_generation(formula, args)

        if resolved is None:
            print(
                "\n没有找到可用结构。请任选一种方式：\n"
                "  1) --structure your.cif 上传结构\n"
                "  2) --generate --base-formula <base> 现场生成\n"
                "  3) 先运行 generate_stru.py，把结果放到 --search-root 下",
                file=sys.stderr,
            )
            return 2

    print(
        f"[使用] source={resolved['kind']}, structure={resolved['structure']}"
        + (f", mp_id={resolved.get('mp_id')}" if resolved.get("mp_id") else ""),
        flush=True,
    )
    return dispatch(args, resolved, out_dir, extra)


if __name__ == "__main__":
    raise SystemExit(main())

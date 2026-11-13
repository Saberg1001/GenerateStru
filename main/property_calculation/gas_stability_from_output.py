#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 generate_stru / batch_generate 的输出接续到 O2/CO2/H2O 气氛稳定性计算。

读取结构生成流程的产物：
    <output-root>/<target-formula>/best_structure.cif
    <output-root>/<target-formula>/summary.json

对每个目标调用 gas_stability.analyze_gas_stability，结果写回该目标目录：

    <target-dir>/gas_stability.json
    <target-dir>/gas_stability_<formula>_summary.png   (性质汇总表，默认生成)
    <target-dir>/gas_stability_<formula>.png   (--plots)

并在运行根目录汇总：

    <output-root>/gas_stability_summary.csv

用法：
    python main/property_calculation/gas_stability_from_output.py \
        --root main/output/LPSC-exp/mattersim-1M

    # 单个结构
    python main/property_calculation/gas_stability_from_output.py \
        --structure output/LPSC-exp/mattersim-1M/Li5.7PS4.7Cl1.3/best_structure.cif

    # 生成结束后自动接续（batch_generate）
    python main/batch_generate.py --profile profiles/LPSC-exp.jsonc --gas-stability
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=FutureWarning, module="google.api_core")
warnings.filterwarnings("ignore", message="Using UFloat objects.*")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pymatgen.core.structure import Structure
from pymatgen.io.cif import CifParser

from gas_stability import (
    DEFAULT_PRESSURES,
    SUPPORTED_GASES,
    analyze_gas_stability,
    format_open_system_reaction,
)
from plot_fonts import use_cjk_font


def load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except Exception:
        pass


def read_json(path: Path) -> Dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_json(path: Path, payload: Dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def parse_structure(path: Path) -> Structure:
    parser = CifParser(str(path))
    if hasattr(parser, "parse_structures"):
        return parser.parse_structures(primitive=False)[0]
    return parser.get_structures()[0]


def safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return cleaned or "target"


def resolve_api_key(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    return os.environ.get("MP_API_KEY", "")


def discover_targets(roots: Sequence[Path], include_stages: bool) -> List[Dict]:
    patterns = ["summary.json", "*/summary.json", "*/*/summary.json"]
    if include_stages:
        patterns.append("_stages/*/*/summary.json")

    seen = set()
    targets: List[Dict] = []
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            print(f"[扫描] 跳过不存在的目录: {root}", file=sys.stderr)
            continue
        for pattern in patterns:
            for summary_path in sorted(root.glob(pattern)):
                target_dir = summary_path.parent.resolve()
                cif_path = target_dir / "best_structure.cif"
                if not cif_path.is_file() or target_dir in seen:
                    continue
                seen.add(target_dir)
                summary = read_json(summary_path)
                targets.append(
                    {
                        "dir": target_dir,
                        "formula": str(summary.get("target_formula") or target_dir.name),
                        "cif": cif_path,
                        "summary": summary,
                    }
                )
    return targets


def resolve_total_energy(
    summary: Dict,
    structure: Structure,
    source: str,
    api_key: str,
    explicit_structure: bool = False,
) -> Tuple[float, str, str]:
    from gas_stability import _load_mp_entries

    if source == "auto":
        if summary.get("best_energy_ev") is not None or summary.get("best_energy_per_atom_ev") is not None:
            source = "generated"
        else:
            elements = [str(element) for element in structure.composition.elements]
            entries = _load_mp_entries(api_key, elements)
            if (
                not explicit_structure
                and not summary.get("explicit_structure")
                and any(
                    entry.composition.reduced_formula
                    == structure.composition.reduced_formula
                    for entry in entries
                )
            ):
                source = "mp"
            else:
                source = "chgnet"
        print(f"  [能量来源] auto -> {source}")

    if source == "generated":
        total = summary.get("best_energy_ev")
        e_per_atom = summary.get("best_energy_per_atom_ev")
        if total is None and e_per_atom is None:
            raise ValueError(
                "summary.json 中没有 best_energy_ev / best_energy_per_atom_ev，"
                "请改用 --energy-source chgnet 或 mp"
            )
        if total is None:
            total = float(e_per_atom) * len(structure)
        return (
            float(total),
            f"generate_stru MLIP ({summary.get('mlip') or 'unknown'})",
            source,
        )
    if source == "chgnet":
        from gas_stability import _engine

        total = float(_engine.calculate_energy(structure)["energy"]) * len(structure)
        return total, "CHGNet 0K single point", source
    if source == "mp":
        elements = [str(element) for element in structure.composition.elements]
        entries = _load_mp_entries(api_key, elements)
        candidates = [
            entry
            for entry in entries
            if entry.composition.reduced_formula
            == structure.composition.reduced_formula
        ]
        if not candidates:
            raise ValueError(
                f"MP 中没有与 {structure.composition.reduced_formula} 完全一致的相"
            )
        match = min(candidates, key=lambda e: (e.energy_per_atom, str(e.entry_id)))
        return (
            float(match.energy_per_atom) * len(structure),
            f"Materials Project ({match.entry_id})",
            source,
        )
    raise ValueError(f"未知 energy source: {source}")


def parse_pressure_items(items: Optional[Sequence[str]]) -> Dict[str, float]:
    pressures: Dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--pressure 需要 GAS=atm 形式: {item}")
        gas, value = item.split("=", 1)
        gas = gas.strip().upper()
        if gas not in SUPPORTED_GASES:
            raise ValueError(f"不支持的气体 {gas}, 仅支持 {list(SUPPORTED_GASES)}")
        pressures[gas] = float(value)
    return pressures


def plot_gas_stability_table(result: Dict, formula: str, prefix: str) -> str:
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_cjk_font()

    def number(value, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "N/A"

    gases = result.get("gases") or {}
    tolerance = result.get("tolerance_eV_per_atom")

    rows = []
    products_rows = []
    for gas in ("O2", "CO2", "H2O"):
        data = gases.get(gas)
        if not isinstance(data, dict):
            continue
        if data.get("error"):
            rows.append([gas, "—", "—", "—", "计算失败"])
            products_rows.append([gas, str(data.get("error"))])
            continue

        is_open = gas == "O2"
        ensemble = "开放 (μ_O 固定)" if is_open else "闭系伪二元"
        metric = "分解能" if is_open else "反应能"
        value = (
            data.get("e_above_hull_eV_per_atom")
            if is_open
            else data.get("reaction_energy_eV_per_atom")
        )
        stable = bool(data.get("stable"))
        numeric = None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            pass

        if stable:
            verdict = "稳定（在容差内）"
        elif is_open:
            verdict = (
                "强氧化分解"
                if numeric is not None and numeric > 1.0
                else "氧化分解"
            )
        elif gas == "CO2":
            verdict = (
                "强碳化反应"
                if numeric is not None and numeric < -1.0
                else "碳化反应"
            )
        else:
            verdict = (
                "强水解反应"
                if numeric is not None and numeric < -1.0
                else "水解反应"
            )

        rows.append([gas, ensemble, metric, number(value), verdict])
        reaction = str(data.get("reaction") or "")
        if not reaction and is_open:
            reaction = format_open_system_reaction(
                str(result.get("formula") or formula),
                data.get("decomposition") or {},
            )
        products_rows.append([gas, reaction or "无反应"])

    fig = plt.figure(figsize=(13.0, 8.2))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.35)
    ax_main = fig.add_subplot(grid[0])
    ax_main.axis("off")
    ax_products = fig.add_subplot(grid[1])
    ax_products.axis("off")

    fig.suptitle(
        f"气相稳定性 — {formula}",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )
    pressures = result.get("pressures_atm") or {}
    pressure_text = ", ".join(
        f"{gas} {number(value, 3)} atm" for gas, value in pressures.items()
    )
    fig.text(
        0.5,
        0.925,
        "T = {temperature} K | {pressures} | 能量来源: {source} | 容差: {tolerance} eV/atom".format(
            temperature=number(result.get("temperature_K"), 1),
            pressures=pressure_text,
            source=result.get("energy_source", "N/A"),
            tolerance=number(tolerance, 3),
        ),
        ha="center",
        fontsize=10,
        color="#555555",
    )

    ax_main.set_title("气固热力学稳定性", fontsize=13, pad=8)
    table = ax_main.table(
        cellText=rows,
        colLabels=["气体", "系综", "指标", "数值 (eV/atom)", "判定"],
        colWidths=[0.09, 0.22, 0.22, 0.17, 0.30],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.90],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    ax_products.set_title("分解产物 / 反应方程式", fontsize=13, pad=8)
    products = ax_products.table(
        cellText=[
            [row[0], textwrap.fill(row[1], width=110)] for row in products_rows
        ],
        colLabels=["气体", "反应方程式"],
        colWidths=[0.09, 0.91],
        cellLoc="left",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.92],
    )
    products.auto_set_font_size(False)
    products.set_fontsize(10.5)

    for current, name in ((table, "main"), (products, "products")):
        for (row, column), cell in current.get_celld().items():
            cell.set_edgecolor("#d5d8dc")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#f4f6f7")
            if name == "main" and row > 0 and column == 4:
                verdict = str(cell.get_text().get_text())
                color = "#1e8449" if verdict.startswith("稳定") else "#c0392b"
                cell.set_text_props(color=color, fontweight="bold")
            if name == "main" and row > 0 and column == 3:
                cell.set_text_props(fontweight="bold")
            if name == "products" and row > 0 and column == 1:
                text = cell.get_text()
                text.set_ha("left")
                text.set_position((0.02, 0.5))

    path = f"{prefix}_summary.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def run_one(target: Dict, args: argparse.Namespace, api_key: str) -> Dict:
    cif_path: Path = target["cif"]
    out_dir: Path = target["dir"]
    formula = target["formula"]
    summary = target["summary"]

    print(f"\n{'=' * 70}")
    print(f"[目标] {formula}")
    print(f"  结构: {cif_path}")

    structure = parse_structure(cif_path)
    total_energy, energy_note, source = resolve_total_energy(
        summary,
        structure,
        args.energy_source,
        api_key,
        getattr(args, "explicit_structure", False),
    )
    print(
        f"  能量基准: {total_energy / len(structure):.4f} eV/atom ({energy_note})"
        f" | 气体: {','.join(args.gases)} @ {args.temperature:.0f}K"
    )

    prefix = out_dir / f"gas_stability_{safe_name(formula)}"
    result = analyze_gas_stability(
        symbols=[str(site.specie) for site in structure],
        positions=structure.cart_coords.tolist(),
        cell=structure.lattice.matrix.tolist(),
        total_energy=total_energy,
        gases=args.gases,
        temperature=args.temperature,
        pressures=args.pressures,
        make_plot=args.plots,
        output_prefix=str(prefix) if args.plots else None,
        tolerance=args.tolerance,
        api_key=api_key,
    )

    if "error" in result:
        raise RuntimeError(result["error"])

    result["structure_file"] = str(cif_path)
    result["energy_note"] = energy_note
    result["energy_source"] = source
    try:
        table_path = plot_gas_stability_table(result, formula, str(prefix))
        result["summary_table_png"] = table_path
        print(f"  [表格] {table_path}")
    except Exception as exc:
        print(f"  [表格] 生成失败(不影响结果): {exc}")
    write_json(out_dir / "gas_stability.json", result)
    print(f"  [输出] {out_dir / 'gas_stability.json'}")

    row = {
        "formula": formula,
        "status": "done",
        "energy_source": source,
        "energy_per_atom_ev": round(total_energy / len(structure), 6),
        "output_dir": str(out_dir),
        "error": "",
    }
    for gas in args.gases:
        data = result.get("gases", {}).get(gas, {})
        row[f"{gas}_stable"] = data.get("stable")
        if gas == "O2":
            row[f"{gas}_e_above_hull"] = data.get("e_above_hull_eV_per_atom")
        else:
            row[f"{gas}_reaction_energy"] = data.get("reaction_energy_eV_per_atom")

    failed_gases = [
        gas for gas in args.gases
        if "error" in (result.get("gases", {}).get(gas) or {})
    ]
    row["status"] = "failed" if failed_gases else "done"
    row["error"] = "; ".join(
        f"{gas}: {result['gases'][gas]['error']}" for gas in failed_gases
    )

    for gas, data in result.get("gases", {}).items():
        if "error" in data:
            print(f"  [{gas}] 失败: {data['error']}")
            continue
        if gas == "O2":
            print(
                f"  [O2] E_above_hull={data.get('e_above_hull_eV_per_atom')} eV/atom, "
                f"{'稳定' if data.get('stable') else '不稳定'}"
            )
        else:
            print(
                f"  [{gas}] 反应能={data.get('reaction_energy_eV_per_atom')} eV/atom, "
                f"{'稳定' if data.get('stable') else '不稳定'} | {data.get('reaction')}"
            )
    if result.get("plot"):
        print(f"  [图表] {result['plot']}")
    return row


def write_summary(rows: Sequence[Dict], gases: Sequence[str], path: Path) -> None:
    fields = [
        "formula", "status", "energy_source", "energy_per_atom_ev",
        *[f"{gas}_stable" for gas in gases],
        *[
            f"{gas}_{'e_above_hull' if gas == 'O2' else 'reaction_energy'}"
            for gas in gases
        ],
        "output_dir", "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    print(f"\n[汇总] {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从 generate_stru/batch_generate 的 best_structure.cif 批量计算气体稳定性",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="结构生成输出根目录，可重复；例如 main/output/LPSC-exp/mattersim-1M",
    )
    parser.add_argument(
        "--structure",
        "--cif",
        dest="structure",
        default=None,
        help="单个结构文件（CIF/POSCAR 等）；提供后忽略 --root 扫描",
    )
    parser.add_argument("--formula", default=None, help="单个结构的化学式标签")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="单结构模式的输出目录；默认写到结构文件所在目录",
    )
    parser.add_argument("--only", nargs="+", default=None, help="只计算这些目标化学式")
    parser.add_argument(
        "--energy-source",
        default="auto",
        choices=["auto", "generated", "chgnet", "mp"],
        help=(
            "目标相能量来源: auto=有 summary 用 generated，否则 MP 有同化学式用 mp，"
            "再否则 chgnet; generated=summary.json 的 MLIP 能量; "
            "chgnet=CHGNet 单点能; mp=Materials Project 同化学式条目"
        ),
    )
    parser.add_argument(
        "--gases",
        nargs="+",
        default=["O2", "CO2", "H2O"],
        choices=list(SUPPORTED_GASES),
        help="要评估的气体",
    )
    parser.add_argument("--temperature", type=float, default=300.0, help="温度 (K)")
    parser.add_argument(
        "--pressure",
        action="append",
        default=None,
        metavar="GAS=ATM",
        help=(
            "分压覆盖，可重复，例如 --pressure O2=0.21 --pressure H2O=0.03；"
            f"默认 {DEFAULT_PRESSURES}"
        ),
    )
    parser.add_argument("--tolerance", type=float, default=0.05, help="判稳容差 (eV/atom)")
    parser.add_argument("--api-key", default=None, help="MP API key；默认读 MP_API_KEY/.env")
    parser.add_argument("--plots", action="store_true", help="导出气体稳定性柱状图")
    parser.add_argument("--include-stages", action="store_true", help="同时扫描 _stages 中间结构")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标")
    parser.add_argument("--skip-existing", action="store_true", help="已有 gas_stability.json 的目标跳过")
    parser.add_argument("--summary-out", default=None, help="汇总 CSV 路径")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.explicit_structure = bool(args.structure)
    load_env()
    api_key = resolve_api_key(args.api_key)
    if not api_key:
        print("缺少 MP API key：请设置 MP_API_KEY 或传 --api-key", file=sys.stderr)
        return 2
    try:
        args.pressures = parse_pressure_items(args.pressure)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    roots: List[Path]
    if args.structure:
        structure_path = Path(args.structure).expanduser().resolve()
        if not structure_path.is_file():
            print(f"结构文件不存在: {structure_path}", file=sys.stderr)
            return 2
        structure = parse_structure(structure_path)
        out_dir = (
            Path(args.output_dir).expanduser().resolve()
            if args.output_dir
            else structure_path.parent
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = read_json(structure_path.parent / "summary.json")
        targets = [
            {
                "dir": out_dir,
                "formula": args.formula
                or summary.get("target_formula")
                or structure.composition.reduced_formula,
                "cif": structure_path,
                "summary": summary,
            }
        ]
        roots = [out_dir]
    else:
        if args.output_dir:
            print("--output-dir 只能与 --structure/--cif 一起使用", file=sys.stderr)
            return 2
        roots = [Path(item) for item in (args.root or ["output"])]
        targets = discover_targets(roots, args.include_stages)
        if args.only:
            wanted = {item.strip() for item in args.only}
            targets = [t for t in targets if t["formula"] in wanted or t["dir"].name in wanted]
        if args.skip_existing:
            targets = [t for t in targets if not (t["dir"] / "gas_stability.json").is_file()]
        if args.limit:
            targets = targets[: args.limit]

    if not targets:
        if args.skip_existing:
            print("所有目标都已有 gas_stability.json，跳过")
            return 0
        print("没有找到可处理的目标（需要 summary.json + best_structure.cif）", file=sys.stderr)
        return 2

    print(f"[规划] 共 {len(targets)} 个目标，气体={args.gases}, 温度={args.temperature}K")
    rows: List[Dict] = []
    for index, target in enumerate(targets, start=1):
        print(f"\n[{index}/{len(targets)}] {target['formula']}")
        try:
            rows.append(run_one(target, args, api_key))
        except Exception as exc:
            print(f"  [失败] {type(exc).__name__}: {exc}", file=sys.stderr)
            rows.append(
                {
                    "formula": target["formula"],
                    "status": "failed",
                    "energy_source": args.energy_source,
                    "energy_per_atom_ev": None,
                    "output_dir": str(target["dir"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if args.summary_out:
        summary_path = Path(args.summary_out).expanduser()
    else:
        summary_path = Path(roots[0]).expanduser().resolve() / "gas_stability_summary.csv"
    write_summary(rows, args.gases, summary_path)

    ok = sum(1 for row in rows if row["status"] == "done")
    print(f"[完成] done={ok} 其他={len(rows) - ok} 总计={len(rows)}")
    return 0 if rows and ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

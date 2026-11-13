#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""计算形成能与相稳定性（凸包分析）。

读取结构生成流程的产物：
    <output-root>/<target-formula>/best_structure.cif
    <output-root>/<target-formula>/summary.json

或直接输入结构 / 化学式。输出：
    <target-dir>/thermo_stability.json
    <root>/thermo_stability_summary.csv

指标：
    formation_energy_eV_per_atom
        E_target/N - Σ x_i μ_i，元素参考来自 MP GGA_GGA+U。
    e_above_hull_eV_per_atom
        目标相到 MP 凸包的能量距离；<= tolerance 视为稳定。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Composition
from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.entries.computed_entries import ComputedEntry
from pymatgen.io.cif import CifParser

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gas_stability import _engine, _extract_element_refs, _load_mp_entries
from plot_fonts import use_cjk_font


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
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
    if path.suffix.lower() in {".cif", ".mcif"}:
        parser = CifParser(str(path))
        if hasattr(parser, "parse_structures"):
            return parser.parse_structures(primitive=False)[0]
        return parser.get_structures()[0]
    return Structure.from_file(str(path))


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


def resolve_energy(
    summary: Dict,
    structure: Structure,
    entries: Sequence[ComputedEntry],
    source: str,
    api_key: str,
    explicit_structure: bool,
) -> Tuple[float, str, str]:
    comp = structure.composition
    if source == "auto":
        if summary.get("best_energy_ev") is not None or summary.get("best_energy_per_atom_ev") is not None:
            source = "generated"
        elif (
            not explicit_structure
            and not summary.get("explicit_structure")
            and any(
                entry.composition.reduced_formula == comp.reduced_formula
                for entry in entries
            )
        ):
            source = "mp"
        else:
            source = "chgnet"

    if source == "generated":
        total = summary.get("best_energy_ev")
        e_per_atom = summary.get("best_energy_per_atom_ev")
        if total is None and e_per_atom is None:
            raise ValueError("summary.json 没有能量，请用 --energy-source mp/chgnet")
        if total is None:
            total = float(e_per_atom) * len(structure)
        return float(total), f"generate_stru MLIP ({summary.get('mlip') or 'unknown'})", source

    if source == "mp":
        candidates = [
            entry for entry in entries
            if entry.composition.reduced_formula == comp.reduced_formula
        ]
        if not candidates:
            raise ValueError(f"MP 中没有与 {comp.reduced_formula} 完全一致的相")
        match = min(candidates, key=lambda e: (e.energy_per_atom, str(e.entry_id)))
        return (
            float(match.energy_per_atom) * len(structure),
            f"Materials Project ({match.entry_id})",
            source,
        )

    if source == "chgnet":
        total = float(_engine.calculate_energy(structure)["energy"]) * len(structure)
        return total, "CHGNet 0K single point", source

    raise ValueError(f"未知 energy source: {source}")


_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_CN_NUMBER = {1: "单", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八"}


def _pretty_formula(text: str) -> str:
    return str(text).translate(_SUBSCRIPT)


def _decomposition_path(payload: Dict) -> str:
    decomposition = payload.get("decomposition") or {}
    formula = str(payload.get("formula") or "")
    try:
        target_atoms = Composition(formula).num_atoms
    except Exception:
        target_atoms = 0
    terms = []
    for name, amount in decomposition.items():
        try:
            product_atoms = Composition(name).num_atoms
            moles = float(amount) * target_atoms / product_atoms
        except Exception:
            continue
        if moles <= 1e-6:
            continue
        if name == formula:
            continue
        coefficient = f"{moles:.3f}".rstrip("0").rstrip(".")
        terms.append(f"{coefficient} × {_pretty_formula(name)}")
    if not terms:
        return "无分解（目标相在凸包上）"
    return " + ".join(terms) + "（每 1 个目标化学式）"


def plot_thermo_stability_table(payload: Dict, formula: str, prefix: str) -> str:
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_cjk_font()

    def number(value, digits: int = 4) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "N/A"

    e_hull = payload.get("e_above_hull_eV_per_atom")
    tolerance = payload.get("tolerance_eV_per_atom")
    if e_hull is None:
        verdict = "无法判定（凸包计算失败）"
    elif float(e_hull) <= 1e-3:
        verdict = "稳定（位于凸包上）"
    elif tolerance is not None and float(e_hull) <= float(tolerance):
        verdict = "亚稳态（接近凸包，近似稳定）"
    else:
        verdict = "不稳定（会分解为竞争相）"

    try:
        symbols = [str(element) for element in Composition(payload["formula"]).elements]
    except Exception:
        symbols = []
    system = "–".join(symbols) if symbols else "N/A"
    if symbols:
        count = _CN_NUMBER.get(len(symbols), str(len(symbols)))
        system = f"{system} {count}元系"

    rows = [
        ["化学式", _pretty_formula(formula)],
        ["形成能", f"{number(payload.get('formation_energy_eV_per_atom'))} eV/atom"],
        ["Energy Above Hull", f"{number(e_hull)} eV/atom"],
        ["稳定性判定", verdict],
        ["分解路径", _decomposition_path(payload)],
        ["竞争相体系", system],
    ]

    fig = plt.figure(figsize=(11.5, 6.8))
    ax = fig.add_subplot(111)
    ax.axis("off")
    fig.suptitle(
        f"热力学相稳定性 — {_pretty_formula(formula)}",
        fontsize=16,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "能量来源: {source} | 目标相能量: {note} | 容差: {tolerance} eV/atom".format(
            source=payload.get("energy_source", "N/A"),
            note=payload.get("energy_note", "N/A"),
            tolerance=number(tolerance, 3),
        ),
        ha="center",
        fontsize=10,
        color="#555555",
    )

    table = ax.table(
        cellText=[[label, textwrap.fill(value, width=70)] for label, value in rows],
        colLabels=["指标", "数值"],
        colWidths=[0.24, 0.76],
        cellLoc="left",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d5d8dc")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold", ha="center")
        else:
            if row % 2 == 0:
                cell.set_facecolor("#f4f6f7")
            text = cell.get_text()
            text.set_ha("left")
            text.set_position((0.03, 0.5))
            if column == 0:
                text.set_fontweight("bold")
            if column == 1 and row == 4:
                color = (
                    "#1e8449"
                    if verdict.startswith("稳定")
                    else "#b7950b"
                    if verdict.startswith("亚稳态")
                    else "#c0392b"
                )
                text.set_color(color)
                text.set_fontweight("bold")

    path = f"{prefix}_summary.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def run_one(
    target: Dict,
    args: argparse.Namespace,
    api_key: str,
    entries_cache: Dict[Tuple[str, ...], List[ComputedEntry]],
) -> Dict:
    cif_path: Path = target["cif"]
    out_dir: Path = target["dir"]
    formula = target["formula"]
    summary = target["summary"]

    print(f"\n{'=' * 70}")
    print(f"[目标] {formula}")
    print(f"  结构: {cif_path}")

    structure = parse_structure(cif_path)
    # Oxidized CIF species must be neutral Elements for MP queries and PhaseDiagram.
    comp = structure.composition.element_composition
    elements = tuple(sorted(str(el) for el in comp.elements))
    if elements not in entries_cache:
        print(f"  [MP] 拉取竞争相: {'-'.join(elements)}")
        entries_cache[elements] = _load_mp_entries(api_key, list(elements))
    entries = list(entries_cache[elements])
    if not entries:
        raise ValueError(f"MP 竞争相为空 (chemsys {'-'.join(elements)})")

    total_energy, energy_note, source = resolve_energy(
        summary,
        structure,
        entries,
        args.energy_source,
        api_key,
        getattr(args, "explicit_structure", False),
    )
    target_entry = ComputedEntry(
        composition=comp,
        energy=total_energy,
        entry_id="thermo_target",
        correction=0.0,
    )

    refs, missing = _extract_element_refs(entries, [str(el) for el in comp.elements])
    if missing:
        raise ValueError(f"MP 缺少单质参考相: {missing}")

    n_atoms = comp.num_atoms
    reference_sum = sum(
        float(comp[Element(symbol)]) * refs[symbol]
        for symbol in refs
    )
    formation_energy = (target_entry.energy - reference_sum) / n_atoms

    phase_diagram = PhaseDiagram(entries)
    decomposition, e_above_hull = phase_diagram.get_decomp_and_e_above_hull(
        target_entry, check_stable=False, on_error="ignore"
    )
    if e_above_hull is not None:
        e_above_hull = max(0.0, float(e_above_hull))
    stable = e_above_hull is not None and e_above_hull <= args.tolerance

    products: Dict[str, float] = {}
    if decomposition:
        for entry, amount in decomposition.items():
            products[entry.composition.reduced_formula] = float(amount)

    print(
        f"  [结果] E_f={formation_energy:.4f} eV/atom, "
        f"E_hull={e_above_hull if e_above_hull is None else round(e_above_hull, 4)}, "
        f"{'稳定' if stable else '不稳定'} ({energy_note})"
    )

    payload = {
        "formula": str(comp.reduced_formula),
        "structure_file": str(cif_path),
        "energy_source": source,
        "energy_note": energy_note,
        "energy_per_atom_eV": round(total_energy / n_atoms, 6),
        "formation_energy_eV_per_atom": round(float(formation_energy), 6),
        "e_above_hull_eV_per_atom": None
        if e_above_hull is None
        else round(float(e_above_hull), 6),
        "stable": bool(stable),
        "decomposition": products,
        "element_references_eV_per_atom": {
            symbol: round(float(value), 6) for symbol, value in refs.items()
        },
        "tolerance_eV_per_atom": float(args.tolerance),
        "notes": [
            "元素参考与竞争相来自 MP GGA_GGA+U；目标相能量若为 MLP，存在能标混用。",
            "E_hull 由 MP 竞争相凸包计算，目标相不加入凸包。",
        ],
    }
    try:
        table_path = plot_thermo_stability_table(
            payload, formula, str(out_dir / f"thermo_stability_{safe_name(formula)}")
        )
        payload["summary_table_png"] = table_path
        print(f"  [表格] {table_path}")
    except Exception as exc:
        print(f"  [表格] 生成失败(不影响结果): {exc}")
    write_json(out_dir / "thermo_stability.json", payload)
    print(f"  [输出] {out_dir / 'thermo_stability.json'}")

    return {
        "formula": str(comp.reduced_formula),
        "status": "done",
        "energy_source": source,
        "energy_per_atom_eV": round(total_energy / n_atoms, 6),
        "formation_energy_eV_per_atom": round(float(formation_energy), 6),
        "e_above_hull_eV_per_atom": None
        if e_above_hull is None
        else round(float(e_above_hull), 6),
        "stable": bool(stable),
        "output_dir": str(out_dir),
        "error": "",
    }


def write_summary(rows: Sequence[Dict], path: Path) -> None:
    fields = [
        "formula", "status", "energy_source", "energy_per_atom_eV",
        "formation_energy_eV_per_atom", "e_above_hull_eV_per_atom",
        "stable", "output_dir", "error",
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
        description="计算形成能与相稳定性（MP 凸包）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", action="append", default=None, help="生成输出根目录")
    parser.add_argument(
        "--structure",
        "--cif",
        dest="structure",
        default=None,
        help="单个结构文件（CIF/POSCAR 等）",
    )
    parser.add_argument("--formula", default=None, help="单个结构的化学式标签")
    parser.add_argument("--only", nargs="+", default=None, help="只计算这些目标化学式")
    parser.add_argument(
        "--energy-source",
        default="auto",
        choices=["auto", "generated", "mp", "chgnet"],
        help="目标相能量来源",
    )
    parser.add_argument("--tolerance", type=float, default=0.05, help="判稳容差 (eV/atom)")
    parser.add_argument("--api-key", default=None, help="MP API key")
    parser.add_argument("--output-dir", default=None, help="单结构输出目录")
    parser.add_argument("--include-stages", action="store_true", help="扫描 _stages")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标")
    parser.add_argument("--skip-existing", action="store_true", help="已有结果跳过")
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
            targets = [t for t in targets if not (t["dir"] / "thermo_stability.json").is_file()]
        if args.limit:
            targets = targets[: args.limit]

    if not targets:
        if args.skip_existing:
            print("所有目标都已有 thermo_stability.json，跳过")
            return 0
        print("没有找到可处理的目标", file=sys.stderr)
        return 2

    print(f"[规划] 共 {len(targets)} 个目标")
    entries_cache: Dict[Tuple[str, ...], List[ComputedEntry]] = {}
    rows: List[Dict] = []
    for index, target in enumerate(targets, start=1):
        print(f"\n[{index}/{len(targets)}] {target['formula']}")
        try:
            rows.append(run_one(target, args, api_key, entries_cache))
        except Exception as exc:
            print(f"  [失败] {type(exc).__name__}: {exc}", file=sys.stderr)
            rows.append(
                {
                    "formula": target["formula"],
                    "status": "failed",
                    "energy_source": args.energy_source,
                    "output_dir": str(target["dir"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    summary_path = (
        Path(args.summary_out).expanduser()
        if args.summary_out
        else Path(roots[0]).expanduser().resolve() / "thermo_stability_summary.csv"
    )
    write_summary(rows, summary_path)
    ok = sum(1 for row in rows if row["status"] == "done")
    print(f"[完成] done={ok} 其他={len(rows) - ok} 总计={len(rows)}")
    return 0 if rows and ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

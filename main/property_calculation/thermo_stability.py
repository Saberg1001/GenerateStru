#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""形成能与热力学相稳定性（MP 竞争相凸包）。

输入一个 CIF：MLIP 弛豫 + 能量 -> 形成能、E_above_hull、分解路径。

输出（<output-dir>/）：
    thermo_stability.json                     {"status": "ok", "result": {...}}
    thermo_stability_<formula>_summary.png    指标表

用法：
    python main/property_calculation/thermo_stability.py --structure Li3PS4.cif
"""

from __future__ import annotations

import argparse
from typing import Dict

from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import ComputedEntry

import property_common as common

PROPERTY = "thermo_stability"
NEEDS_MP = True
DESCRIPTION = "形成能与相稳定性：MLIP 目标相能量 + MP 竞争相凸包"

_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_CN_NUMBER = {1: "单", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tolerance", type=float, default=0.05, help="亚稳判定容差 (eV/atom)")


def compute(prepared: common.Prepared, args: argparse.Namespace, context: common.Context) -> Dict:
    comp = prepared.composition
    symbols = [str(el) for el in comp.elements]
    entries = common.load_mp_entries(context.api_key, symbols)
    refs, missing = common.element_references(entries, symbols)
    if missing:
        raise ValueError(f"MP 缺少单质参考相: {missing}")

    target = ComputedEntry(comp, prepared.energy_eV, entry_id="target", correction=0.0)
    formation = (prepared.energy_eV - sum(comp[el] * refs[str(el)] for el in comp.elements)) / comp.num_atoms
    # The target is not added to the hull; E_hull is relative to MP competing phases.
    decomposition, e_hull = PhaseDiagram(entries).get_decomp_and_e_above_hull(
        target, check_stable=False, on_error="ignore"
    )
    if e_hull is None:
        raise RuntimeError("凸包计算失败")
    e_hull = max(0.0, float(e_hull))
    products = {entry.composition.reduced_formula: float(amount) for entry, amount in (decomposition or {}).items()}

    if e_hull <= 1e-3:
        verdict = "稳定（位于凸包上）"
    elif e_hull <= args.tolerance:
        verdict = "亚稳态（接近凸包，近似稳定）"
    else:
        verdict = "不稳定（会分解为竞争相）"
    path = _decomposition_path(comp.reduced_formula, products, e_hull)
    print(f"  [结果] E_f={formation:.4f} eV/atom, E_hull={e_hull:.4f} eV/atom, {verdict}")

    system = "–".join(symbols) + f" {_CN_NUMBER.get(len(symbols), len(symbols))}元系"
    pretty = comp.reduced_formula.translate(_SUBSCRIPT)
    columns = ["指标", "数值"]
    rows = [
        ["化学式", pretty],
        ["形成能", common.fmt(formation, 4, "eV/atom")],
        ["Energy Above Hull", common.fmt(e_hull, 4, "eV/atom")],
        ["稳定性判定", verdict],
        ["分解路径", path],
        ["竞争相体系", system],
    ]

    def color(row, col, _text):
        if row == 3 and col == 1:
            return "#1e8449" if verdict.startswith("稳定") else "#b7950b" if verdict.startswith("亚稳") else "#c0392b"
        return None

    figure = common.render_table(
        prepared.out_dir / f"thermo_stability_{prepared.label}_summary.png",
        f"热力学相稳定性 — {pretty}",
        f"MLIP: {context.mlip} | 竞争相: MP GGA/GGA+U | 容差: {args.tolerance:g} eV/atom",
        columns, rows, [0.24, 0.76],
        width=11.5, wrap={1: 70}, left_columns=(0, 1), bold_columns=(0,), text_color=color, fontsize=12,
    )
    return {
        "parameters": {"tolerance_eV_per_atom": float(args.tolerance)},
        "formation_energy_eV_per_atom": float(formation),
        "e_above_hull_eV_per_atom": e_hull,
        "stable": e_hull <= args.tolerance,
        "verdict": verdict,
        "decomposition": products,
        "decomposition_path": path,
        "element_references_eV_per_atom": refs,
        "tables": {"summary": common.table_payload(columns, rows)},
        "files": {"summary_table": figure},
        "notes": [
            "元素参考与竞争相来自 MP GGA/GGA+U，目标相能量为 MLIP，存在能标混用。",
            "E_hull 相对 MP 竞争相凸包计算，目标相不加入凸包。",
        ],
    }


def _decomposition_path(formula: str, products: Dict[str, float], e_hull: float) -> str:
    if e_hull <= 1e-6:
        return "无分解（目标相在凸包上）"
    if set(products) == {formula}:
        return "不分解；仅高于 MP 中同组成的更稳定多晶型"
    target_atoms = Composition(formula).num_atoms
    terms = []
    for name, amount in products.items():
        moles = amount * target_atoms / Composition(name).num_atoms
        if moles > 1e-6:
            terms.append(f"{moles:.3f}".rstrip("0").rstrip(".") + f" × {name.translate(_SUBSCRIPT)}")
    return " + ".join(terms) + "（每 1 个目标化学式）"


if __name__ == "__main__":
    raise SystemExit(common.cli_main(__import__(__name__)))

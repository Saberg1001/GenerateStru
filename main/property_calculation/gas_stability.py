#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O2 / CO2 / H2O 气氛下的热力学稳定性。

输入一个 CIF：MLIP 弛豫 + 能量 -> 与 MP 竞争相判断与气体的反应。
- O2：开放体系（μ_O 由温度/分压固定），GrandPotentialPhaseDiagram。
- CO2/H2O：闭系伪二元 tie-line，取最放热的反应。
结果为热力学判据，不含动力学与钝化层保护。

每种气体给出配平的反应路径（每 1 个目标化学式）和反应能（多种计量基准）：
    每原子混合物 eV/atom、kJ/mol；每个气体分子 eV、kJ/mol；
    每 1 个化学式单元 eV；每个晶胞（CIF 中全部原子）eV。

输出（<output-dir>/）：
    gas_stability.json                       {"status": "ok", "result": {...}}
    gas_stability_<formula>_reaction.png     反应路径表
    gas_stability_<formula>_energy.png       反应能表

用法：
    python main/property_calculation/gas_stability.py --structure Li3PS4.cif \
        --gases O2 CO2 H2O --temperature 300 --pressure H2O=0.03
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.analysis.interface_reactions import InterfacialReactivity
from pymatgen.analysis.phase_diagram import (
    GrandPotentialPhaseDiagram,
    GrandPotPDEntry,
    PhaseDiagram,
)
from pymatgen.core import Composition, Element
from pymatgen.entries.computed_entries import ComputedEntry

import property_common as common

PROPERTY = "gas_stability"
NEEDS_MP = True
DESCRIPTION = "O2/CO2/H2O 气氛热力学稳定性：反应路径与反应能"

SUPPORTED_GASES = ("O2", "CO2", "H2O")
DEFAULT_PRESSURES = {"O2": 0.21, "CO2": 4.0e-4, "H2O": 0.03}  # atm
R_EV_PER_K = 8.617333262e-5
P0_PA = 1.0e5

# Standard Gibbs energy of formation (kJ/mol) from NIST-JANAF.
_GAS_JANAF = {
    "CO2": {
        "composition": {"C": 1, "O": 2},
        "fg_kj": [
            (298.15, -394.389), (300, -394.394), (400, -394.675),
            (500, -394.939), (600, -395.182), (700, -395.398),
            (800, -395.586), (900, -395.748), (1000, -395.886),
            (1100, -396.001), (1200, -396.098), (1300, -396.177),
            (1400, -396.240), (1500, -396.288),
        ],
    },
    "H2O": {
        "composition": {"H": 2, "O": 1},
        "fg_kj": [
            (298.15, -228.582), (300, -228.500), (400, -223.901),
            (500, -219.051), (600, -214.007), (700, -208.812),
            (800, -203.496), (900, -198.083), (1000, -192.590),
            (1100, -187.033), (1200, -181.425), (1300, -175.774),
            (1400, -170.089), (1500, -164.376),
        ],
    },
    "O2": {"composition": {"O": 2}, "fg_kj": []},
}


def parse_pressure_items(items: Optional[Sequence[str]]) -> Dict[str, float]:
    pressures: Dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--pressure 需要 GAS=atm 形式: {item}")
        gas, value = item.split("=", 1)
        gas = gas.strip().upper()
        if gas not in SUPPORTED_GASES:
            raise ValueError(f"不支持的气体 {gas}，仅支持 {list(SUPPORTED_GASES)}")
        pressures[gas] = float(value)
    return pressures


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gases", nargs="+", default=list(SUPPORTED_GASES), choices=list(SUPPORTED_GASES))
    parser.add_argument("--temperature", type=float, default=300.0, help="温度 (K)")
    parser.add_argument(
        "--pressure", action="append", default=None, metavar="GAS=ATM",
        help=f"分压覆盖，可重复；默认 {DEFAULT_PRESSURES}",
    )
    parser.add_argument("--tolerance", type=float, default=0.05, help="判稳容差 (eV/atom)")


def compute(prepared: common.Prepared, args: argparse.Namespace, context: common.Context) -> Dict:
    comp = prepared.composition
    gases = [str(gas).upper() for gas in args.gases]
    pressures = {**DEFAULT_PRESSURES, **parse_pressure_items(args.pressure)}
    pressures = {gas: float(pressures[gas]) for gas in gases}
    temperature = float(args.temperature)

    needed = {str(el) for el in comp.elements}
    for gas in gases:
        needed |= set(_GAS_JANAF[gas]["composition"])
    entries = common.load_mp_entries(context.api_key, sorted(needed))
    refs, missing = common.element_references(entries, sorted(needed))
    if missing:
        raise ValueError(f"MP 数据中缺少单质参考相: {missing}")

    target = ComputedEntry(comp, prepared.energy_eV, entry_id="target", correction=0.0)
    cell = {"atoms": int(comp.num_atoms)}
    results: Dict[str, Dict] = {}
    for gas in gases:
        try:
            if gas == "O2":
                results[gas] = _oxygen(entries, target, refs, temperature, pressures[gas], args.tolerance)
            else:
                results[gas] = _closed_gas(entries, target, gas, refs, temperature, pressures[gas], args.tolerance)
        except Exception as exc:
            results[gas] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  [{gas}] 失败: {results[gas]['error']}")
            continue
        data = results[gas]
        print(
            f"  [{gas}] {'稳定' if data['stable'] else '不稳定'} | "
            f"ΔE={data['reaction_energy_eV_per_atom']:.4f} eV/atom | {data['reaction']}"
        )

    reduced = comp.reduced_formula
    reaction_rows, energy_rows = _table_rows(results, reduced, cell["atoms"])
    reaction_columns = ["气体", f"反应路径（每 1 个 {reduced}）", "判定"]
    energy_columns = ["气体", "每原子混合物", "每个气体分子", f"每 1 个 {reduced}", f"每个晶胞（{cell['atoms']} 原子）"]
    subtitle = (
        f"T = {temperature:.0f} K | "
        + ", ".join(f"{gas} {pressures[gas]:.4g} atm" for gas in gases)
        + f" | MLIP: {context.mlip} | 容差 {args.tolerance:g} eV/atom"
    )
    prefix = prepared.out_dir / f"gas_stability_{prepared.label}"

    def verdict_color(_row, col, text):
        if col == 2:
            return "#1e8449" if text.startswith("稳定") else "#c0392b"
        return None

    files = {
        "reaction_table": common.render_table(
            prefix.with_name(prefix.name + "_reaction.png"),
            f"气相稳定性：反应路径 — {prepared.formula}", subtitle,
            reaction_columns, reaction_rows, [0.08, 0.70, 0.22],
            width=13.0, wrap={1: 80}, left_columns=(1,), text_color=verdict_color,
        ),
        "energy_table": common.render_table(
            prefix.with_name(prefix.name + "_energy.png"),
            f"气相稳定性：反应能 ΔE — {prepared.formula}", subtitle,
            energy_columns, energy_rows, [0.08, 0.23, 0.23, 0.23, 0.23],
            width=13.0, fontsize=10.5,
        ),
    }
    return {
        "parameters": {
            "temperature_K": temperature,
            "pressures_atm": pressures,
            "tolerance_eV_per_atom": float(args.tolerance),
        },
        "element_references_eV_per_atom": refs,
        "gases": results,
        "tables": {
            "reaction": common.table_payload(reaction_columns, reaction_rows),
            "energy": common.table_payload(energy_columns, energy_rows),
        },
        "files": files,
        "notes": [
            "固相竞争相为 MP GGA(PBE+U)，目标相能量为 MLIP，存在能标混用。",
            "O2 为开放体系（μ_O 固定）；CO2/H2O 为闭系伪二元，取最放热反应。",
            "反应能为负表示反应放热（热力学上会发生）；不含动力学/钝化层保护。",
        ],
    }


# =============================================================================
# 气体化学势
# =============================================================================

def _element_mu(symbol: str, ref: float, temperature: float, pressure_pa: float) -> float:
    if symbol in ("O", "H", "N", "F", "Cl"):
        return ref + InterfacialReactivity.get_chempot_correction(symbol, temperature, pressure_pa)
    return ref


def _gas_mu_per_formula(gas: str, temperature: float, pressure_atm: float, refs: Dict[str, float]) -> float:
    data = _GAS_JANAF[gas]
    temps = [item[0] for item in data["fg_kj"]]
    values = [item[1] for item in data["fg_kj"]]
    formation = float(np.interp(temperature, temps, values)) / common.EV_TO_KJ_PER_MOL
    elements = sum(
        amount * _element_mu(symbol, refs[symbol], temperature, P0_PA)
        for symbol, amount in data["composition"].items()
    )
    pressure_pa = max(pressure_atm, 1e-12) * 101325.0
    return formation + elements + R_EV_PER_K * temperature * np.log(pressure_pa / P0_PA)


# =============================================================================
# 反应与反应能
# =============================================================================

def _format_term(amount: float, formula: str) -> str:
    if abs(amount - 1.0) < 1e-6:
        return formula
    return f"{amount:.4f}".rstrip("0").rstrip(".") + f" {formula}"


def _equation(coefficients: Dict[str, float]) -> str:
    left = [_format_term(-value, name) for name, value in coefficients.items() if value < -1e-8]
    right = [_format_term(value, name) for name, value in coefficients.items() if value > 1e-8]
    return " + ".join(left) + " -> " + " + ".join(right)


def _energies(delta_formula: float, n_gas: float, gas_atoms: int, formula_atoms: float, cell_units: float) -> Dict:
    """ΔE per target formula unit -> all reporting bases."""
    mixture_atoms = formula_atoms + n_gas * gas_atoms
    per_atom = delta_formula / mixture_atoms if mixture_atoms > 0 else 0.0
    per_gas = delta_formula / n_gas if n_gas > 1e-8 else None
    k = common.EV_TO_KJ_PER_MOL
    return {
        "per_mixture_atom": {"eV": per_atom, "kJ_per_mol": per_atom * k},
        "per_gas_molecule": {"eV": per_gas, "kJ_per_mol": per_gas * k if per_gas is not None else None},
        "per_formula_unit": {"eV": delta_formula, "kJ_per_mol": delta_formula * k},
        "per_cell": {"eV": delta_formula * cell_units, "formula_units": cell_units},
    }


def _no_reaction(gas: str, reduced: str, formula_atoms: float, cell_units: float) -> Dict:
    return {
        "reaction": "无反应",
        "reaction_coefficients": {},
        "products": [],
        "gas_molecules_per_formula": 0.0,
        "energies": _energies(0.0, 0.0, 0, formula_atoms, cell_units),
    }


def _oxygen(entries, target: ComputedEntry, refs, temperature, pressure_atm, tolerance) -> Dict:
    comp = target.composition
    reduced, cell_units = comp.get_reduced_formula_and_factor()
    reduced_comp = Composition(reduced)
    formula_atoms = reduced_comp.num_atoms
    mu_o = _element_mu("O", refs["O"], temperature, pressure_atm * 101325.0)
    chempots = {Element("O"): mu_o}
    allowed = {str(el) for el in comp.elements} | {"O"}
    gas_entries = [e for e in entries if {str(el) for el in e.elements} <= allowed]
    gpd = GrandPotentialPhaseDiagram(gas_entries, chempots)
    decomp, e_above = gpd.get_decomp_and_e_above_hull(
        GrandPotPDEntry(target, chempots), check_stable=False, on_error="ignore"
    )
    if e_above is None:
        raise RuntimeError("GPD 无法计算目标相的 E_above_hull")
    stable = e_above <= tolerance

    # GPD amounts are fractions of closed (non-O) atoms; convert to moles per formula unit.
    closed = sum(v for el, v in reduced_comp.items() if str(el) != "O")
    coefficients: Dict[str, float] = {}
    for entry, amount in (decomp or {}).items():
        name = getattr(entry, "original_entry", entry).composition.reduced_formula
        product_closed = sum(v for el, v in Composition(name).items() if str(el) != "O")
        if name in (reduced, "O2") or product_closed <= 0 or amount <= 1e-8:
            continue
        coefficients[name] = coefficients.get(name, 0.0) + float(amount) * closed / product_closed

    base = {"mode": "open_system", "mu_O_eV_per_atom": mu_o, "e_above_hull_eV_per_atom": e_above, "stable": stable}
    if not coefficients or e_above <= 1e-6:
        return {**base, **_no_reaction("O2", reduced, formula_atoms, cell_units), "reaction_energy_eV_per_atom": 0.0}

    oxygen_out = sum(n * Composition(name).get("O", 0.0) for name, n in coefficients.items())
    n_o2 = (oxygen_out - reduced_comp.get("O", 0.0)) / 2.0
    equation = {reduced: -1.0, "O2": -n_o2, **coefficients}
    delta = -e_above * closed
    energies = _energies(delta, max(n_o2, 0.0), 2, formula_atoms, cell_units)
    return {
        **base,
        "reaction": _equation(equation),
        "reaction_coefficients": equation,
        "products": list(coefficients),
        "gas_molecules_per_formula": n_o2,
        "energies": energies,
        "reaction_energy_eV_per_atom": energies["per_mixture_atom"]["eV"],
    }


def _closed_gas(entries, target: ComputedEntry, gas, refs, temperature, pressure_atm, tolerance) -> Dict:
    comp = target.composition
    reduced, cell_units = comp.get_reduced_formula_and_factor()
    formula_atoms = Composition(reduced).num_atoms
    gas_comp = Composition(_GAS_JANAF[gas]["composition"])
    mu_gas = _gas_mu_per_formula(gas, temperature, pressure_atm, refs)
    allowed = {str(el) for el in comp.elements} | {str(el) for el in gas_comp.elements}
    gas_entries = [e for e in entries if {str(el) for el in e.elements} <= allowed]
    pd = PhaseDiagram(gas_entries + [ComputedEntry(gas_comp, mu_gas, entry_id=f"gas_{gas}"), target])
    kinks = InterfacialReactivity(comp, gas_comp, pd, use_hull_energy=False).get_kinks()
    interior = [k for k in kinks if 1e-8 < k[1] < 1.0 - 1e-8]

    base = {"mode": "closed_pseudo_binary", "mu_gas_eV_per_formula": mu_gas}
    if not interior or min(k[2] for k in interior) >= 0:
        return {**base, "stable": True, "mixing_ratio": None, "reaction_energy_eV_per_atom": 0.0,
                **_no_reaction(gas, reduced, formula_atoms, cell_units)}

    _, x_mix, e_min, reaction, _ = min(interior, key=lambda k: k[2])
    # Renormalize the balanced reaction to one target formula unit.
    coefficients: Dict[str, float] = {}
    for item, coeff in zip(reaction.all_comp, reaction.coeffs):
        name, factor = item.get_reduced_formula_and_factor()
        coefficients[name] = coefficients.get(name, 0.0) + float(coeff) * factor
    scale = -1.0 / coefficients[reduced]
    coefficients = {name: value * scale for name, value in coefficients.items() if abs(value) > 1e-10}
    n_gas = -coefficients.get(gas_comp.reduced_formula, 0.0)
    delta = e_min * (formula_atoms + n_gas * gas_comp.num_atoms)
    energies = _energies(delta, n_gas, int(gas_comp.num_atoms), formula_atoms, cell_units)
    return {
        **base,
        "stable": bool(e_min >= -tolerance),
        "mixing_ratio": float(x_mix),
        "reaction": _equation(coefficients),
        "reaction_coefficients": coefficients,
        "products": [name for name, value in coefficients.items() if value > 0],
        "gas_molecules_per_formula": n_gas,
        "energies": energies,
        "reaction_energy_eV_per_atom": float(e_min),
    }


# =============================================================================
# 表格
# =============================================================================

def _verdict(gas: str, data: Dict) -> str:
    if data.get("stable"):
        return "稳定（在容差内）"
    strong = (data.get("reaction_energy_eV_per_atom") or 0.0) < -1.0
    name = {"O2": "氧化分解", "CO2": "碳化反应", "H2O": "水解反应"}[gas]
    return ("强" if strong else "") + name


def _table_rows(results: Dict[str, Dict], reduced: str, cell_atoms: int) -> Tuple[List, List]:
    reaction_rows, energy_rows = [], []
    for gas, data in results.items():
        if data.get("error"):
            reaction_rows.append([gas, data["error"], "计算失败"])
            energy_rows.append([gas, "—", "—", "—", "—"])
            continue
        e = data["energies"]
        reaction_rows.append([gas, data["reaction"], _verdict(gas, data)])

        def pair(block, unit):
            if block.get("eV") is None:
                return "—"
            return f"{common.fmt(block['eV'], 4, unit)}\n({common.fmt(block['kJ_per_mol'], 1, 'kJ/mol')})"

        energy_rows.append([
            gas,
            pair(e["per_mixture_atom"], "eV/atom"),
            pair(e["per_gas_molecule"], f"eV/{gas}"),
            pair(e["per_formula_unit"], "eV"),
            common.fmt(e["per_cell"]["eV"], 2, "eV"),
        ])
    return reaction_rows, energy_rows


if __name__ == "__main__":
    raise SystemExit(common.cli_main(__import__(__name__)))

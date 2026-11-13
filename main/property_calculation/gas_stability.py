#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""材料在 O2 / CO2 / H2O 气氛中的热力学稳定性。

实现说明
--------
- 固相能量来自 Materials Project 的 GGA(PBE+U) thermo 数据。
- 目标相能量可由调用方传入；不传则用 CHGNet 单点能。
- O2 用开放系综 GrandPotentialPhaseDiagram；CO2/H2O 用闭系伪二元 tie-line。
- 结果为热力学判据，不含动力学与钝化层保护。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pymatgen.analysis.interface_reactions import InterfacialReactivity
from pymatgen.analysis.phase_diagram import (
    GrandPotentialPhaseDiagram,
    GrandPotPDEntry,
    PhaseDiagram,
)
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.entries.computed_entries import ComputedEntry
from mp_api.client import MPRester

EV_PER_KJ_MOL = 1.0 / 96.4853
R_EV_PER_K = 8.617333262e-5
P0_PA = 1.0e5

DEFAULT_PRESSURES = {"O2": 0.21, "CO2": 4.0e-4, "H2O": 0.03}
SUPPORTED_GASES = ("O2", "CO2", "H2O")


def _load_mp_api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    except Exception:
        pass
    return os.environ.get("MP_API_KEY", "")


MP_API_KEY = _load_mp_api_key()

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

_MP_ENTRY_CACHE: Dict[Tuple[str, Tuple[str, ...]], List[ComputedEntry]] = {}


def _doc_get(doc, key, default=None):
    if isinstance(doc, dict):
        return doc.get(key, default)
    return getattr(doc, key, default)


def _as_composition(value) -> Composition:
    if isinstance(value, Composition):
        return value
    if isinstance(value, dict):
        return Composition({Element(str(k)): float(v) for k, v in value.items()})
    return Composition(str(value))


def _load_mp_entries(api_key: str, elements: Sequence[str]) -> List[ComputedEntry]:
    key = (api_key, tuple(sorted(elements)))
    if key in _MP_ENTRY_CACHE:
        return list(_MP_ENTRY_CACHE[key])

    from itertools import combinations

    sorted_elements = sorted(elements)
    subsystems = []
    for size in range(1, len(sorted_elements) + 1):
        for subset in combinations(sorted_elements, size):
            subsystems.append("-".join(subset))

    entries: List[ComputedEntry] = []
    seen = set()
    with MPRester(api_key) as mpr:
        for chemsys in subsystems:
            try:
                docs = mpr.materials.thermo.search(
                    chemsys=chemsys,
                    fields=[
                        "formula_pretty", "energy_per_atom", "composition",
                        "material_id", "thermo_type", "deprecated",
                    ],
                )
                for doc in docs:
                    if _doc_get(doc, "deprecated"):
                        continue
                    ttype = _doc_get(doc, "thermo_type")
                    tname = getattr(ttype, "value", str(ttype)) if ttype is not None else ""
                    if tname and tname != "GGA_GGA+U":
                        continue
                    mid = str(_doc_get(doc, "material_id"))
                    if mid in seen:
                        continue
                    seen.add(mid)
                    comp = _as_composition(_doc_get(doc, "composition"))
                    entries.append(
                        ComputedEntry(
                            composition=comp,
                            energy=float(_doc_get(doc, "energy_per_atom")) * comp.num_atoms,
                            entry_id=mid,
                            correction=0.0,
                        )
                    )
            except Exception:
                continue

    _MP_ENTRY_CACHE[key] = entries
    return list(entries)


def _extract_element_refs(
    entries: Sequence[ComputedEntry], symbols: Sequence[str]
) -> Tuple[Dict[str, float], List[str]]:
    refs: Dict[str, float] = {}
    missing: List[str] = []
    for symbol in symbols:
        element = Element(symbol)
        values = [
            entry.energy_per_atom
            for entry in entries
            if entry.composition.is_element
            and entry.composition.elements[0] == element
        ]
        if values:
            refs[symbol] = float(min(values))
        else:
            missing.append(symbol)
    return refs, missing


def universal_structure_parser(
    material_id: Optional[str] = None,
    struct_id: Optional[str] = None,
    structure: Optional[Structure] = None,
    symbols: Optional[Sequence[str]] = None,
    positions: Optional[Sequence[Sequence[float]]] = None,
    cell: Optional[Sequence[Sequence[float]]] = None,
    api_key: Optional[str] = None,
) -> Optional[Structure]:
    if structure is not None:
        return structure
    if symbols is not None and positions is not None and cell is not None:
        return Structure(Lattice(cell), list(symbols), list(positions))
    identifier = material_id or struct_id
    if identifier:
        key = api_key or MP_API_KEY
        with MPRester(key) as mpr:
            return mpr.get_structure_by_material_id(identifier)
    return None


class _CHGNetEngine:
    def __init__(self) -> None:
        self._model = None

    def calculate_energy(self, structure: Structure) -> Dict[str, float]:
        from chgnet.model import CHGNet

        if self._model is None:
            self._model = CHGNet.load()
        result = self._model.predict_structure(structure)
        return {"energy": float(result["e"])}


_engine = _CHGNetEngine()


def _fg_gas_eV_per_formula(gas: str, temperature: float) -> float:
    data = _GAS_JANAF.get(gas)
    if not data or not data["fg_kj"]:
        return 0.0
    temps = np.array([item[0] for item in data["fg_kj"]])
    values = np.array([item[1] for item in data["fg_kj"]])
    fg_kj = float(np.interp(float(temperature), temps, values))
    return fg_kj * EV_PER_KJ_MOL


def _element_mu_at_temperature(
    symbol: str, elem_ref: float, temperature: float, pressure_pa: float
) -> float:
    if symbol in ("O", "H", "N", "F", "Cl"):
        return elem_ref + InterfacialReactivity.get_chempot_correction(
            symbol, temperature, pressure_pa
        )
    return elem_ref


def _gas_mu_eV_per_formula(
    gas: str,
    temperature: float,
    pressure_atm: float,
    elem_refs: Dict[str, float],
) -> float:
    pressure_pa = max(float(pressure_atm), 1e-12) * 101325.0
    pressure_term = R_EV_PER_K * temperature * np.log(pressure_pa / P0_PA)
    composition = Composition(_GAS_JANAF[gas]["composition"])

    if gas == "O2":
        return 2.0 * _element_mu_at_temperature(
            "O", elem_refs["O"], temperature, pressure_pa
        )

    formation = _fg_gas_eV_per_formula(gas, temperature)
    element_part = 0.0
    for symbol, amount in composition.items():
        element_part += amount * _element_mu_at_temperature(
            str(symbol), elem_refs[str(symbol)], temperature, P0_PA
        )
    return formation + element_part + pressure_term


def _format_amount(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text if text not in {"", "-0"} else "0"


def _format_term(amount: float, formula: str) -> str:
    if abs(amount - 1.0) < 1e-9:
        return formula
    return f"{_format_amount(amount)} {formula}"


def format_open_system_reaction(
    formula: str, decomposition: Dict[str, float]
) -> str:
    """把 O2 开放体系的 GPD 分解结果写成配平的反应方程式。

    decomposition 的 amount 是 pymatgen 的重心坐标（按闭合元素原子分数
    归一），需换算成目标相每 1 个化学式对应的产物摩尔数，再由 O 平衡
    求 O2 系数。
    """
    target = Composition(formula)
    target_closed = sum(
        amount for symbol, amount in target.items() if str(symbol) != "O"
    )
    if not decomposition or target_closed <= 0:
        return ""

    products = []
    oxygen_products = 0.0
    for product_formula, amount in decomposition.items():
        product = Composition(product_formula)
        closed = sum(
            value for symbol, value in product.items() if str(symbol) != "O"
        )
        if closed <= 0:
            continue
        moles = float(amount) * target_closed / closed
        if moles <= 1e-8:
            continue
        products.append((product_formula, moles))
        oxygen_products += moles * float(product.get("O", 0.0))
    if not products:
        return ""

    oxygen_target = float(target.get("O", 0.0))
    o2 = (oxygen_products - oxygen_target) / 2.0
    left = [formula]
    if o2 > 1e-8:
        left.append(_format_term(o2, "O2"))
    right = [_format_term(moles, name) for name, moles in products]
    if o2 < -1e-8:
        right.append(_format_term(-o2, "O2"))
    return " + ".join(left) + " -> " + " + ".join(right)


def analyze_gas_stability(
    material_id: str | None = None,
    struct_id: str | None = None,
    symbols: list | None = None,
    positions: list | None = None,
    cell: list | None = None,
    total_energy: float | None = None,
    gases: list | None = None,
    temperature: float = 300.0,
    pressures: dict | None = None,
    gas_thermo_table: dict | None = None,
    make_plot: bool = False,
    save_format: str = "png",
    tolerance: float = 0.05,
    output_prefix: str | None = None,
    api_key: str | None = None,
    structure: Structure | None = None,
) -> dict:
    if gases is None:
        gases = ["O2", "CO2", "H2O"]
    gases = [str(g).upper() for g in gases]
    invalid = [g for g in gases if g not in SUPPORTED_GASES]
    if invalid:
        return {"error": f"不支持的气体 {invalid}, 仅支持 {list(SUPPORTED_GASES)}"}

    key = api_key or MP_API_KEY
    if not key:
        return {"error": "缺少 MP_API_KEY：请设置环境变量或项目根目录 .env"}

    if gas_thermo_table:
        for name, data in gas_thermo_table.items():
            if name in _GAS_JANAF and data:
                _GAS_JANAF[name] = {**_GAS_JANAF[name], **data}

    structure = universal_structure_parser(
        material_id, struct_id, structure, symbols, positions, cell, key
    )
    if structure is None or not hasattr(structure, "composition"):
        return {"error": "未获取到有效结构。请检查 material_id 或 symbols+positions+cell。"}

    # Oxidized CIF species must be neutral Elements for MP queries and PhaseDiagram.
    target_comp = structure.composition.element_composition
    if total_energy is None:
        try:
            total_energy = float(_engine.calculate_energy(structure)["energy"]) * len(structure)
            energy_source = "CHGNet 0K single point"
        except Exception as exc:
            return {"error": f"CHGNet 单点能计算失败: {type(exc).__name__}: {exc}"}
    else:
        total_energy = float(total_energy)
        energy_source = "user-provided"

    target_entry = ComputedEntry(
        composition=target_comp,
        energy=total_energy,
        entry_id="gas_stability_target",
        correction=0.0,
    )

    needed = {str(el) for el in target_comp.elements}
    for gas in gases:
        needed |= {str(el) for el in Composition(_GAS_JANAF[gas]["composition"]).elements}
    needed_sorted = sorted(needed)

    try:
        mp_entries = _load_mp_entries(key, needed_sorted)
    except Exception as exc:
        return {"error": f"MP 竞争相拉取失败: {type(exc).__name__}: {exc}"}
    if not mp_entries:
        return {"error": f"MP 竞争相为空 (chemsys={needed_sorted})"}

    elem_refs, missing = _extract_element_refs(mp_entries, needed_sorted)
    if missing:
        return {"error": f"MP 数据中缺少以下单质参考相: {missing}"}

    default_pressures = dict(DEFAULT_PRESSURES)
    default_pressures.update(pressures or {})
    pmap = {gas: float(default_pressures.get(gas, 0.21)) for gas in gases}

    sample_syms = {str(el) for el in target_comp.elements}
    results: Dict[str, dict] = {}
    notes: List[str] = [
        "固相为 MP GGA(PBE+U) 口径；目标相为 MLP 时存在能标混用。",
        "O2: e_above_hull 以扣除 O 后的骨架原子数归一。",
        "CO2/H2O: reaction_energy 取 tie-line 内部最放热反应；bulk_decomposition_energy 是目标相自身分解能。",
        "结果为热力学判据，不含动力学/钝化层保护。",
    ]

    for gas in gases:
        gas_comp = Composition(_GAS_JANAF[gas]["composition"])
        gas_syms = {str(el) for el in gas_comp.elements}
        allowed = sample_syms | gas_syms
        entries_g = [
            entry for entry in mp_entries
            if {str(el) for el in entry.elements} <= allowed
        ]

        if gas == "O2":
            mu_O = _element_mu_at_temperature(
                "O", elem_refs["O"], temperature, pmap[gas] * 101325.0
            )
            chempots = {Element("O"): mu_O}
            try:
                gpd = GrandPotentialPhaseDiagram(entries_g, chempots)
                target_gpd = GrandPotPDEntry(target_entry, chempots)
                decomp_dict, e_above = gpd.get_decomp_and_e_above_hull(
                    target_gpd, check_stable=False, on_error="ignore"
                )
            except Exception as exc:
                results[gas] = {"error": f"{type(exc).__name__}: {exc}"}
                continue

            decomposition: Dict[str, float] = {}
            if decomp_dict:
                for entry, amount in decomp_dict.items():
                    original = getattr(entry, "original_entry", entry)
                    formula = original.composition.reduced_formula
                    if formula not in (target_comp.reduced_formula, "O2"):
                        decomposition[formula] = float(amount)

            stable = e_above is not None and e_above <= tolerance
            results[gas] = {
                "mode": "open_system",
                "mu_O_eV_per_atom": round(mu_O, 6),
                "e_above_hull_eV_per_atom": round(e_above, 6) if e_above is not None else None,
                "stable": bool(stable),
                "decomposition": decomposition,
                "reaction": format_open_system_reaction(
                    str(target_comp.reduced_formula), decomposition
                ),
            }
            continue

        mu_gas = _gas_mu_eV_per_formula(gas, temperature, pmap[gas], elem_refs)
        gas_entry = ComputedEntry(
            composition=gas_comp,
            energy=mu_gas,
            entry_id=f"gas_{gas}",
            correction=0.0,
        )
        try:
            pd = PhaseDiagram(entries_g + [gas_entry, target_entry])
            reactivity = InterfacialReactivity(
                target_comp, gas_comp, pd, use_hull_energy=False
            )
            kinks = reactivity.get_kinks()
            interior = [item for item in kinks if 1e-8 < item[1] < 1.0 - 1e-8]
            bulk_kinks = [item for item in kinks if np.isclose(item[1], 1.0, atol=1e-8)]
            if interior:
                index, x_min, e_min, reaction, e_min_kj = min(
                    interior, key=lambda item: item[2]
                )
                products = [prod.reduced_formula for prod in reaction.products]
                reaction_text = str(reaction)
            else:
                x_min, e_min, e_min_kj = 0.0, 0.0, 0.0
                products = []
                reaction_text = "no reaction with gas"
            bulk_e = min((item[2] for item in bulk_kinks), default=0.0)
        except Exception as exc:
            results[gas] = {"error": f"{type(exc).__name__}: {exc}"}
            continue

        stable = e_min >= -tolerance
        results[gas] = {
            "mode": "closed_pseudo_binary",
            "mu_gas_eV_per_formula": round(mu_gas, 6),
            "reaction_energy_eV_per_atom": round(e_min, 6),
            "reaction_energy_kJ_per_mol": round(e_min_kj, 3),
            "bulk_decomposition_energy_eV_per_atom": round(bulk_e, 6),
            "stable": bool(stable),
            "mixing_ratio": round(float(x_min), 6),
            "products": products,
            "reaction": reaction_text,
        }

    result: Dict[str, object] = {
        "formula": str(target_comp.reduced_formula),
        "temperature_K": float(temperature),
        "pressures_atm": pmap,
        "energy_source": energy_source,
        "energy_per_atom_eV": round(total_energy / len(structure), 6),
        "tolerance_eV_per_atom": float(tolerance),
        "element_references_eV_per_atom": {
            symbol: round(float(ref), 6) for symbol, ref in elem_refs.items()
        },
        "gases": results,
        "notes": notes,
    }

    if make_plot:
        try:
            result["plot"] = _plot_gas_stability(result, output_prefix, save_format)
        except Exception as exc:
            notes.append(f"绘图失败: {type(exc).__name__}: {exc}")

    return result


def _plot_gas_stability(result: dict, output_prefix: str | None, save_format: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gases = list(result["gases"].keys())
    driving = []
    labels = []
    for gas in gases:
        data = result["gases"][gas]
        if "e_above_hull_eV_per_atom" in data and data["e_above_hull_eV_per_atom"] is not None:
            value = float(data["e_above_hull_eV_per_atom"])
        elif data.get("reaction_energy_eV_per_atom") is not None:
            value = -float(data["reaction_energy_eV_per_atom"])
        else:
            value = 0.0
        driving.append(value)
        labels.append(f"{gas}\n{'stable' if data.get('stable') else 'unstable'}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = ["#27ae60" if value <= 0 else "#e74c3c" for value in driving]
    ax.bar(gases, driving, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="0.3", linewidth=0.8)
    ax.set_ylabel("Decomposition driving force (eV/atom)")
    ax.set_title(f"Gas stability — {result['formula']} @ {result['temperature_K']:.0f} K")
    ax.set_xticks(range(len(gases)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()

    prefix = output_prefix or "gas_stability"
    path = f"{prefix}.{save_format}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""电化学稳定窗口 (V vs Li/Li+)。

输入一个 CIF：MLIP 弛豫 + 能量 -> 与 MP 竞争相构建巨势相图 -> 窗口。
参考: Y. Zhu, X. He, Y. Mo, J. Mater. Chem. A 2015; S. P. Ong et al., Chem. Mater. 2008

输出（<output-dir>/）：
    ec_window.json             {"status": "ok", "result": {...}}
    ec_window_<formula>.png    E_above_hull - 电压曲线与窗口
    ec_window_<formula>.dat    同一曲线的数据

用法：
    python main/property_calculation/ec_window.py --structure Li3PS4.cif
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

from pymatgen.analysis.phase_diagram import (
    GrandPotentialPhaseDiagram,
    GrandPotPDEntry,
    PhaseDiagram,
)
from pymatgen.core import Element
from pymatgen.entries.computed_entries import ComputedEntry

import property_common as common

PROPERTY = "ec_window"
NEEDS_MP = True
DESCRIPTION = "电化学稳定窗口 (V vs Li/Li+)：MLIP 目标相能量 + MP 竞争相巨势相图"
DEFAULT_LI_REF = -1.9089  # MP Li 单质 eV/atom，MP 缺 Li 时兜底


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tolerance", type=float, default=0.05, help="稳定容差 (eV/atom)")
    parser.add_argument("--li-ref", type=float, default=None, help="覆盖 Li 参考能量 (eV/atom)")


def compute(prepared: common.Prepared, args: argparse.Namespace, context: common.Context) -> Dict:
    comp = prepared.composition
    if Element("Li") not in comp.elements:
        raise ValueError(f"{comp.reduced_formula} 不含 Li，无法计算 vs Li/Li+ 窗口")

    entries = common.load_mp_entries(context.api_key, [str(el) for el in comp.elements])
    if not entries:
        raise ValueError("MP 竞争相为空")
    target = ComputedEntry(comp, prepared.energy_eV, entry_id="target", correction=0.0)
    entries = entries + [target]
    li_ref = resolve_li_ref(entries, args.li_ref)
    print(f"  Li 参考: {li_ref:.4f} eV/atom")

    v_red, v_ox, decomp_red, decomp_ox, scan, method = compute_ec_window(
        entries, target, li_ref, args.tolerance
    )
    if v_red is None:
        print("  [结果] 未找到电化学稳定窗口")
    else:
        print(f"  [结果] {v_red:.3f} ~ {v_ox:.3f} V (宽度 {v_ox - v_red:.3f} V, {method})")

    curve = sorted(
        (point for point in scan or [] if point["e_above_hull"] != float("inf")),
        key=lambda point: point["voltage"],
    )
    prefix = prepared.out_dir / f"ec_window_{prepared.label}"
    files = {}
    if curve:
        files["data"] = write_dat(curve, v_red, v_ox, prepared.formula, method, f"{prefix}.dat")
        files["figure"] = plot_ec_window(
            curve, v_red, v_ox, decomp_red, decomp_ox, prepared.formula, method, f"{prefix}.png"
        )

    return {
        "parameters": {"tolerance_eV_per_atom": args.tolerance, "li_ref_eV_per_atom": li_ref},
        "window": {
            "found": v_red is not None,
            "reduction_V": v_red,
            "oxidation_V": v_ox,
            "width_V": (v_ox - v_red) if v_red is not None else None,
            "method": method,
            "reduction_products": decomp_red or {},
            "oxidation_products": decomp_ox or {},
        },
        "curve_data": {
            "voltage_V": [point["voltage"] for point in curve],
            "e_above_hull_eV_per_atom": [point["e_above_hull"] for point in curve],
            "stable": [bool(point["is_stable"]) for point in curve],
        },
        "files": files,
        "notes": [
            "目标相能量来自 MLIP，竞争相来自 MP GGA/GGA+U，窗口用于趋势/筛选。",
        ],
    }


# =============================================================================
# 算法
# =============================================================================

def resolve_li_ref(entries, override: Optional[float]) -> float:
    if override is not None:
        return float(override)
    refs, _ = common.element_references(entries, ["Li"])
    return refs.get("Li", DEFAULT_LI_REF)


def _stable_ranges(results: List[Dict]) -> List[Dict]:
    ranges, current = [], None
    for point in sorted(results, key=lambda item: item["voltage"], reverse=True):
        if point["is_stable"]:
            if current is None:
                current = {"v_min": point["voltage"], "v_max": point["voltage"]}
            current["v_min"] = min(current["v_min"], point["voltage"])
            current["v_max"] = max(current["v_max"], point["voltage"])
        elif current is not None:
            ranges.append(current)
            current = None
    if current is not None:
        ranges.append(current)
    merged: List[Dict] = []
    for item in sorted(ranges, key=lambda x: x["v_min"]):
        if not merged or item["v_min"] > merged[-1]["v_max"] + 0.01:
            merged.append(item)
        else:
            merged[-1]["v_max"] = max(merged[-1]["v_max"], item["v_max"])
    return merged


def compute_ec_window_gpd(entries, target_entry, li_ref, tolerance=0.05):
    pd = PhaseDiagram(entries)
    li = Element("Li")
    target_formula = target_entry.composition.reduced_formula
    if li not in pd.elements:
        return None, None, None, None, None

    critical = sorted(pd.get_transition_chempots(li), reverse=True)
    if critical:
        test_mu = [critical[0] + 0.3]
        for mu_high, mu_low in zip(critical[:-1], critical[1:]):
            n_points = min(50, max(10, int((mu_high - mu_low) / 0.02)))
            test_mu += [mu_high + (mu_low - mu_high) * j / n_points for j in range(n_points + 1)]
        test_mu.append(critical[-1] - 0.3)
    else:
        test_mu = [li_ref + delta for delta in (2.0, 1.0, 0.0, -1.0, -2.0, -3.0)]
    test_mu = sorted(set(test_mu), reverse=True)
    print(f"  GPD 采样点数: {len(test_mu)}")

    results = []
    for mu_li in test_mu:
        chempots = {li: mu_li}
        try:
            gpd = GrandPotentialPhaseDiagram(entries, chempots)
            entry = GrandPotPDEntry(target_entry, chempots)
            e_above = gpd.get_e_above_hull(entry)
        except Exception as exc:
            print(f"  GPD 失败 at mu_Li={mu_li:.4f}: {exc}")
            continue
        stable = e_above is not None and e_above <= tolerance
        decomp = {}
        if not stable and e_above is not None:
            try:
                decomp_dict, _ = gpd.get_decomp_and_e_above_hull(entry, check_stable=False)
                for item, amount in (decomp_dict or {}).items():
                    formula = getattr(item, "original_entry", item).composition.reduced_formula
                    if formula not in (target_formula, "Li"):
                        decomp[formula] = float(amount)
            except Exception:
                pass
        results.append({
            "voltage": li_ref - mu_li,
            "is_stable": stable,
            "e_above_hull": e_above if e_above is not None else float("inf"),
            "decomp": decomp,
        })

    ranges = _stable_ranges(results)
    if not ranges:
        return None, None, None, None, results

    v_red_tol = min(item["v_min"] for item in ranges)
    v_ox_tol = max(item["v_max"] for item in ranges)
    refine_tol = min(1e-3, tolerance / 10.0)

    def refine(v_stable, v_unstable):
        # Bisect in mu_Li to the boundary where E_above_hull crosses refine_tol.
        mu_s, mu_u = li_ref - v_stable, li_ref - v_unstable
        try:
            for _ in range(60):
                mu_m = 0.5 * (mu_s + mu_u)
                chempots = {li: mu_m}
                gpd = GrandPotentialPhaseDiagram(entries, chempots)
                if gpd.get_e_above_hull(GrandPotPDEntry(target_entry, chempots)) <= refine_tol:
                    mu_s = mu_m
                else:
                    mu_u = mu_m
            return li_ref - mu_s
        except Exception:
            return v_stable

    v_red, v_ox = v_red_tol, v_ox_tol
    lower = [p["voltage"] for p in results if not p["is_stable"] and p["voltage"] < v_red_tol]
    if lower:
        v_red = refine(v_red_tol, max(lower))
    upper = [p["voltage"] for p in results if not p["is_stable"] and p["voltage"] > v_ox_tol]
    if upper:
        v_ox = refine(v_ox_tol, min(upper))
    if len(ranges) > 1:
        print(f"  注意: {len(ranges)} 个分离的稳定区间，取最外边界")

    below = [p for p in results if not p["is_stable"] and p["voltage"] < v_red]
    above = [p for p in results if not p["is_stable"] and p["voltage"] > v_ox]
    decomp_red = max(below, key=lambda p: p["voltage"])["decomp"] if below else {}
    decomp_ox = min(above, key=lambda p: p["voltage"])["decomp"] if above else {}
    return v_red, v_ox, decomp_red, decomp_ox, results


def compute_ec_window_profile(entries, target_entry, li_ref, tolerance=0.05):
    pd = PhaseDiagram(entries)
    li = Element("Li")
    target_formula = target_entry.composition.reduced_formula
    if li not in pd.elements:
        return None, None, None, None
    try:
        profile = pd.get_element_profile(li, target_entry.composition)
    except Exception as exc:
        print(f"  get_element_profile 失败: {exc}")
        return None, None, None, None

    intervals = []
    for data in profile or []:
        decomp = {
            entry.composition.reduced_formula: 1.0
            for entry in data["entries"]
            if entry.composition.reduced_formula not in (target_formula, "Li")
        }
        intervals.append({"voltage": li_ref - data["chempot"], "evolution": data["evolution"], "decomp": decomp})

    stable_voltages, decomp_at = [], {}
    for index, item in enumerate(intervals):
        if abs(item["evolution"]) < 1e-6:
            v_left = item["voltage"]
            v_right = intervals[index + 1]["voltage"] if index + 1 < len(intervals) else v_left - 0.1
            stable_voltages += [v_left, v_right]
            decomp_at[0.5 * (v_left + v_right)] = item["decomp"]
    if stable_voltages:
        v_red, v_ox = min(stable_voltages), max(stable_voltages)
        decomp_red = decomp_at[min(decomp_at, key=lambda v: abs(v - v_red))]
        decomp_ox = decomp_at[min(decomp_at, key=lambda v: abs(v - v_ox))]
        return v_red, v_ox, decomp_red, decomp_ox

    # No strict plateau: capture a narrow metastable window with a tight tolerance.
    v_red, v_ox, decomp_red, decomp_ox, _ = compute_ec_window_gpd(entries, target_entry, li_ref, 0.02)
    return v_red, v_ox, decomp_red, decomp_ox


def compute_ec_window(entries, target_entry, li_ref, tolerance=0.05):
    """GPD 扫描优先；失败时退到 element profile。返回 (..., scan, method)。"""
    v_red, v_ox, decomp_red, decomp_ox, scan = compute_ec_window_gpd(
        entries, target_entry, li_ref, tolerance
    )
    if v_red is not None:
        return v_red, v_ox, decomp_red, decomp_ox, scan, "GPD"
    print("  GPD 未找到稳定窗口，尝试 element profile（亚稳相）")
    v_red, v_ox, decomp_red, decomp_ox = compute_ec_window_profile(
        entries, target_entry, li_ref, tolerance
    )
    if v_red is not None:
        return v_red, v_ox, decomp_red, decomp_ox, scan, "Profile"
    return None, None, None, None, scan, "Failed"


# =============================================================================
# 输出
# =============================================================================

def write_dat(curve, v_red, v_ox, formula, method, path) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"# Electrochemical window data for {formula}\n# Method: {method}\n")
        handle.write(f"# V_red = {common.fmt(v_red, 6)} V, V_ox = {common.fmt(v_ox, 6)} V\n")
        handle.write("# Voltage(V)  E_above_hull(eV/atom)  Is_Stable(1=stable)\n")
        for point in curve:
            handle.write(f"{point['voltage']:.6f}  {point['e_above_hull']:.6f}  {int(point['is_stable'])}\n")
    print(f"  [数据] {path}")
    return path.rsplit("/", 1)[-1]


def plot_ec_window(curve, v_red, v_ox, decomp_red, decomp_ox, formula, method, path) -> str:
    plt = common.pyplot()
    fig, ax = plt.subplots(figsize=(10, 6))
    stable = [p for p in curve if p["is_stable"]]
    unstable = [p for p in curve if not p["is_stable"]]
    if unstable:
        ax.scatter([p["voltage"] for p in unstable], [p["e_above_hull"] for p in unstable],
                   c="#e74c3c", s=25, alpha=0.5, label="Unstable", zorder=2, edgecolors="none")
    if stable:
        ax.scatter([p["voltage"] for p in stable], [p["e_above_hull"] for p in stable],
                   c="#27ae60", s=50, marker="s", label="Stable", zorder=3,
                   edgecolors="black", linewidth=0.5)
    if v_red is not None and v_ox is not None:
        ax.axvline(v_red, color="#3498db", linestyle="--", linewidth=2, label=f"V_red = {v_red:.3f} V")
        ax.axvline(v_ox, color="#e67e22", linestyle="--", linewidth=2, label=f"V_ox = {v_ox:.3f} V")
        ax.axvspan(v_red, v_ox, alpha=0.08, color="green")
        trans = ax.get_xaxis_transform()
        box = dict(boxstyle="round", facecolor="white", alpha=0.85)
        if decomp_red:
            ax.text(v_red, 0.72, "Red: " + ", ".join(decomp_red), transform=trans,
                    fontsize=9, color="#3498db", ha="right", va="top", bbox=box)
        if decomp_ox:
            ax.text(v_ox, 0.72, "Ox: " + ", ".join(decomp_ox), transform=trans,
                    fontsize=9, color="#e67e22", ha="left", va="top", bbox=box)
    values = [p["e_above_hull"] for p in curve]
    ax.set_ylim(min(values) - 0.05, max(values) + 0.1)
    ax.set_xlabel("Voltage (V vs Li/Li$^+$)", fontsize=13)
    ax.set_ylabel("Energy Above Hull (eV/atom)", fontsize=13)
    ax.set_title(f"Electrochemical Stability Window — {formula}\n({method})", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图表] {path}")
    return path.rsplit("/", 1)[-1]


if __name__ == "__main__":
    raise SystemExit(common.cli_main(__import__(__name__)))

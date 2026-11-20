#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""弹性常数 C_ij 与多晶模量（B / G / E / ν）。

输入一个 CIF：MLIP 弛豫 -> ±应变中心差分应力 -> C_ij -> VRH 平均。

输出（<output-dir>/）：
    elastic.json                         {"status": "ok", "result": {...}}
    elastic_<formula>_properties.png     多晶弹性性质表
    elastic_<formula>_cij.png            弹性常数矩阵 C_ij 表

用法：
    python main/property_calculation/elastic.py --structure Li3PS4.cif --strain 0.005
"""

from __future__ import annotations

import argparse
import math
from typing import Dict

import numpy as np

import property_common as common

PROPERTY = "elastic"
NEEDS_MP = False
DESCRIPTION = "弹性常数 C_ij 与多晶模量（stress-strain 中心差分）"

EV_A3_TO_GPA = 160.21766208
AMU_TO_G_PER_CM3_PER_A3 = 1.66053906660
VOIGT_SHEAR_PAIRS = {3: (1, 2), 4: (0, 2), 5: (0, 1)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--strain", type=float, default=0.005, help="有限差分应变幅度")
    parser.add_argument("--symprec", type=float, default=0.01, help="空间群检测容差 (Å)")
    parser.add_argument("--relax-internal", action="store_true", help="每个应变后弛豫内坐标（relaxed-ion，较慢）")
    parser.add_argument("--relax-internal-fmax", type=float, default=0.05, help="内坐标弛豫 fmax (eV/Å)")
    parser.add_argument("--relax-internal-steps", type=int, default=100, help="内坐标弛豫最大步数")
    parser.add_argument("--n-directions", type=int, default=2000, help="单晶方向杨氏模量采样数")


def compute(prepared: common.Prepared, args: argparse.Namespace, context: common.Context) -> Dict:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        analyzer = SpacegroupAnalyzer(prepared.structure, symprec=args.symprec)
        space_group = {
            "symbol": analyzer.get_space_group_symbol(),
            "number": analyzer.get_space_group_number(),
            "crystal_system": analyzer.get_crystal_system(),
        }
    except Exception as exc:
        space_group = {"symbol": "N/A", "error": f"{type(exc).__name__}: {exc}"}

    atoms = prepared.atoms
    volume = float(atoms.get_volume())
    density = float(atoms.get_masses().sum()) * AMU_TO_G_PER_CM3_PER_A3 / volume
    print(f"  [弹性] 空间群 {space_group['symbol']}，应变 ±{args.strain}，12 次应力计算")
    constants = compute_elastic_constants(atoms, context.calculator, args) * EV_A3_TO_GPA

    eigenvalues = np.linalg.eigvalsh(constants)
    born_stable = bool(eigenvalues.min() > 0)
    compliance = np.linalg.inv(constants) if born_stable else np.linalg.pinv(constants)
    if not born_stable:
        print(f"  [警告] C_ij 非正定（最小本征值 {eigenvalues.min():.3f} GPa）")
    vrh = voigt_reuss_hill(constants, compliance)
    directional = directional_youngs(compliance, args.n_directions)
    print(
        f"  [结果] E={vrh['young']:.2f} GPa, B={vrh['bulk']['vrh']:.2f} GPa, "
        f"G={vrh['shear']['vrh']:.2f} GPa, ν={vrh['poisson']:.3f}"
    )

    prop_columns, prop_rows = _property_rows(vrh, directional, born_stable)
    cij_columns = ["C_ij (GPa)"] + [str(i) for i in range(1, 7)]
    cij_rows = [[str(i + 1)] + [common.fmt(v, 2) for v in row] for i, row in enumerate(constants)]
    subtitle = (
        f"MLIP: {context.mlip} | 空间群: {space_group['symbol']} | "
        f"密度: {density:.3f} g/cm³ | 应变: {args.strain:g}"
    )
    prefix = prepared.out_dir / f"elastic_{prepared.label}"
    files = {
        "properties_table": common.render_table(
            prefix.with_name(prefix.name + "_properties.png"),
            f"多晶弹性性质 — {prepared.formula}", subtitle,
            prop_columns, prop_rows, [0.24, 0.16, 0.60],
            left_columns=(2,), bold_columns=(1,), fontsize=10.5,
        ),
        "cij_table": common.render_table(
            prefix.with_name(prefix.name + "_cij.png"),
            f"弹性常数矩阵 C_ij (GPa) — {prepared.formula}", subtitle,
            cij_columns, cij_rows, [0.16] + [0.14] * 6,
            width=9.0, bold_columns=(0,), fontsize=10.5,
        ),
    }
    return {
        "parameters": {
            "strain": float(args.strain),
            "relax_internal": bool(args.relax_internal),
            "method": "stress-strain central difference",
        },
        "space_group": space_group,
        "volume_A3": volume,
        "density_g_cm3": density,
        "elastic_constants_GPa": constants,
        "compliance_1_GPa": compliance,
        "born_stable": born_stable,
        "bulk_modulus_GPa": vrh["bulk"],
        "shear_modulus_GPa": vrh["shear"],
        "youngs_modulus_GPa": {"vrh": vrh["young"], "single_crystal": directional},
        "poisson_ratio": vrh["poisson"],
        "pugh_ratio": vrh["pugh"],
        "vickers_hardness_GPa": vrh["vickers"],
        "universal_anisotropy": vrh["anisotropy"],
        "tables": {
            "properties": common.table_payload(prop_columns, prop_rows),
            "elastic_constants": common.table_payload(cij_columns, cij_rows),
        },
        "files": files,
    }


# =============================================================================
# 算法
# =============================================================================

def _deformation(mode: int, value: float) -> np.ndarray:
    strain = np.zeros((3, 3))
    if mode < 3:
        strain[mode, mode] = value
    else:
        i, j = VOIGT_SHEAR_PAIRS[mode]
        strain[i, j] = strain[j, i] = 0.5 * value
    return np.eye(3) + strain


def _stress(atoms, calculator, deformation, args) -> np.ndarray:
    work = atoms.copy()
    work.set_cell(work.get_cell().array @ deformation, scale_atoms=True)
    work.calc = calculator
    calculator.reset()
    if args.relax_internal:
        from ase.optimize import BFGS

        BFGS(work, logfile=None).run(fmax=args.relax_internal_fmax, steps=args.relax_internal_steps)
    return np.asarray(work.get_stress(voigt=True), dtype=float)


def compute_elastic_constants(atoms, calculator, args) -> np.ndarray:
    """C_ij (eV/Å³) by central differences of stress over ±strain in each Voigt mode."""
    constants = np.zeros((6, 6))
    for mode in range(6):
        plus = _stress(atoms, calculator, _deformation(mode, +args.strain), args)
        minus = _stress(atoms, calculator, _deformation(mode, -args.strain), args)
        constants[:, mode] = (plus - minus) / (2.0 * args.strain)
    return 0.5 * (constants + constants.T)


def voigt_reuss_hill(c: np.ndarray, s: np.ndarray) -> Dict:
    kv = (c[0, 0] + c[1, 1] + c[2, 2] + 2.0 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9.0
    gv = (c[0, 0] + c[1, 1] + c[2, 2] - (c[0, 1] + c[0, 2] + c[1, 2]) + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15.0
    kr = 1.0 / (s[0, 0] + s[1, 1] + s[2, 2] + 2.0 * (s[0, 1] + s[0, 2] + s[1, 2]))
    gr = 15.0 / (4.0 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4.0 * (s[0, 1] + s[0, 2] + s[1, 2])
                 + 3.0 * (s[3, 3] + s[4, 4] + s[5, 5]))
    bulk, shear = 0.5 * (kv + kr), 0.5 * (gv + gr)
    return {
        "bulk": {"voigt": kv, "reuss": kr, "vrh": bulk},
        "shear": {"voigt": gv, "reuss": gr, "vrh": shear},
        "young": 9.0 * bulk * shear / (3.0 * bulk + shear),
        "poisson": (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear)),
        "pugh": bulk / shear if shear > 0 else None,
        # Chen's empirical hardness model; clamped at 0 for soft materials.
        "vickers": max(0.0, 2.0 * (shear ** 3 / bulk ** 2) ** 0.585 - 3.0) if bulk > 0 and shear > 0 else None,
        "anisotropy": 5.0 * gv / gr + kv / kr - 6.0 if gr > 0 and kr > 0 else None,
    }


def youngs_along(s: np.ndarray, direction) -> float:
    n = np.asarray(direction, dtype=float)
    n = n / np.linalg.norm(n)
    e = s @ np.array([n[0] ** 2, n[1] ** 2, n[2] ** 2, n[1] * n[2], n[0] * n[2], n[0] * n[1]])
    strain = np.array([
        [e[0], 0.5 * e[5], 0.5 * e[4]],
        [0.5 * e[5], e[1], 0.5 * e[3]],
        [0.5 * e[4], 0.5 * e[3], e[2]],
    ])
    axial = float(n @ strain @ n)
    return 1.0 / axial if axial > 0 else float("inf")


def directional_youngs(s: np.ndarray, count: int) -> Dict:
    index = np.arange(count) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / count)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * index
    directions = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
    values = np.array([youngs_along(s, n) for n in directions])
    values = values[np.isfinite(values) & (values > 0)]
    lo = float(values.min()) if values.size else None
    hi = float(values.max()) if values.size else None
    return {
        "min": lo,
        "max": hi,
        "mean": float(values.mean()) if values.size else None,
        "anisotropy": hi / lo if lo else None,
        "high_symmetry": {
            label: youngs_along(s, vector)
            for label, vector in (("[100]", [1, 0, 0]), ("[010]", [0, 1, 0]), ("[001]", [0, 0, 1]),
                                  ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1]))
        },
    }


def _property_rows(vrh: Dict, directional: Dict, born_stable: bool):
    poisson, pugh, hardness, anisotropy = vrh["poisson"], vrh["pugh"], vrh["vickers"], vrh["anisotropy"]
    rows = [
        ["杨氏模量 E", common.fmt(vrh["young"], 2, "GPa"),
         f"多晶 VRH 平均；单晶方向范围 {common.fmt(directional['min'], 2)}–{common.fmt(directional['max'], 2)} GPa"],
        ["体模量 B (Hill)", common.fmt(vrh["bulk"]["vrh"], 2, "GPa"),
         f"Voigt {common.fmt(vrh['bulk']['voigt'], 2)} / Reuss {common.fmt(vrh['bulk']['reuss'], 2)}"],
        ["剪切模量 G (Hill)", common.fmt(vrh["shear"]["vrh"], 2, "GPa"),
         f"Voigt {common.fmt(vrh['shear']['voigt'], 2)} / Reuss {common.fmt(vrh['shear']['reuss'], 2)}"],
        ["泊松比 ν", common.fmt(poisson, 3),
         "典型韧性范围 (0.33–0.40)" if 0.33 <= poisson <= 0.40 else "不在典型韧性范围 (0.33–0.40)"],
        ["Pugh 比 B/G", common.fmt(pugh, 2),
         "N/A" if pugh is None else f"{pugh:.2f} {'> 1.75 → 韧性' if pugh > 1.75 else '≤ 1.75 → 脆性'}"],
        ["维氏硬度 H_V", common.fmt(hardness, 2, "GPa"),
         "N/A" if hardness is None else "低于经验公式适用范围，记为 0（软材料）" if hardness <= 0 else "越大越硬"],
        ["通用各向异性 A_U", common.fmt(anisotropy, 2),
         "N/A" if anisotropy is None else "近各向同性（0 = 各向同性）" if anisotropy < 0.1 else "存在明显弹性各向异性（0 = 各向同性）"],
        ["力学稳定性", "稳定" if born_stable else "不稳定",
         "C_ij 正定（满足 Born 判据）" if born_stable else "C_ij 非正定（不满足 Born 判据）"],
    ]
    return ["性质", "数值", "说明"], rows


if __name__ == "__main__":
    raise SystemExit(common.cli_main(__import__(__name__)))

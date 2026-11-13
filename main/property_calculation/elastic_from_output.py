#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 MLIP 计算结构生成结果的弹性常数与杨氏模量。

读取结构生成流程的产物：
    <output-root>/<target-formula>/best_structure.cif
    <output-root>/<target-formula>/summary.json

流程：
  1. 用所选 MLIP 对结构做 0K 弛豫（默认同时弛豫晶胞）。
  2. 对 6 个 Voigt 应变模式做 ±δ，读取应力并用中心差分得到 C_ij（12 次应力）。
  3. 求柔度矩阵 S = C^-1，给出 Voigt-Reuss-Hill 平均体模量/剪切模量、
     多晶杨氏模量，以及沿不同晶向的单晶杨氏模量。
  4. 结果写回目标目录：
        <target-dir>/elastic.json
        <target-dir>/relaxed_elastic.cif      (默认弛豫时)
        <target-dir>/elastic_<formula>_summary.png       (性质汇总表，默认生成)
        <target-dir>/elastic_<formula>_directional.png  (--plots)
     并在运行根目录汇总：
        <output-root>/elastic_summary.csv

用法：
    python main/property_calculation/elastic_from_output.py \
        --root main/output/LPSC-exp/mattersim-1M

    # 单个结构
    python main/property_calculation/elastic_from_output.py \
        --structure main/output/LPSC-exp/mattersim-1M/Li5.7PS4.7Cl1.3/best_structure.cif \
        --mlip chgnet --no-relax

    # 生成结束后自动接续（batch_generate）
    python main/batch_generate.py --profile profiles/LPSC-exp.jsonc --elastic
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MAIN_DIR.parent
for _path in (SCRIPT_DIR, MAIN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from mlip_env import ensure_mlip_env
from potentials import MLIP_CHOICES, create_potential, resolve_device

EV_A3_TO_GPA = 160.21766208
AMU_TO_G_PER_CM3_PER_A3 = 1.66053906660

VOIGT_SHEAR_PAIRS = {3: (1, 2), 4: (0, 2), 5: (0, 1)}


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


def build_calculator(mlip: str, model: Optional[str], device: str):
    if mlip == "mattersim":
        from mattersim.forcefield.potential import MatterSimCalculator

        wrapper = create_potential(mlip, device=device, model=model)
        calculator = MatterSimCalculator(
            potential=wrapper.potential, device=wrapper.device
        )
        return calculator, wrapper.device

    wrapper = create_potential(mlip, device=device, model=model)
    return wrapper.calculator, getattr(wrapper, "device", resolve_device(device))


def relax_atoms(atoms, calculator, fmax: float, steps: int, relax_cell: bool):
    from ase.optimize import BFGS

    atoms.calc = calculator
    calculator.reset()
    if relax_cell:
        from ase.filters import FrechetCellFilter

        optimizer = BFGS(FrechetCellFilter(atoms), logfile=None)
    else:
        optimizer = BFGS(atoms, logfile=None)
    optimizer.run(fmax=fmax, steps=steps)
    return {
        "converged": bool(optimizer.converged()),
        "steps": int(optimizer.get_number_of_steps()),
    }


def _add_strain(matrix: np.ndarray, mode: int, value: float) -> None:
    if mode < 3:
        matrix[mode, mode] += value
        return
    i, j = VOIGT_SHEAR_PAIRS[mode]
    matrix[i, j] += 0.5 * value
    matrix[j, i] += 0.5 * value


def _deformation(mode_a: int, value_a: float, mode_b: Optional[int] = None,
                 value_b: float = 0.0) -> np.ndarray:
    strain = np.zeros((3, 3))
    _add_strain(strain, mode_a, value_a)
    if mode_b is not None:
        _add_strain(strain, mode_b, value_b)
    return np.eye(3) + strain


def _strained_atoms(
    atoms,
    calculator,
    deformation: np.ndarray,
    relax_internal: bool = False,
    fmax: float = 0.05,
    steps: int = 100,
):
    work = atoms.copy()
    cell = work.get_cell().array @ deformation
    work.set_cell(cell, scale_atoms=True)
    work.calc = calculator
    calculator.reset()
    if relax_internal:
        from ase.optimize import BFGS

        optimizer = BFGS(work, logfile=None)
        optimizer.run(fmax=fmax, steps=steps)
        work.calc = calculator
        calculator.reset()
    return work


def compute_elastic_constants(
    atoms,
    calculator,
    strain: float,
    relax_internal: bool = False,
    fmax: float = 0.05,
    relax_steps: int = 100,
) -> Tuple[np.ndarray, float]:
    reference_volume = float(atoms.get_volume())
    constants = np.zeros((6, 6))
    for mode in range(6):
        plus = _strained_atoms(
            atoms,
            calculator,
            _deformation(mode, +strain),
            relax_internal=relax_internal,
            fmax=fmax,
            steps=relax_steps,
        )
        minus = _strained_atoms(
            atoms,
            calculator,
            _deformation(mode, -strain),
            relax_internal=relax_internal,
            fmax=fmax,
            steps=relax_steps,
        )
        stress_plus = np.asarray(plus.get_stress(voigt=True), dtype=float)
        stress_minus = np.asarray(minus.get_stress(voigt=True), dtype=float)
        constants[:, mode] = (stress_plus - stress_minus) / (2.0 * strain)

    return 0.5 * (constants + constants.T), reference_volume


def voigt_reuss_hill(constants: np.ndarray, compliance: np.ndarray) -> Dict[str, float]:
    c = constants
    kv = ((c[0, 0] + c[1, 1] + c[2, 2]) + 2.0 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9.0
    gv = (
        (c[0, 0] + c[1, 1] + c[2, 2])
        - (c[0, 1] + c[0, 2] + c[1, 2])
        + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])
    ) / 15.0
    kr = 1.0 / (
        (compliance[0, 0] + compliance[1, 1] + compliance[2, 2])
        + 2.0 * (compliance[0, 1] + compliance[0, 2] + compliance[1, 2])
    )
    gr = 15.0 / (
        4.0 * (compliance[0, 0] + compliance[1, 1] + compliance[2, 2])
        - 4.0 * (compliance[0, 1] + compliance[0, 2] + compliance[1, 2])
        + 3.0 * (compliance[3, 3] + compliance[4, 4] + compliance[5, 5])
    )
    bulk = 0.5 * (kv + kr)
    shear = 0.5 * (gv + gr)
    young = 9.0 * bulk * shear / (3.0 * bulk + shear)
    poisson = (3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear))
    pugh = bulk / shear if shear > 0 else None
    vickers = (
        max(0.0, 2.0 * (shear ** 3 / bulk ** 2) ** 0.585 - 3.0)
        if bulk > 0 and shear > 0
        else None
    )
    pugh_class = (
        "ductile" if pugh is not None and pugh > 1.75 else "brittle"
    )
    anisotropy = (
        5.0 * gv / gr + kv / kr - 6.0
        if gr > 0 and kr > 0
        else None
    )
    return {
        "bulk_voigt_GPa": float(kv),
        "bulk_reuss_GPa": float(kr),
        "bulk_vrh_GPa": float(bulk),
        "shear_voigt_GPa": float(gv),
        "shear_reuss_GPa": float(gr),
        "shear_vrh_GPa": float(shear),
        "young_vrh_GPa": float(young),
        "poisson_vrh": float(poisson),
        "pugh_ratio": pugh,
        "pugh_class": pugh_class,
        "vickers_hardness_GPa": vickers,
        "universal_anisotropy": anisotropy,
    }


def youngs_along(compliance: np.ndarray, direction: np.ndarray) -> float:
    n = np.asarray(direction, dtype=float)
    n = n / np.linalg.norm(n)
    stress_voigt = np.array(
        [n[0] ** 2, n[1] ** 2, n[2] ** 2, n[1] * n[2], n[0] * n[2], n[0] * n[1]]
    )
    strain_voigt = compliance @ stress_voigt
    strain = np.array(
        [
            [strain_voigt[0], 0.5 * strain_voigt[5], 0.5 * strain_voigt[4]],
            [0.5 * strain_voigt[5], strain_voigt[1], 0.5 * strain_voigt[3]],
            [0.5 * strain_voigt[4], 0.5 * strain_voigt[3], strain_voigt[2]],
        ]
    )
    axial = float(n @ strain @ n)
    if axial <= 0:
        return float("inf")
    return 1.0 / axial


def fibonacci_sphere(count: int) -> np.ndarray:
    indices = np.arange(count) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / count)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * indices
    return np.column_stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    )


def directional_youngs(compliance: np.ndarray, count: int) -> Dict[str, object]:
    directions = fibonacci_sphere(count)
    values = np.array([youngs_along(compliance, n) for n in directions])
    values = values[np.isfinite(values) & (values > 0)]
    named = {
        "[100]": youngs_along(compliance, [1, 0, 0]),
        "[010]": youngs_along(compliance, [0, 1, 0]),
        "[001]": youngs_along(compliance, [0, 0, 1]),
        "[110]": youngs_along(compliance, [1, 1, 0]),
        "[111]": youngs_along(compliance, [1, 1, 1]),
    }
    minimum = float(values.min()) if values.size else None
    maximum = float(values.max()) if values.size else None
    return {
        "min_GPa": minimum,
        "max_GPa": maximum,
        "mean_GPa": float(values.mean()) if values.size else None,
        "anisotropy": float(maximum / minimum)
        if minimum and minimum > 0
        else None,
        "high_symmetry_GPa": {key: float(value) for key, value in named.items()},
    }


def plot_directional(compliance: np.ndarray, formula: str, prefix: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angles = np.linspace(0.0, 2.0 * np.pi, 360)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), subplot_kw={"projection": "polar"})
    for axis, plane in zip(axes, ("xy", "xz")):
        if plane == "xy":
            directions = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
        else:
            directions = np.column_stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)])
        values = np.array([youngs_along(compliance, n) for n in directions])
        axis.plot(angles, values, color="#2c7fb8", linewidth=1.6)
        axis.set_title(f"{plane} plane", fontsize=10)
        axis.set_rlabel_position(135)
    fig.suptitle(f"Directional Young's modulus — {formula}", fontsize=12)
    fig.tight_layout()
    path = f"{prefix}_directional.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_property_table(payload: Dict, formula: str, prefix: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def number(value, digits: int = 2) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "N/A"

    bulk = payload.get("bulk_modulus_GPa") or {}
    shear = payload.get("shear_modulus_GPa") or {}
    young = payload.get("youngs_modulus_GPa") or {}
    derived = payload.get("derived") or {}
    single = young.get("single_crystal") or {}
    e_min = single.get("min")
    e_max = single.get("max")
    poisson = payload.get("poisson_ratio_vrh")
    pugh = derived.get("pugh_ratio")
    hardness = derived.get("vickers_hardness_GPa")
    anisotropy = derived.get("universal_anisotropy")
    stable = bool(derived.get("born_stable"))

    if poisson is None:
        poisson_note = "N/A"
    elif 0.33 <= float(poisson) <= 0.40:
        poisson_note = "typical ductile range (0.33-0.40)"
    else:
        poisson_note = "outside typical ductile range (0.33-0.40)"
    if pugh is None:
        pugh_note = "N/A"
    elif float(pugh) > 1.75:
        pugh_note = f"{number(pugh)} > 1.75 -> ductile"
    else:
        pugh_note = f"{number(pugh)} <= 1.75 -> brittle"
    if hardness is None:
        hardness_note = "N/A"
    elif float(hardness) <= 0:
        hardness_note = "below empirical formula range; reported as 0 (soft)"
    else:
        hardness_note = "higher = harder / more wear resistant"
    if anisotropy is None:
        anisotropy_note = "N/A"
    elif float(anisotropy) < 0.1:
        anisotropy_note = "near isotropic (0 = isotropic)"
    else:
        anisotropy_note = "noticeable elastic anisotropy (0 = isotropic)"
    stability_note = (
        "C_ij matrix is positive definite (Born criterion satisfied)"
        if stable
        else "C_ij matrix is not positive definite"
    )

    rows = [
        [
            "Young's modulus E",
            f"{number(young.get('vrh'))} GPa",
            "polycrystal VRH average; single-crystal directions "
            f"{number(e_min)}-{number(e_max)} GPa",
        ],
        [
            "Bulk modulus B (Hill)",
            f"{number(bulk.get('vrh'))} GPa",
            f"Voigt {number(bulk.get('voigt'))} / Reuss {number(bulk.get('reuss'))}",
        ],
        [
            "Shear modulus G (Hill)",
            f"{number(shear.get('vrh'))} GPa",
            f"Voigt {number(shear.get('voigt'))} / Reuss {number(shear.get('reuss'))}",
        ],
        ["Poisson's ratio v", number(poisson, 3), poisson_note],
        ["Pugh ratio B/G", number(pugh), pugh_note],
        ["Vickers hardness H_V", f"{number(hardness)} GPa", hardness_note],
        ["Universal anisotropy A_U", number(anisotropy), anisotropy_note],
        ["Mechanical stability", "stable" if stable else "unstable", stability_note],
    ]

    constants = payload.get("elastic_constants_GPa") or []
    matrix_header = ["C_ij (GPa)"] + [str(index) for index in range(1, 7)]
    matrix_rows = []
    for index, row in enumerate(constants[:6], start=1):
        values = []
        for value in row[:6]:
            try:
                text = f"{float(value):.2f}"
            except (TypeError, ValueError):
                text = "N/A"
            values.append("0.00" if text in {"-0.00", "0.00"} else text)
        matrix_rows.append([str(index)] + values)

    fig = plt.figure(figsize=(12.5, 9.5))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.85], hspace=0.28)
    ax_props = fig.add_subplot(grid[0])
    ax_props.axis("off")
    ax_matrix = fig.add_subplot(grid[1])
    ax_matrix.axis("off")

    fig.suptitle(
        f"Elastic properties - {formula}",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        "MLIP: {mlip} | space group: {sg} | density: {rho} g/cm3 | strain: {strain}".format(
            mlip=payload.get("mlip", "N/A"),
            sg=(payload.get("space_group") or {}).get("symbol", "N/A"),
            rho=number(payload.get("density_g_cm3"), 3),
            strain=number(payload.get("strain"), 3),
        ),
        ha="center",
        fontsize=10,
        color="#555555",
    )

    ax_props.set_title("Polycrystalline elastic properties", fontsize=13, pad=8)
    props = ax_props.table(
        cellText=rows,
        colLabels=["Property", "Value", "Remark"],
        colWidths=[0.26, 0.17, 0.57],
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.92],
    )
    props.auto_set_font_size(False)
    props.set_fontsize(10.5)

    ax_matrix.set_title("Elastic constants matrix C_ij (GPa)", fontsize=13, pad=8)
    matrix = ax_matrix.table(
        cellText=matrix_rows,
        colLabels=matrix_header,
        colWidths=[0.16] + [0.14] * 6,
        cellLoc="center",
        loc="center",
        bbox=[0.17, 0.0, 0.66, 0.88],
    )
    matrix.auto_set_font_size(False)
    matrix.set_fontsize(10.5)

    for table in (props, matrix):
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor("#d5d8dc")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#f4f6f7")
            if row > 0 and column == 2:
                text = cell.get_text()
                text.set_ha("left")
                text.set_position((0.02, 0.5))
            if row > 0 and column == 1:
                cell.set_text_props(fontweight="bold")

    path = f"{prefix}_summary.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def run_one(
    target: Dict,
    args: argparse.Namespace,
    calculator,
    device: str,
) -> Dict:
    cif_path: Path = target["cif"]
    out_dir: Path = target["dir"]
    formula = target["formula"]

    print(f"\n{'=' * 70}")
    print(f"[目标] {formula}")
    print(f"  结构: {cif_path}")

    structure = parse_structure(cif_path)
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=args.symprec)
        space_group = {
            "symbol": analyzer.get_space_group_symbol(),
            "number": analyzer.get_space_group_number(),
            "crystal_system": analyzer.get_crystal_system(),
            "symprec": float(args.symprec),
            "symmetry_constrained": False,
        }
        print(
            f"  [对称性] {space_group['symbol']} "
            f"(#{space_group['number']}, {space_group['crystal_system']})"
        )
    except Exception as exc:
        space_group = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"  [对称性] 检测失败: {space_group['error']}")
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.pbc = True

    relax_info = {"relaxed": False, "converged": None, "steps": None, "fmax": args.fmax}
    if not args.no_relax:
        print(
            f"  [弛豫] MLIP={args.mlip}, 晶胞={'是' if args.relax_cell else '否'}, "
            f"fmax={args.fmax} eV/Å, max_steps={args.relax_steps}"
        )
        relax_info.update(
            relax_atoms(
                atoms,
                calculator,
                fmax=args.fmax,
                steps=args.relax_steps,
                relax_cell=args.relax_cell,
            )
        )
        relax_info["relaxed"] = True
        print(
            f"  [弛豫] {'收敛' if relax_info['converged'] else '未完全收敛'}, "
            f"{relax_info['steps']} 步"
        )

    relaxed_file = None
    if relax_info["relaxed"]:
        relaxed_file = out_dir / "relaxed_elastic.cif"
        AseAtomsAdaptor.get_structure(atoms).to(filename=str(relaxed_file))

    volume = float(atoms.get_volume())
    density = float(atoms.get_masses().sum()) * AMU_TO_G_PER_CM3_PER_A3 / volume
    print(
        f"  [弹性] method=stress-strain, 应变幅度={args.strain}, "
        f"体积={volume:.2f} Å³, 共 12 次应力计算"
    )
    if args.relax_internal:
        print("  [弹性] relaxed-ion：每个应变后弛豫内坐标（较慢）")

    constants_eva3, reference_volume = compute_elastic_constants(
        atoms,
        calculator,
        args.strain,
        relax_internal=args.relax_internal,
        fmax=args.relax_internal_fmax,
        relax_steps=args.relax_internal_steps,
    )
    constants = constants_eva3 * EV_A3_TO_GPA
    method_label = "stress-strain central difference"
    zener = (
        2.0 * float(constants[3, 3]) / float(constants[0, 0] - constants[0, 1])
        if abs(float(constants[0, 0] - constants[0, 1])) > 1e-9
        else None
    )

    eigenvalues = np.linalg.eigvalsh(constants)
    positive_definite = bool(eigenvalues.min() > 0)
    if positive_definite:
        compliance = np.linalg.inv(constants)
    else:
        compliance = np.linalg.pinv(constants)
        print(f"  [警告] C 非正定 (min eigenvalue={eigenvalues.min():.3f} GPa)，"
              "结构可能不稳定或应变过大/弛豫不足")

    vrh = voigt_reuss_hill(constants, compliance)
    directional = directional_youngs(compliance, args.n_directions)

    print(
        f"  [结果] E_VRH={vrh['young_vrh_GPa']:.1f} GPa, "
        f"K_VRH={vrh['bulk_vrh_GPa']:.1f} GPa, "
        f"G_VRH={vrh['shear_vrh_GPa']:.1f} GPa, "
        f"ν={vrh['poisson_vrh']:.3f}"
    )
    high = directional["high_symmetry_GPa"]
    print(
        f"         E_min={directional['min_GPa']:.1f}, "
        f"E_max={directional['max_GPa']:.1f} GPa, "
        f"各向异性={directional['anisotropy']:.2f}"
    )
    print(
        f"  [口径] E_VRH（多晶平均，报告值）={vrh['young_vrh_GPa']:.2f} GPa；"
        f"单晶方向 [100]={high['[100]']:.1f}, [110]={high['[110]']:.1f}, "
        f"[111]={high['[111]']:.1f} GPa（不可与 E_VRH 直接比较）"
    )
    if zener is not None:
        print(f"  [Zener] A = 2C44/(C11-C12) = {zener:.3f}")

    plot_path = None
    if args.plots:
        plot_path = plot_directional(
            compliance, formula, str(out_dir / f"elastic_{safe_name(formula)}")
        )
        print(f"  [图表] {plot_path}")

    payload = {
        "formula": formula,
        "structure_file": str(cif_path),
        "relaxed_structure_file": str(relaxed_file) if relaxed_file else None,
        "mlip": args.mlip,
        "model": args.model or "default",
        "device": device,
        "space_group": space_group,
        "strain": float(args.strain),
        "relax": relax_info,
        "volume_A3": volume,
        "reference_volume_A3": reference_volume,
        "density_g_cm3": density,
        "positive_definite": positive_definite,
        "elastic_constants_GPa": constants.tolist(),
        "compliance_1_GPa": compliance.tolist(),
        "bulk_modulus_GPa": {
            "voigt": vrh["bulk_voigt_GPa"],
            "reuss": vrh["bulk_reuss_GPa"],
            "vrh": vrh["bulk_vrh_GPa"],
        },
        "shear_modulus_GPa": {
            "voigt": vrh["shear_voigt_GPa"],
            "reuss": vrh["shear_reuss_GPa"],
            "vrh": vrh["shear_vrh_GPa"],
        },
        "youngs_modulus_GPa": {
            "vrh": vrh["young_vrh_GPa"],
            "polycrystal_vrh": vrh["young_vrh_GPa"],
            "single_crystal": {
                "min": directional["min_GPa"],
                "max": directional["max_GPa"],
                "mean": directional["mean_GPa"],
                "anisotropy": directional["anisotropy"],
                "high_symmetry": directional["high_symmetry_GPa"],
            },
            "min": directional["min_GPa"],
            "max": directional["max_GPa"],
            "mean": directional["mean_GPa"],
            "anisotropy": directional["anisotropy"],
            "high_symmetry": directional["high_symmetry_GPa"],
            "definition": (
                "vrh/polycrystal_vrh = 9 B_VRH G_VRH/(3 B_VRH+G_VRH); "
                "single_crystal = directional E(n) from compliance S"
            ),
        },
        "zener_anisotropy_A": zener,
        "poisson_ratio_vrh": vrh["poisson_vrh"],
        "derived": {
            "pugh_ratio": vrh["pugh_ratio"],
            "pugh_class": vrh["pugh_class"],
            "vickers_hardness_GPa": vrh["vickers_hardness_GPa"],
            "universal_anisotropy": vrh["universal_anisotropy"],
            "born_stable": positive_definite,
        },
        "method": method_label,
        "relax_internal": bool(args.relax_internal),
        "plot": plot_path,
    }
    try:
        table_path = plot_property_table(
            payload, formula, str(out_dir / f"elastic_{safe_name(formula)}")
        )
        payload["summary_table_png"] = table_path
        print(f"  [表格] {table_path}")
    except Exception as exc:
        print(f"  [表格] 生成失败(不影响结果): {exc}")
    write_json(out_dir / "elastic.json", payload)
    print(f"  [输出] {out_dir / 'elastic.json'}")

    row = {
        "formula": formula,
        "status": "done",
        "mlip": args.mlip,
        "model": args.model or "default",
        "space_group": space_group.get("symbol", ""),
        "space_group_number": space_group.get("number", ""),
        "young_vrh_GPa": round(vrh["young_vrh_GPa"], 3),
        "bulk_vrh_GPa": round(vrh["bulk_vrh_GPa"], 3),
        "shear_vrh_GPa": round(vrh["shear_vrh_GPa"], 3),
        "poisson_vrh": round(vrh["poisson_vrh"], 4),
        "young_min_GPa": round(directional["min_GPa"], 3)
        if directional["min_GPa"] is not None
        else None,
        "young_max_GPa": round(directional["max_GPa"], 3)
        if directional["max_GPa"] is not None
        else None,
        "anisotropy": round(directional["anisotropy"], 3)
        if directional["anisotropy"] is not None
        else None,
        "c11_GPa": round(float(constants[0, 0]), 3),
        "c12_GPa": round(float(constants[0, 1]), 3),
        "c44_GPa": round(float(constants[3, 3]), 3),
        "pugh_ratio": round(vrh["pugh_ratio"], 3)
        if vrh["pugh_ratio"] is not None
        else None,
        "pugh_class": vrh["pugh_class"],
        "vickers_hardness_GPa": round(vrh["vickers_hardness_GPa"], 3)
        if vrh["vickers_hardness_GPa"] is not None
        else None,
        "universal_anisotropy": round(vrh["universal_anisotropy"], 3)
        if vrh["universal_anisotropy"] is not None
        else None,
        "born_stable": positive_definite,
        "method": method_label,
        "zener_anisotropy_A": round(zener, 3) if zener is not None else None,
        "volume_A3": round(volume, 3),
        "positive_definite": positive_definite,
        "output_dir": str(out_dir),
        "error": "",
    }
    return row


def write_summary(rows: Sequence[Dict], path: Path) -> None:
    fields = [
        "formula", "status", "mlip", "model",
        "space_group", "space_group_number",
        "young_vrh_GPa", "bulk_vrh_GPa", "shear_vrh_GPa", "poisson_vrh",
        "young_min_GPa", "young_max_GPa", "anisotropy",
        "c11_GPa", "c12_GPa", "c44_GPa",
        "pugh_ratio", "pugh_class", "vickers_hardness_GPa",
        "universal_anisotropy", "born_stable", "method",
        "zener_anisotropy_A", "volume_A3", "positive_definite",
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
        description="用 MLIP 计算结构生成结果的弹性常数与杨氏模量",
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
        "--mlip",
        default="chgnet",
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="MLIP 后端（机械性能默认 CHGNet）",
    )
    parser.add_argument("--model", default=None, help="模型简称或权重路径")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument("--strain", type=float, default=0.005, help="有限差分应变幅度")
    parser.add_argument("--symprec", type=float, default=0.01, help="空间群检测容差 (Å)")
    parser.add_argument(
        "--relax-internal",
        action="store_true",
        help="每个应变后弛豫内坐标（relaxed-ion；更慢）",
    )
    parser.add_argument("--relax-internal-fmax", type=float, default=0.05, help="内坐标弛豫 fmax (eV/Å)")
    parser.add_argument("--relax-internal-steps", type=int, default=100, help="内坐标弛豫最大步数")
    parser.add_argument("--fmax", type=float, default=0.05, help="弛豫力收敛阈值 (eV/Å)")
    parser.add_argument("--relax-steps", type=int, default=200, help="弛豫最大步数")
    parser.add_argument("--no-relax", action="store_true", help="直接使用输入结构，不做弛豫")
    parser.add_argument(
        "--no-relax-cell",
        dest="relax_cell",
        action="store_false",
        help="只弛豫原子位置，不弛豫晶胞",
    )
    parser.set_defaults(relax_cell=True)
    parser.add_argument(
        "--n-directions",
        type=int,
        default=2000,
        help="方向采样数（用于 min/max/mean 和孪晶各向异性）",
    )
    parser.add_argument("--plots", action="store_true", help="导出 xy/xz 面方向杨氏模量极坐标图")
    parser.add_argument("--include-stages", action="store_true", help="同时扫描 _stages 中间结构")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标")
    parser.add_argument("--skip-existing", action="store_true", help="已有 elastic.json 的目标跳过")
    parser.add_argument("--summary-out", default=None, help="汇总 CSV 路径")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ensure_mlip_env(args.mlip)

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
            targets = [t for t in targets if not (t["dir"] / "elastic.json").is_file()]
        if args.limit:
            targets = targets[: args.limit]

    if not targets:
        if args.skip_existing:
            print("所有目标都已有 elastic.json，跳过")
            return 0
        print("没有找到可处理的目标（需要 summary.json + best_structure.cif）", file=sys.stderr)
        return 2

    try:
        calculator, device = build_calculator(args.mlip, args.model, args.device)
    except Exception as exc:
        print(f"加载 MLIP 失败 ({args.mlip}): {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(
        f"[规划] 共 {len(targets)} 个目标, MLIP={args.mlip}, "
        f"model={args.model or 'default'}, device={device}"
    )
    rows: List[Dict] = []
    for index, target in enumerate(targets, start=1):
        print(f"\n[{index}/{len(targets)}] {target['formula']}")
        try:
            rows.append(run_one(target, args, calculator, device))
        except Exception as exc:
            print(f"  [失败] {type(exc).__name__}: {exc}", file=sys.stderr)
            rows.append(
                {
                    "formula": target["formula"],
                    "status": "failed",
                    "mlip": args.mlip,
                    "model": args.model or "default",
                    "output_dir": str(target["dir"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if args.summary_out:
        summary_path = Path(args.summary_out).expanduser()
    else:
        summary_path = Path(roots[0]).expanduser().resolve() / "elastic_summary.csv"
    write_summary(rows, summary_path)

    ok = sum(1 for row in rows if row["status"] == "done")
    print(f"[完成] done={ok} 其他={len(rows) - ok} 总计={len(rows)}")
    return 0 if rows and ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

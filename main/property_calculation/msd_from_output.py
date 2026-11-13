#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 MLIP 跑 MD 并计算结构生成结果的 MSD / 自扩散系数。

读取结构生成流程的产物：
    <output-root>/<target-formula>/best_structure.cif
    <output-root>/<target-formula>/summary.json

流程：
  1. 可选 MLIP 0K 弛豫。
  2. 按所选系综跑 MD（默认 NVT Langevin）：先平衡，再采样。
  3. 用最小镜像累积未折叠坐标，计算选定元素（默认 Li）的 MSD(t)。
  4. 对 MSD 线性区间拟合，得到自扩散系数 D = slope / 6。
  5. 由 Nernst-Einstein 关系给出离子电导率 sigma = n q^2 D / (k_B T)。
  6. 支持 NVT（Langevin）/ NPT（Berendsen）/ NVE（VelocityVerlet）系综。
  7. 结果写回目标目录：
        <target-dir>/msd.json          (D, conductivity_S_cm, ensemble)
        <target-dir>/msd_<formula>.dat
        <target-dir>/msd_<formula>.png       (--plots)
     并在运行根目录汇总：
        <output-root>/msd_summary.csv

用法：
    python main/property_calculation/msd_from_output.py \
        --root main/output/LPSC-exp/mattersim-1M

    # 单个结构
    python main/property_calculation/msd_from_output.py \
        --structure main/output/LPSC-exp/mattersim-1M/Li5.7PS4.7Cl1.3/best_structure.cif \
        --mlip chgnet --temperature 600 --steps 5000

    # 生成结束后自动接续（batch_generate）
    python main/batch_generate.py --profile profiles/LPSC-exp.jsonc --msd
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

import numpy as np

warnings.filterwarnings(
    "ignore", message="The 'pressure' parameter is deprecated.*"
)

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MAIN_DIR.parent
for _path in (SCRIPT_DIR, MAIN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pymatgen.core.structure import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifParser

from mlip_env import ensure_mlip_env
from plot_fonts import use_cjk_font
from potentials import MLIP_CHOICES, create_potential, resolve_device

A2_PER_FS_TO_CM2_PER_S = 0.1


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


def select_groups(atoms, species: Optional[Sequence[str]]) -> Dict[str, np.ndarray]:
    symbols = np.array(atoms.get_chemical_symbols())
    if species:
        names = [str(item) for item in species]
    elif "Li" in symbols:
        names = ["Li"]
    else:
        names = sorted(set(symbols.tolist()))

    groups: Dict[str, np.ndarray] = {}
    for name in names:
        if name.lower() == "all":
            groups["all"] = np.arange(len(atoms))
            continue
        indices = np.where(symbols == name)[0]
        if indices.size:
            groups[name] = indices
    if not groups:
        raise ValueError(f"结构中没有可跟踪的元素: {names}")
    return groups


def run_md(
    atoms,
    calculator,
    temperature: float,
    timestep_fs: float,
    friction: float,
    ensemble: str,
    pressure_gpa: float,
    equil_steps: int,
    steps: int,
    sample_interval: int,
    groups: Dict[str, np.ndarray],
    print_every: int,
    seed: Optional[int] = None,
    trajectory_path: Optional[Path] = None,
):
    from ase import units
    from ase.geometry import find_mic
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.verlet import VelocityVerlet
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    atoms.calc = calculator
    calculator.reset()
    if seed is not None:
        import random

        np.random.seed(int(seed))
        random.seed(int(seed))
    MaxwellBoltzmannDistribution(atoms, temperature_K=float(temperature))
    Stationary(atoms)

    timestep = float(timestep_fs) * units.fs
    if ensemble == "nve":
        dynamics = VelocityVerlet(atoms, timestep=timestep)
    elif ensemble == "npt":
        dynamics = NPTBerendsen(
            atoms,
            timestep=timestep,
            temperature_K=float(temperature),
            pressure_au=float(pressure_gpa) * units.GPa,
            compressibility_au=1e-5 / (1e5 * units.Pascal),
        )
    else:
        dynamics = Langevin(
            atoms,
            timestep=timestep,
            temperature_K=float(temperature),
            friction=float(friction),
        )

    trajectory = None
    if trajectory_path is not None:
        from ase.io import Trajectory

        trajectory = Trajectory(str(trajectory_path), "w", atoms)
        dynamics.attach(trajectory.write, interval=int(sample_interval))

    state = {"tag": "平衡", "total": int(equil_steps), "offset": 0}

    def progress():
        step = int(dynamics.get_number_of_steps()) - int(state["offset"])
        total = int(state["total"])
        if step % print_every == 0 or step == total:
            print(
                f"    [MD-{state['tag']}] {step}/{total} 步 | "
                f"t={step * timestep_fs:.1f} fs | T={atoms.get_temperature():.1f} K"
            )

    dynamics.attach(progress, interval=1)
    if equil_steps > 0:
        dynamics.run(int(equil_steps))

    production_start = int(dynamics.get_number_of_steps())
    state.update(tag="采样", total=int(steps), offset=production_start)
    reference = atoms.get_positions().copy()
    unwrapped = reference.copy()
    frames: Dict[str, List[np.ndarray]] = {name: [] for name in groups}
    times: List[float] = [0.0]
    volumes: List[float] = [float(atoms.get_volume())]
    temperatures: List[float] = [float(atoms.get_temperature())]
    for name, indices in groups.items():
        frames[name].append(unwrapped[indices].copy())
    warned_mic = False

    def record():
        nonlocal reference, unwrapped, warned_mic
        positions = atoms.get_positions()
        delta, _ = find_mic(
            positions - reference, atoms.get_cell(), atoms.get_pbc()
        )
        cell_lengths = np.linalg.norm(atoms.get_cell().array, axis=1)
        if not warned_mic and np.max(np.linalg.norm(delta, axis=1)) > 0.45 * cell_lengths.min():
            print(
                "  [警告] 采样间隔内位移超过盒子半边长，PBC 展开可能出错；"
                "请减小 --sample-interval。"
            )
            warned_mic = True
        unwrapped = unwrapped + delta
        reference = positions.copy()
        for name, indices in groups.items():
            frames[name].append(unwrapped[indices].copy())
        elapsed = int(dynamics.get_number_of_steps()) - production_start
        times.append(float(elapsed) * timestep_fs)
        volumes.append(float(atoms.get_volume()))
        temperatures.append(float(atoms.get_temperature()))

    dynamics.attach(record, interval=int(sample_interval))
    dynamics.run(int(steps))
    if trajectory is not None:
        trajectory.close()

    return times, frames, volumes, temperatures


def compute_msd(
    positions: np.ndarray, times: np.ndarray, max_lag_fraction: float
) -> Tuple[np.ndarray, np.ndarray]:
    count = positions.shape[0]
    max_lag = max(1, int((count - 1) * float(max_lag_fraction)))
    max_lag = min(max_lag, count - 1)
    msd = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        difference = positions[lag:] - positions[:-lag]
        msd[lag] = float(np.mean(np.sum(difference * difference, axis=2)))
    return times[: max_lag + 1].copy(), msd


def fit_diffusion(
    times: np.ndarray,
    msd: np.ndarray,
    fit_start: float,
    fit_end: float,
    dimension: int = 3,
) -> Dict[str, object]:
    if times.size < 3:
        return {
            "diffusion_coefficient_cm2_s": None,
            "slope_A2_fs": None,
            "intercept_A2": None,
            "r2": None,
            "fit_points": 0,
        }
    start = max(1, int(times.size * float(fit_start)))
    end = max(start + 2, int(times.size * float(fit_end)))
    end = min(end, times.size)
    fit_t = times[start:end]
    fit_y = msd[start:end]
    if fit_t.size < 2:
        return {
            "diffusion_coefficient_cm2_s": None,
            "slope_A2_fs": None,
            "intercept_A2": None,
            "r2": None,
            "fit_points": int(fit_t.size),
        }

    slope, intercept = np.polyfit(fit_t, fit_y, 1)
    prediction = slope * fit_t + intercept
    ss_res = float(np.sum((fit_y - prediction) ** 2))
    ss_tot = float(np.sum((fit_y - fit_y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "diffusion_coefficient_cm2_s": float(
            slope / (2.0 * int(dimension)) * A2_PER_FS_TO_CM2_PER_S
        ),
        "slope_A2_fs": float(slope),
        "intercept_A2": float(intercept),
        "r2": float(r2),
        "fit_points": int(fit_t.size),
    }


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _scientific(value, digits: int = 2) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if value == 0:
        return "0"
    import math

    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0**exponent)
    return f"{mantissa:.{digits}f}×10{str(exponent).translate(_SUPERSCRIPT)}"


def plot_msd(
    times: np.ndarray,
    curves: Dict[str, np.ndarray],
    formula: str,
    temperature: float,
    prefix: str,
    results: Optional[Dict[str, dict]] = None,
    fit_start: float = 0.2,
    fit_end: float = 0.8,
    metadata: Optional[Dict[str, object]] = None,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_cjk_font()

    results = results or {}
    metadata = metadata or {}
    times = np.asarray(times, dtype=float)
    time_ps = times / 1000.0
    colors = ["#2c7fb8", "#e67e22", "#27ae60", "#8e44ad", "#c0392b"]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    annotation_lines = []
    for index, (name, msd) in enumerate(curves.items()):
        color = colors[index % len(colors)]
        msd = np.asarray(msd, dtype=float)
        count = min(time_ps.size, msd.size)
        x_values = time_ps[:count]
        y_values = msd[:count]

        start = max(1, int(count * float(fit_start)))
        end = max(start + 2, int(count * float(fit_end)))
        end = min(end, count)
        if end - start >= 2:
            slope, intercept = np.polyfit(x_values[start:end], y_values[start:end], 1)
            fit_x = x_values[start:end]
            fit_y = slope * fit_x + intercept
            ax.axvspan(
                fit_x[0], fit_x[-1], color=color, alpha=0.07, linewidth=0
            )
            ax.plot(
                fit_x,
                fit_y,
                linestyle="--",
                linewidth=2.4,
                color=color,
                alpha=0.95,
                zorder=4,
            )

        data = results.get(name) or {}
        atoms = data.get("n_atoms")
        label = f"{name}（N={atoms}）" if atoms else name
        ax.plot(
            x_values,
            y_values,
            linewidth=1.8,
            color=color,
            label=label,
            zorder=3,
        )

        lines = [f"{name}"]
        if data.get("diffusion_coefficient_cm2_s") is not None:
            lines.append(f"D = {_scientific(data['diffusion_coefficient_cm2_s'])} cm²/s")
            sigma = data.get("conductivity_S_cm")
            lines.append(
                f"σ = {float(sigma):.2f} S/cm" if sigma is not None else "σ = N/A"
            )
            r2 = data.get("r2")
            lines.append(f"R² = {float(r2):.4f}" if r2 is not None else "R² = N/A")
            state = "扩散区" if data.get("diffusive") else "未进入扩散区"
            if not data.get("reliable", False):
                state += " · 短轨迹，仅供趋势参考"
            lines.append(state)
        annotation_lines.append("\n".join(lines))

    if annotation_lines:
        ax.text(
            0.03,
            0.97,
            "\n\n".join(annotation_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            linespacing=1.45,
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor="#ffffff",
                edgecolor="#bdc3c7",
                alpha=0.94,
            ),
            zorder=6,
        )

    temperature_text = metadata.get("temperature", temperature)
    subtitle_parts = [
        f"T = {float(temperature_text):.0f} K",
        f"系综 {metadata.get('ensemble', 'nvt').upper()}",
        f"MLIP {metadata.get('mlip', 'N/A')}",
    ]
    if metadata.get("sampling_ps") is not None:
        subtitle_parts.append(f"采样 {float(metadata['sampling_ps']):.1f} ps")
    subtitle = " | ".join(subtitle_parts)

    ax.set_xlabel("时间 (ps)", fontsize=12)
    ax.set_ylabel("MSD (Å²)", fontsize=12)
    ax.set_title(
        f"均方位移与离子扩散 — {formula}\n{subtitle}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#95a5a6")
    ax.spines["bottom"].set_color("#95a5a6")
    ax.tick_params(colors="#34495e")
    fig.tight_layout()
    path = f"{prefix}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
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
    atoms = AseAtomsAdaptor.get_atoms(structure)
    supercell = tuple(int(value) for value in args.supercell)
    if any(value > 1 for value in supercell):
        atoms = atoms.repeat(supercell)
        print(f"  [超胞] {supercell} -> {len(atoms)} atoms")
    atoms.pbc = True

    relax_info = {"relaxed": False, "converged": None, "steps": None}
    if args.relax:
        print(f"  [弛豫] fmax={args.fmax} eV/Å, max_steps={args.relax_steps}")
        relax_info.update(
            relax_atoms(
                atoms,
                calculator,
                fmax=args.fmax,
                steps=args.relax_steps,
                relax_cell=True,
            )
        )
        relax_info["relaxed"] = True
        print(
            f"  [弛豫] {'收敛' if relax_info['converged'] else '未完全收敛'}, "
            f"{relax_info['steps']} 步"
        )
        AseAtomsAdaptor.get_structure(atoms).to(
            filename=str(out_dir / "relaxed_msd.cif")
        )

    if all(value == 1 for value in supercell):
        min_length = float(np.min(atoms.cell.lengths()))
        if min_length < 15.0:
            print(
                f"  [提示] 未扩胞，最小盒长 {min_length:.1f} Å；小盒子可能低估 D，"
                "建议 --supercell 2 2 2。"
            )
    if float(args.temperature) < 500.0:
        print("  [提示] 温度 <500 K，固态离子跳跃少，MSD 统计可能不足。")

    groups = select_groups(atoms, args.species)
    print(
        f"  [MD] T={args.temperature:.0f} K, 平衡 {args.equil_steps} 步 + "
        f"采样 {args.steps} 步, dt={args.timestep} fs, "
        f"跟踪元素={list(groups)}"
    )
    trajectory_path = (
        out_dir / f"msd_{safe_name(formula)}.traj"
        if args.save_trajectory
        else None
    )
    times, frames, volumes, temperatures = run_md(
        atoms,
        calculator,
        temperature=args.temperature,
        timestep_fs=args.timestep,
        friction=args.friction,
        ensemble=args.ensemble,
        pressure_gpa=args.pressure_gpa,
        equil_steps=args.equil_steps,
        steps=args.steps,
        sample_interval=args.sample_interval,
        groups=groups,
        print_every=max(1, int(args.steps) // 10),
        seed=args.seed,
        trajectory_path=trajectory_path,
    )

    time_array = np.asarray(times, dtype=float)
    results: Dict[str, dict] = {}
    curves: Dict[str, np.ndarray] = {}
    for name, positions in frames.items():
        positions_array = np.asarray(positions, dtype=float)
        msd_times, msd = compute_msd(
            positions_array, time_array, args.max_lag_fraction
        )
        curves[name] = msd
        fit = fit_diffusion(
            msd_times, msd, args.fit_start, args.fit_end, args.dimension
        )
        diffusive = bool(
            fit["r2"] is not None
            and fit["r2"] >= args.min_r2
            and fit["slope_A2_fs"] is not None
            and fit["slope_A2_fs"] > 0
        )
        sampling_ps = float(args.steps) * float(args.timestep) / 1000.0
        conductivity = None
        mean_volume = float(np.mean(volumes)) if volumes else float(atoms.get_volume())
        mean_temperature = (
            float(np.mean(temperatures)) if temperatures else float(args.temperature)
        )
        if fit["diffusion_coefficient_cm2_s"] is not None:
            volume_cm3 = mean_volume * 1e-24
            carrier_count = (
                int(groups[name].size) * float(args.carrier_fraction)
            )
            number_density = carrier_count / volume_cm3
            charge_c = float(args.charge) * 1.602176634e-19
            conductivity = (
                number_density
                * charge_c * charge_c
                * float(fit["diffusion_coefficient_cm2_s"])
                / (1.380649e-23 * mean_temperature)
                * float(args.haven_ratio)
            )
        results[name] = {
            **fit,
            "conductivity_S_cm": conductivity,
            "msd_max_A2": float(msd[-1]),
            "n_atoms": int(groups[name].size),
            "mean_volume_A3": mean_volume,
            "mean_temperature_K": mean_temperature,
            "dimension": int(args.dimension),
            "haven_ratio": float(args.haven_ratio),
            "sampling_ps": sampling_ps,
            "diffusive": diffusive,
            "reliable": bool(diffusive and sampling_ps >= 10.0),
        }
        d_value = results[name]["diffusion_coefficient_cm2_s"]
        if d_value is not None:
            sigma = results[name]["conductivity_S_cm"]
            print(
                f"  [{name}] D={d_value:.3e} cm²/s, "
                f"σ={sigma:.3e} S/cm, R²={results[name]['r2']:.3f}, "
                f"MSD_max={results[name]['msd_max_A2']:.4f} Å², "
                f"{'diffusive' if results[name]['diffusive'] else 'not diffusive'}"
            )
        else:
            print(f"  [{name}] MSD 数据不足")

    dat_path = out_dir / f"msd_{safe_name(formula)}.dat"
    header = "time_fs " + " ".join(curves.keys())
    table = np.column_stack([time_array[: max(len(v) for v in curves.values())]]
                            + [np.pad(v, (0, max(len(x) for x in curves.values()) - len(v)),
                                      constant_values=np.nan) for v in curves.values()])
    np.savetxt(dat_path, table, header=header, comments="", fmt="%.8e")

    plot_path = None
    if args.plots:
        plot_path = plot_msd(
            time_array[: max(len(v) for v in curves.values())],
            curves,
            formula,
            args.temperature,
            str(out_dir / f"msd_{safe_name(formula)}"),
            results=results,
            fit_start=args.fit_start,
            fit_end=args.fit_end,
            metadata={
                "temperature": args.temperature,
                "ensemble": args.ensemble,
                "mlip": args.mlip,
                "sampling_ps": float(args.steps) * float(args.timestep) / 1000.0,
            },
        )
        print(f"  [图表] {plot_path}")

    notes = [
        "D 由 MSD 线性区拟合 slope/(2d) 得到，默认 d=3；仅当 MSD 进入扩散区才有物理意义。",
        "短轨迹 (<10 ps) 或小胞的 D 只用于流程验证/趋势；可靠 D 需要更长 MD、较大超胞和多温度 Arrhenius 拟合。",
        "NPT 下的体积/温度取生产段平均值；NVE 温度会波动。",
        "电导率由 Nernst-Einstein 估算；默认假设所有被跟踪离子可迁移，可用 --haven-ratio 修正关联效应。",
    ]
    if float(args.steps) * float(args.timestep) < 10000.0:
        print("  [提示] 采样时长 <10 ps，D 仅作流程验证/趋势参考")

    payload = {
        "formula": formula,
        "structure_file": str(cif_path),
        "relaxed_structure_file": str(out_dir / "relaxed_msd.cif")
        if relax_info["relaxed"]
        else None,
        "mlip": args.mlip,
        "model": args.model or "default",
        "device": device,
        "temperature_K": float(args.temperature),
        "timestep_fs": float(args.timestep),
        "friction": float(args.friction),
        "ensemble": str(args.ensemble),
        "pressure_GPa": float(args.pressure_gpa),
        "charge": float(args.charge),
        "carrier_fraction": float(args.carrier_fraction),
        "haven_ratio": float(args.haven_ratio),
        "dimension": int(args.dimension),
        "supercell": [int(value) for value in args.supercell],
        "seed": args.seed,
        "trajectory_file": str(trajectory_path) if trajectory_path else None,
        "equilibration_steps": int(args.equil_steps),
        "production_steps": int(args.steps),
        "sample_interval": int(args.sample_interval),
        "relax": relax_info,
        "species": results,
        "dat_file": str(dat_path),
        "plot": plot_path,
        "notes": notes,
    }
    write_json(out_dir / "msd.json", payload)
    print(f"  [输出] {out_dir / 'msd.json'}")

    first_name = next(iter(results))
    first = results[first_name]
    return {
        "formula": formula,
        "status": "done",
        "species": first_name,
        "mlip": args.mlip,
        "model": args.model or "default",
        "temperature_K": float(args.temperature),
        "steps": int(args.steps),
        "ensemble": str(args.ensemble),
        "dimension": int(args.dimension),
        "haven_ratio": float(args.haven_ratio),
        "mean_temperature_K": first["mean_temperature_K"],
        "mean_volume_A3": first["mean_volume_A3"],
        "intercept_A2": first["intercept_A2"],
        "trajectory_file": str(trajectory_path) if trajectory_path else None,
        "diffusion_coefficient_cm2_s": first["diffusion_coefficient_cm2_s"],
        "conductivity_S_cm": first["conductivity_S_cm"],
        "r2": first["r2"],
        "msd_max_A2": first["msd_max_A2"],
        "sampling_ps": first["sampling_ps"],
        "diffusive": first["diffusive"],
        "reliable": first["reliable"],
        "output_dir": str(out_dir),
        "error": "",
    }


def write_summary(rows: Sequence[Dict], path: Path) -> None:
    fields = [
        "formula", "status", "species", "mlip", "model",
        "temperature_K", "mean_temperature_K", "steps", "ensemble", "dimension",
        "haven_ratio", "mean_volume_A3", "intercept_A2",
        "diffusion_coefficient_cm2_s", "conductivity_S_cm", "r2", "msd_max_A2",
        "sampling_ps", "diffusive", "reliable", "trajectory_file",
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
        description="用 MLIP 跑 MD 并计算 MSD/自扩散系数",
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
        help="MLIP 后端（性质计算默认 CHGNet）",
    )
    parser.add_argument("--model", default=None, help="模型简称或权重路径")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument(
        "--species",
        nargs="+",
        default=None,
        help="跟踪元素，例如 Li；默认优先 Li，否则全部元素；可用 all",
    )
    parser.add_argument("--temperature", type=float, default=600.0, help="MD 温度 (K)")
    parser.add_argument(
        "--ensemble",
        default="nvt",
        choices=["nvt", "npt", "nve"],
        help="MD 系综",
    )
    parser.add_argument("--pressure-gpa", type=float, default=0.0, help="NPT 压力 (GPa)")
    parser.add_argument("--charge", type=float, default=1.0, help="载流子电荷数")
    parser.add_argument(
        "--carrier-fraction",
        type=float,
        default=1.0,
        help="参与导电的载流子比例",
    )
    parser.add_argument(
        "--haven-ratio",
        type=float,
        default=1.0,
        help="Haven ratio（离子关联修正，σ 乘以该值）",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=3,
        choices=[1, 2, 3],
        help="扩散维度 d，D = slope/(2d)；体相为 3",
    )
    parser.add_argument(
        "--supercell",
        nargs=3,
        type=int,
        default=[1, 1, 1],
        metavar=("NX", "NY", "NZ"),
        help="MD 前扩胞倍数；小胞建议至少 2-3",
    )
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument(
        "--save-trajectory",
        action="store_true",
        help="保存生产段 .traj 轨迹",
    )
    parser.add_argument("--timestep", type=float, default=1.0, help="MD 时间步 (fs)")
    parser.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数")
    parser.add_argument("--equil-steps", type=int, default=1000, help="平衡步数")
    parser.add_argument("--steps", type=int, default=10000, help="采样步数")
    parser.add_argument(
        "--sample-interval", type=int, default=10, help="每隔多少步记录一次 MSD"
    )
    parser.add_argument(
        "--max-lag-fraction",
        type=float,
        default=0.5,
        help="MSD 最大时间滞后占总采样时长的比例",
    )
    parser.add_argument("--fit-start", type=float, default=0.2, help="线性拟合起始比例")
    parser.add_argument("--fit-end", type=float, default=0.8, help="线性拟合结束比例")
    parser.add_argument("--min-r2", type=float, default=0.9, help="判定 diffusive 的 R² 阈值")
    parser.add_argument("--relax", action="store_true", help="MD 前先做 0K 弛豫")
    parser.add_argument("--fmax", type=float, default=0.05, help="弛豫力阈值 (eV/Å)")
    parser.add_argument("--relax-steps", type=int, default=200, help="弛豫最大步数")
    parser.add_argument("--plots", action="store_true", help="导出 MSD 曲线图")
    parser.add_argument("--include-stages", action="store_true", help="同时扫描 _stages 中间结构")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标")
    parser.add_argument("--skip-existing", action="store_true", help="已有 msd.json 的目标跳过")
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
            targets = [t for t in targets if not (t["dir"] / "msd.json").is_file()]
        if args.limit:
            targets = targets[: args.limit]

    if not targets:
        if args.skip_existing:
            print("所有目标都已有 msd.json，跳过")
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
        summary_path = Path(roots[0]).expanduser().resolve() / "msd_summary.csv"
    write_summary(rows, summary_path)

    ok = sum(1 for row in rows if row["status"] == "done")
    print(f"[完成] done={ok} 其他={len(rows) - ok} 总计={len(rows)}")
    return 0 if rows and ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

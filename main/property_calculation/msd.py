#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MD 均方位移 -> 自扩散系数 D -> Nernst-Einstein 离子电导率 σ。

输入一个 CIF：MLIP 弛豫 -> （可选扩胞）-> MD（NVT/NPT/NVE）-> MSD(t) 线性拟合。
    D = slope / (2d)
    σ = n q² D / (k_B T) × Haven ratio

输出（<output-dir>/）：
    msd.json              {"status": "ok", "result": {...}}，含 D、σ 与 MSD 曲线数据
    msd_<formula>.png     MSD-时间曲线与拟合区间

用法：
    python main/property_calculation/msd.py --structure Li3PS4.cif --temperature 600

默认采样 50 ps（平衡 2 ps），并自动扩胞到每边 ≥ 10 Å；CPU 上很慢，建议 GPU。
"""

from __future__ import annotations

import argparse
import math
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import property_common as common

warnings.filterwarnings("ignore", message="The 'pressure' parameter is deprecated.*")

PROPERTY = "msd"
NEEDS_MP = False
DESCRIPTION = "MD 均方位移、自扩散系数与离子电导率"

A2_PER_FS_TO_CM2_PER_S = 0.1
DEFAULT_STEPS = 50000        # 50 ps at 1 fs
DEFAULT_EQUIL_STEPS = 2000   # 2 ps
MIN_CELL_LENGTH_A = 10.0
E_CHARGE_C = 1.602176634e-19
K_B_J_PER_K = 1.380649e-23


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--species", nargs="+", default=None, help="跟踪元素；默认优先 Li，否则全部；可用 all")
    parser.add_argument("--temperature", type=float, default=600.0, help="MD 温度 (K)")
    parser.add_argument("--ensemble", default="nvt", choices=["nvt", "npt", "nve"], help="MD 系综")
    parser.add_argument("--pressure-gpa", type=float, default=0.0, help="NPT 压力 (GPa)")
    parser.add_argument("--timestep", type=float, default=1.0, help="MD 时间步 (fs)")
    parser.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数")
    parser.add_argument("--equil-steps", type=int, default=DEFAULT_EQUIL_STEPS, help="平衡步数")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="采样步数")
    parser.add_argument("--sample-interval", type=int, default=10, help="每隔多少步记录一次")
    parser.add_argument("--supercell", nargs=3, type=int, default=None, metavar=("NX", "NY", "NZ"),
                        help=f"扩胞倍数；默认自动扩到每边 ≥ {MIN_CELL_LENGTH_A:g} Å")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--max-lag-fraction", type=float, default=0.5, help="MSD 最大时间滞后比例")
    parser.add_argument("--fit-start", type=float, default=0.2, help="线性拟合起始比例")
    parser.add_argument("--fit-end", type=float, default=0.8, help="线性拟合结束比例")
    parser.add_argument("--min-r2", type=float, default=0.9, help="判定进入扩散区的 R² 阈值")
    parser.add_argument("--dimension", type=int, default=3, choices=[1, 2, 3], help="扩散维度 d")
    parser.add_argument("--charge", type=float, default=1.0, help="载流子电荷数")
    parser.add_argument("--carrier-fraction", type=float, default=1.0, help="参与导电的载流子比例")
    parser.add_argument("--haven-ratio", type=float, default=1.0, help="Haven ratio（σ 乘以该值）")


def compute(prepared: common.Prepared, args: argparse.Namespace, context: common.Context) -> Dict:
    atoms = prepared.atoms
    if args.supercell:
        supercell = tuple(int(v) for v in args.supercell)
    else:
        supercell = tuple(max(1, math.ceil(MIN_CELL_LENGTH_A / length)) for length in atoms.cell.lengths())
    if any(v > 1 for v in supercell):
        atoms = atoms.repeat(supercell)
    print(f"  [超胞] {supercell} -> {len(atoms)} atoms, 最短边 {min(atoms.cell.lengths()):.1f} Å")

    groups = select_groups(atoms, args.species)
    sampling_ps = args.steps * args.timestep / 1000.0
    print(
        f"  [MD] {args.ensemble.upper()} T={args.temperature:.0f} K, 平衡 {args.equil_steps} + "
        f"采样 {args.steps} 步, dt={args.timestep} fs, 跟踪 {list(groups)}"
    )
    times, frames, volumes, temperatures = run_md(atoms, context.calculator, groups, args)
    mean_volume = float(np.mean(volumes))
    mean_temperature = float(np.mean(temperatures))

    species: Dict[str, Dict] = {}
    curves: Dict[str, np.ndarray] = {}
    lag_times = None
    for name, positions in frames.items():
        lag_times, msd = compute_msd(np.asarray(positions), np.asarray(times), args.max_lag_fraction)
        curves[name] = msd
        fit = fit_diffusion(lag_times, msd, args.fit_start, args.fit_end, args.dimension)
        d_value = fit["diffusion_coefficient_cm2_s"]
        sigma = None
        if d_value is not None:
            density = groups[name].size * args.carrier_fraction / (mean_volume * 1e-24)
            charge = args.charge * E_CHARGE_C
            sigma = density * charge ** 2 * d_value / (K_B_J_PER_K * mean_temperature) * args.haven_ratio
        diffusive = bool(fit["r2"] is not None and fit["r2"] >= args.min_r2 and (fit["slope_A2_fs"] or 0) > 0)
        species[name] = {
            **fit,
            "conductivity_S_cm": sigma,
            "n_atoms": int(groups[name].size),
            "msd_max_A2": float(msd[-1]),
            "diffusive": diffusive,
            "reliable": bool(diffusive and sampling_ps >= 10.0),
        }
        if d_value is not None:
            print(f"  [{name}] D={d_value:.3e} cm²/s, σ={sigma:.3e} S/cm, R²={fit['r2']:.4f}")

    figure = plot_msd(
        lag_times / 1000.0, curves, species, args,
        prepared.formula, context.mlip, sampling_ps,
        str(prepared.out_dir / f"msd_{prepared.label}.png"),
    )
    if sampling_ps < 10.0:
        print("  [提示] 采样 <10 ps，D 仅作流程验证/趋势参考")
    return {
        "parameters": {
            "temperature_K": float(args.temperature),
            "ensemble": args.ensemble,
            "pressure_GPa": float(args.pressure_gpa),
            "timestep_fs": float(args.timestep),
            "equilibration_steps": int(args.equil_steps),
            "production_steps": int(args.steps),
            "sample_interval": int(args.sample_interval),
            "sampling_ps": sampling_ps,
            "supercell": list(supercell),
            "md_atoms": len(atoms),
            "dimension": int(args.dimension),
            "charge": float(args.charge),
            "carrier_fraction": float(args.carrier_fraction),
            "haven_ratio": float(args.haven_ratio),
            "seed": args.seed,
        },
        "mean_temperature_K": mean_temperature,
        "mean_volume_A3": mean_volume,
        "species": species,
        "curve_data": {
            "time_ps": lag_times / 1000.0,
            "msd_A2": {name: msd for name, msd in curves.items()},
        },
        "files": {"figure": figure},
        "notes": [
            "D 由 MSD 线性区拟合 slope/(2d) 得到，仅当 MSD 进入扩散区才有物理意义。",
            "短轨迹 (<10 ps) 或小胞的 D 只用于趋势；可靠 D 需要更长 MD、较大超胞和多温度 Arrhenius 拟合。",
            "电导率由 Nernst-Einstein 估算，默认假设所有被跟踪离子可迁移（Haven ratio = 1）。",
        ],
    }


# =============================================================================
# MD 与 MSD
# =============================================================================

def select_groups(atoms, species: Optional[Sequence[str]]) -> Dict[str, np.ndarray]:
    symbols = np.array(atoms.get_chemical_symbols())
    names = list(species) if species else (["Li"] if "Li" in symbols else sorted(set(symbols)))
    groups = {}
    for name in names:
        indices = np.arange(len(atoms)) if name.lower() == "all" else np.where(symbols == name)[0]
        if indices.size:
            groups["all" if name.lower() == "all" else name] = indices
    if not groups:
        raise ValueError(f"结构中没有可跟踪的元素: {names}")
    return groups


def run_md(atoms, calculator, groups: Dict[str, np.ndarray], args) -> Tuple[List, Dict, List, List]:
    from ase import units
    from ase.geometry import find_mic
    from ase.md.langevin import Langevin
    from ase.md.nptberendsen import NPTBerendsen
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet

    atoms.calc = calculator
    calculator.reset()
    if args.seed is not None:
        np.random.seed(int(args.seed))
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature)
    Stationary(atoms)
    dt = args.timestep * units.fs
    if args.ensemble == "nve":
        dynamics = VelocityVerlet(atoms, timestep=dt)
    elif args.ensemble == "npt":
        dynamics = NPTBerendsen(
            atoms, timestep=dt, temperature_K=args.temperature,
            pressure_au=args.pressure_gpa * units.GPa,
            compressibility_au=1e-5 / (1e5 * units.Pascal),
        )
    else:
        dynamics = Langevin(atoms, timestep=dt, temperature_K=args.temperature, friction=args.friction)

    state = {"tag": "平衡", "total": args.equil_steps, "offset": 0}
    print_every = max(1, args.steps // 10)

    def progress():
        step = dynamics.get_number_of_steps() - state["offset"]
        if step % print_every == 0 or step == state["total"]:
            print(f"    [MD-{state['tag']}] {step}/{state['total']} 步 | T={atoms.get_temperature():.1f} K")

    dynamics.attach(progress, interval=1)
    if args.equil_steps > 0:
        dynamics.run(args.equil_steps)

    start = dynamics.get_number_of_steps()
    state.update(tag="采样", total=args.steps, offset=start)
    reference = atoms.get_positions().copy()
    unwrapped = reference.copy()
    frames = {name: [unwrapped[idx].copy()] for name, idx in groups.items()}
    times, volumes, temperatures = [0.0], [atoms.get_volume()], [atoms.get_temperature()]
    half_box = 0.45 * min(atoms.cell.lengths())
    warned = False

    def record():
        # Accumulate minimum-image displacements to build unwrapped trajectories.
        nonlocal reference, unwrapped, warned
        positions = atoms.get_positions()
        delta, _ = find_mic(positions - reference, atoms.get_cell(), atoms.get_pbc())
        if not warned and np.linalg.norm(delta, axis=1).max() > half_box:
            print("  [警告] 采样间隔内位移超过半个盒长，请减小 --sample-interval")
            warned = True
        unwrapped = unwrapped + delta
        reference = positions.copy()
        for name, idx in groups.items():
            frames[name].append(unwrapped[idx].copy())
        times.append((dynamics.get_number_of_steps() - start) * args.timestep)
        volumes.append(atoms.get_volume())
        temperatures.append(atoms.get_temperature())

    dynamics.attach(record, interval=args.sample_interval)
    dynamics.run(args.steps)
    return times, frames, volumes, temperatures


def compute_msd(positions: np.ndarray, times: np.ndarray, max_lag_fraction: float):
    """Time-origin averaged MSD for lags up to max_lag_fraction of the run."""
    count = positions.shape[0]
    max_lag = min(count - 1, max(1, int((count - 1) * max_lag_fraction)))
    msd = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        diff = positions[lag:] - positions[:-lag]
        msd[lag] = float(np.mean(np.sum(diff * diff, axis=2)))
    return times[: max_lag + 1].copy(), msd


def _fit_window(size: int, fit_start: float, fit_end: float) -> Tuple[int, int]:
    start = max(1, int(size * fit_start))
    end = min(size, max(start + 2, int(size * fit_end)))
    return start, end


def fit_diffusion(times, msd, fit_start, fit_end, dimension) -> Dict:
    empty = {"diffusion_coefficient_cm2_s": None, "slope_A2_fs": None, "intercept_A2": None,
             "r2": None, "fit_points": 0, "fit_range_ps": None}
    start, end = _fit_window(times.size, fit_start, fit_end)
    if end - start < 2:
        return empty
    t, y = times[start:end], msd[start:end]
    slope, intercept = np.polyfit(t, y, 1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - (slope * t + intercept)) ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {
        "diffusion_coefficient_cm2_s": float(slope / (2.0 * dimension) * A2_PER_FS_TO_CM2_PER_S),
        "slope_A2_fs": float(slope),
        "intercept_A2": float(intercept),
        "r2": float(r2),
        "fit_points": int(t.size),
        "fit_range_ps": [float(t[0]) / 1000.0, float(t[-1]) / 1000.0],
    }


def plot_msd(time_ps, curves, species, args, formula, mlip, sampling_ps, path) -> str:
    plt = common.pyplot()
    colors = ["#2c7fb8", "#e67e22", "#27ae60", "#8e44ad", "#c0392b"]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    notes = []
    for index, (name, msd) in enumerate(curves.items()):
        color = colors[index % len(colors)]
        data = species[name]
        ax.plot(time_ps, msd, linewidth=1.8, color=color, label=f"{name}（N={data['n_atoms']}）", zorder=3)
        if data["slope_A2_fs"] is not None:
            start, end = _fit_window(time_ps.size, args.fit_start, args.fit_end)
            fit_x = time_ps[start:end]
            ax.axvspan(fit_x[0], fit_x[-1], color=color, alpha=0.07, linewidth=0)
            ax.plot(fit_x, data["slope_A2_fs"] * fit_x * 1000.0 + data["intercept_A2"],
                    linestyle="--", linewidth=2.4, color=color, zorder=4)
            state = "扩散区" if data["diffusive"] else "未进入扩散区"
            if not data["reliable"]:
                state += " · 短轨迹，仅供趋势参考"
            notes.append("\n".join([
                name,
                f"D = {common.fmt_sci(data['diffusion_coefficient_cm2_s'])} cm²/s",
                f"σ = {common.fmt_sci(data['conductivity_S_cm'])} S/cm",
                f"R² = {common.fmt(data['r2'], 4)}",
                state,
            ]))
    if notes:
        ax.text(0.03, 0.97, "\n\n".join(notes), transform=ax.transAxes, ha="left", va="top",
                fontsize=10, linespacing=1.45, zorder=6,
                bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor="#bdc3c7", alpha=0.94))
    ax.set_title(
        f"均方位移与离子扩散 — {formula}\n"
        f"T = {args.temperature:.0f} K | 系综 {args.ensemble.upper()} | MLIP {mlip} | 采样 {sampling_ps:.1f} ps",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel("时间 (ps)", fontsize=12)
    ax.set_ylabel("MSD (Å²)", fontsize=12)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图表] {path}")
    return path.rsplit("/", 1)[-1]


if __name__ == "__main__":
    raise SystemExit(common.cli_main(__import__(__name__)))

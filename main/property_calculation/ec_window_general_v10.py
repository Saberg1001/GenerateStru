#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用电化学窗口计算 
参考文献:
- Y. Zhu, X. He, Y. Mo, J. Mater. Chem. A, 2015
- S. P. Ong et al., Chem. Mater. 2008
"""

from __future__ import annotations

import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # 修复Windows OpenMP库冲突

import numpy as np
from itertools import combinations
from pathlib import Path
import json
import os
import re
import requests
import warnings

warnings.filterwarnings('ignore')

try:
    from pymatgen.core.composition import Composition
except ImportError:
    from pymatgen.core import Composition

from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.entries.computed_entries import ComputedEntry
from pymatgen.io.cif import CifParser
from pymatgen.analysis.phase_diagram import (
    PhaseDiagram,
    GrandPotentialPhaseDiagram,
    GrandPotPDEntry,
)
from mp_api.client import MPRester

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _load_mp_api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    except Exception:
        pass
    return os.environ.get("MP_API_KEY", "")


API_KEY = _load_mp_api_key()
CACHE_DIR = Path.home() / ".cache" / "ec_window_mlp"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 0b. HuggingFace 镜像加速
# ============================================================
if os.environ.get("HF_ENDPOINT") is None:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ============================================================
# 1. MLP 加载 (MACE 多模型家族 + CHGNET)
# ============================================================
MACE_AVAILABLE = False
CHGNET_AVAILABLE = False
MACE_POLAR_AVAILABLE = False

try:
    from mace.calculators import mace_mp
    from ase import Atoms
    from ase.optimize import BFGS
    MACE_AVAILABLE = True
    print("[MLP] MACE-MP/MPA/OMAT/MH 模型家族 可用")
except ImportError as _e:
    print(f"[MLP] MACE-MP 不可用: {_e}")

try:
    from mace.calculators import mace_polar
    MACE_POLAR_AVAILABLE = True
    print("[MLP] MACE-POLAR-1 可用 (支持电荷/自旋/外电场)")
except ImportError:
    print("[MLP] MACE-POLAR-1 不可用 (需要 mace >= 0.3.11)")

try:
    from chgnet.model import CHGNet
    CHGNET_AVAILABLE = True
    print("[MLP] CHGNET 可用")
except ImportError:
    print("[MLP] CHGNET 不可用")


# ---------- MACE 模型配置表 ----------
MACE_MODEL_CONFIG = {
    "mp-0": {
        "name": "MACE-MP-0 (经典, 2024-01)",
        "available": MACE_AVAILABLE,
        "loader": "mace_mp",
        "sizes": {"small": "small", "medium": "medium", "large": "large"},
        "default": "medium",
        "extra_kwargs": {},
    },
    "mpa-0": {
        "name": "MACE-MPA-0 (MP增强版, 2024-12, 推荐)",
        "available": MACE_AVAILABLE,
        "loader": "mace_mp",
        "sizes": {"small": "small-mpa-0", "medium": "medium-mpa-0", "large": "large-mpa-0"},
        "default": "medium-mpa-0",
        "extra_kwargs": {},
    },
    "omat-0": {
        "name": "MACE-OMAT-0 (Meta Omat, 2025-01)",
        "available": MACE_AVAILABLE,
        "loader": "mace_mp",
        "sizes": {"medium": "medium-omat-0", "large": "large-omat-0"},
        "default": "medium-omat-0",
        "extra_kwargs": {},
    },
    "mh-1": {
        "name": "MACE-MH-1 (多任务头, 2025-10)",
        "available": MACE_AVAILABLE,
        "loader": "mace_mp",
        "sizes": {"small": "small", "medium": "medium", "large": "large"},
        "default": "medium",
        "extra_kwargs": {"head": "omat_pbe"},
    },
    "polar-1": {
        "name": "MACE-POLAR-1 (最新, 2026-02, 支持电荷/自旋)",
        "available": MACE_POLAR_AVAILABLE,
        "loader": "mace_polar",
        "sizes": {"small": "polar-1-s", "medium": "polar-1-m", "large": "polar-1-l"},
        "default": "polar-1-m",
        "extra_kwargs": {},
    },
}


def _create_mace_calculator(family: str, size: str, device: str, dtype: str = "float32"):
    cfg = MACE_MODEL_CONFIG[family]
    model_key = cfg["sizes"].get(size, cfg["default"])
    kwargs = dict(device=device, default_dtype=dtype)
    kwargs.update(cfg.get("extra_kwargs", {}))

    if cfg["loader"] == "mace_mp":
        return mace_mp(model=model_key, **kwargs)
    elif cfg["loader"] == "mace_polar":
        return mace_polar(model=model_key, **kwargs)
    else:
        raise RuntimeError(f"未知 loader: {cfg['loader']}")


class BaseMLP:
    name = "base"
    def get_structure_energy(self, structure: Structure) -> tuple[float, float]:
        raise NotImplementedError
    def compute_temperature_correction(self, structure: Structure, temperature: float = 300,
                                       md_steps: int = 2000, equil_steps: int = 1000) -> float:
        raise NotImplementedError
    def relax_structure(self, structure: Structure, fmax: float = 0.1) -> Structure:
        raise NotImplementedError


class MACEEnergy(BaseMLP):
    name = "mace"
    def __init__(self, device=None, model_family="mpa-0", model_size="medium"):
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        self.model_family = model_family
        self.model_size = model_size
        self.calculator = None
        self._calc_f64 = None
        self._is_polar = (model_family == "polar-1")

        cfg = MACE_MODEL_CONFIG.get(model_family)
        if cfg is None or not cfg["available"]:
            raise RuntimeError(f"MACE 模型家族 {model_family} 不可用")

        print(f"[MACE] 加载模型 (family={model_family}, size={model_size}, device={device})...")
        self.calculator = _create_mace_calculator(
            model_family, model_size, device, dtype="float32"
        )
        print(f"[MACE] {cfg['name']} 加载完成")
        if device == "cpu":
            print("[MACE] 提示: 当前为 CPU 模式, MD 较慢; 若有 NVIDIA GPU, "
                  "安装 CUDA 版 PyTorch 后可自动启用")

    def _prepare_atoms(self, structure: Structure) -> Atoms:
        symbols = [re.sub(r'[+\-0-9]', '', str(s.specie)) for s in structure]
        atoms = Atoms(
            symbols=symbols,
            positions=structure.cart_coords,
            cell=structure.lattice.matrix,
            pbc=True
        )
        if self._is_polar:
            atoms.info["charge"] = 0
            atoms.info["spin"] = 0
            atoms.info["external_field"] = [0.0, 0.0, 0.0]
        return atoms

    def get_structure_energy(self, structure: Structure) -> tuple[float, float]:
        if self.calculator is None:
            raise RuntimeError("MACE 未加载")
        atoms = self._prepare_atoms(structure)
        atoms.calc = self.calculator
        energy = atoms.get_potential_energy()
        return energy, energy / len(atoms)

    def compute_temperature_correction(self, structure, temperature=300, md_steps=2000, equil_steps=1000) -> float:
        from ase import units
        from ase.md.langevin import Langevin
        import time
        atoms = self._prepare_atoms(structure)
        atoms.calc = self.calculator
        e_0k = atoms.get_potential_energy() / len(atoms)

        def _run_md(nsteps, tag):
            dyn = Langevin(
                atoms, timestep=1.0 * units.fs,
                temperature_K=temperature, friction=0.01,
            )
            pots = []
            state = {'d': 0}
            t0 = time.time()
            every = max(1, nsteps // 20)
            def _cb():
                pots.append(atoms.get_potential_energy() / len(atoms))
                state['d'] += 1
                if state['d'] % every == 0 or state['d'] == nsteps:
                    dt = time.time() - t0
                    eta = dt / state['d'] * (nsteps - state['d'])
                    print(f"    [MACE] {tag} {state['d']}/{nsteps} 步 | "
                          f"已用 {dt:.0f}s | 预计剩余 {eta:.0f}s", flush=True)
            dyn.attach(_cb, interval=1)
            dyn.run(nsteps)
            return pots, time.time() - t0

        print(f"  [MACE] {temperature}K 温度修正: {len(atoms)} 原子, device={self.device}, "
              f"平衡化 {equil_steps} 步 + 采样 {md_steps} 步")
        _run_md(equil_steps, "平衡化")
        pots, t_md = _run_md(md_steps, "采样")
        avg_potential = float(np.mean(pots)) if pots else e_0k
        correction = avg_potential - e_0k
        print(f"  [MACE] T={temperature}K | 0K: {e_0k:.4f}, <E>: {avg_potential:.4f}, dE_pot: {correction:.4f} eV/atom")
        print(f"         采样耗时 {t_md:.0f}s")
        print(f"         (注意: 此为势能温度修正，未包含 -T*S 振动熵贡献)")
        return correction

    def _get_calc_f64(self):
        if self._calc_f64 is None:
            print("  [MACE-声子] 加载 float64 模型 (声子力计算需要高精度)...")
            self._calc_f64 = _create_mace_calculator(
                self.model_family, self.model_size, self.device, dtype="float64"
            )
        return self._calc_f64

    def _relax_for_phonon(self, structure, fmax=0.05):
        from ase.optimize import BFGS
        try:
            from ase.filters import FrechetCellFilter as CellFilter
        except ImportError:
            from ase.filters import UnitCellFilter as CellFilter
        atoms = self._prepare_atoms(structure)
        atoms.calc = self._get_calc_f64()
        v0 = atoms.get_volume()
        e0 = atoms.get_potential_energy()
        dyn = BFGS(CellFilter(atoms), logfile=None)
        dyn.run(fmax=fmax)
        e1 = atoms.get_potential_energy()
        dv = (atoms.get_volume() - v0) / v0 * 100
        print(f"  [MACE-声子] 预弛豫完成 (晶胞+位置, fmax<{fmax} eV/Å): "
              f"dE = {(e1 - e0) / len(atoms):+.4f} eV/atom, dV = {dv:+.2f}%, "
              f"共 {dyn.get_number_of_steps()} 步")
        return Structure(lattice=atoms.cell.array, species=atoms.get_chemical_symbols(),
                         coords=atoms.get_positions(), coords_are_cartesian=True)

    def compute_vibrational_free_energy(self, structure, temperature=300, displacement=0.01,
                                        mesh=(20, 20, 20), supercell=None, relax=True):
        if self.calculator is None:
            raise RuntimeError("MACE 未加载")
        import time
        KB_EV = 8.617333262e-5
        if relax:
            structure = self._relax_for_phonon(structure)
        calc = self._get_calc_f64()
        symbols = [re.sub(r'[+\-0-9]', '', str(s.specie)) for s in structure]
        nat = len(symbols)

        try:
            from phonopy import Phonopy
            from phonopy.structure.atoms import PhonopyAtoms
            if supercell is None:
                lat = structure.lattice.abc
                rep = [max(1, int(np.ceil(10.0 / a))) for a in lat]
                if nat * rep[0] * rep[1] * rep[2] > 400:
                    rep = [max(1, int(np.ceil(8.0 / a))) for a in lat]
                if nat * rep[0] * rep[1] * rep[2] > 400:
                    rep = [1, 1, 1]
                supercell = [[rep[0], 0, 0], [0, rep[1], 0], [0, 0, rep[2]]]
            ph_atoms = PhonopyAtoms(symbols=symbols, cell=structure.lattice.matrix,
                                    positions=structure.cart_coords)
            ph = Phonopy(ph_atoms, supercell_matrix=supercell)
            ph.generate_displacements(distance=displacement)
            scs = ph.supercells_with_displacements
            print(f"  [MACE-声子] phonopy(float64): {nat} 原子原胞, 超胞 "
                  f"{supercell[0][0]}x{supercell[1][1]}x{supercell[2][2]}={len(scs[0])} 原子, "
                  f"位移结构 {len(scs)} 个 (位移 {displacement} Å)")
            forces = []
            t0 = time.time()
            every = max(1, len(scs) // 10)
            for i, sc in enumerate(scs, 1):
                at = Atoms(symbols=list(sc.symbols), positions=sc.positions, cell=sc.cell, pbc=True)
                if self._is_polar:
                    at.info["charge"] = 0
                    at.info["spin"] = 0
                    at.info["external_field"] = [0.0, 0.0, 0.0]
                at.calc = calc
                forces.append(at.get_forces())
                if i % every == 0 or i == len(scs):
                    dt = time.time() - t0
                    eta = dt / i * (len(scs) - i)
                    print(f"    [MACE-声子] 力计算 {i}/{len(scs)} | 已用 {dt:.0f}s | "
                          f"预计剩余 {eta:.0f}s", flush=True)
            ph.forces = forces
            ph.produce_force_constants()
            ph.symmetrize_force_constants()
            ph.run_mesh(list(mesh))
            ph.run_thermal_properties(temperatures=[float(temperature)])
            tp = ph.get_thermal_properties_dict()
            freqs = ph.get_mesh_dict()['frequencies']
            nq = freqs.shape[0]
            n_imag = int(np.sum(freqs < -0.1))
            print(f"  [MACE-声子] 网格频率 {float(freqs.min()):.2f} ~ {float(freqs.max()):.2f} THz; "
                  f"虚频(<-0.1 THz): {n_imag}/{freqs.size} ({100.0 * n_imag / freqs.size:.2f}%)")
            zpe = 0.5 * 4.13567e-3 * float(np.clip(freqs, 0.0, None).sum()) / (nq * nat)
            fT = float(tp['free_energy'][0]) / 96.485 / nat
            sT = float(tp['entropy'][0]) / 96485.0 / nat
            minus_ts = -temperature * sT
            return {'f_vib': fT, 'minus_ts': minus_ts, 'zpe': zpe, 's_vib': sT,
                    'method': 'phonopy', 'n_imaginary': n_imag}
        except ImportError:
            print("  [MACE-声子] 未安装 phonopy, 退化为 Gamma 点 Hessian 方案")
        except Exception as e:
            print(f"  [MACE-声子] phonopy 路径失败 ({e}), 退化为 Gamma 点 Hessian 方案")

        atoms = self._prepare_atoms(structure)
        atoms.calc = calc
        N = 3 * nat
        H = np.zeros((N, N))
        pos0 = atoms.get_positions()
        total = 6 * nat
        step = 0
        t0 = time.time()
        every = max(1, total // 10)
        print(f"  [MACE-声子] Gamma-Hessian(float64): {nat} 原子, 需 {total} 次力计算")
        for ia in range(nat):
            for ax in range(3):
                fp = fm = None
                for sign in (1.0, -1.0):
                    p = pos0.copy()
                    p[ia, ax] += sign * displacement
                    atoms.set_positions(p)
                    f = atoms.get_forces()
                    if sign > 0:
                        fp = f
                    else:
                        fm = f
                H[3 * ia + ax, :] = -(np.asarray(fp).ravel() - np.asarray(fm).ravel()) / (2.0 * displacement)
                step += 1
                if step % every == 0 or step == total:
                    dt = time.time() - t0
                    eta = dt / step * (total - step)
                    print(f"    [MACE-声子] 力计算 {step}/{total} | 已用 {dt:.0f}s | "
                          f"预计剩余 {eta:.0f}s", flush=True)
        atoms.set_positions(pos0)
        H = 0.5 * (H + H.T)
        masses = atoms.get_masses()
        minv = 1.0 / np.sqrt(np.repeat(masses, 3))
        D = H * np.outer(minv, minv)
        eig = np.linalg.eigvalsh(D)
        pos = eig[eig > 1e-4]
        n_imag = int(np.sum(eig < -1e-4))
        hw = np.sqrt(pos) * 0.064654
        kT = KB_EV * temperature
        x = hw / kT
        f_modes = 0.5 * hw + kT * np.log(-np.expm1(-x))
        s_modes = KB_EV * (x / np.expm1(x) - np.log(-np.expm1(-x)))
        fT = float(f_modes.sum()) / nat
        zpe = float(0.5 * hw.sum()) / nat
        sT = float(s_modes.sum()) / nat
        minus_ts = -temperature * sT
        return {'f_vib': fT, 'minus_ts': minus_ts, 'zpe': zpe, 's_vib': sT,
                'method': 'gamma-hessian', 'n_imaginary': n_imag}

    def compute_free_energy_correction(self, structure, temperature=300, md_steps=2000,
                                       equil_steps=1000, entropy_mode="md", relax=True) -> float:
        if entropy_mode == "md":
            return self.compute_temperature_correction(
                structure, temperature=temperature, md_steps=md_steps, equil_steps=equil_steps)
        try:
            if relax:
                structure = self._relax_for_phonon(structure)
            vib = self.compute_vibrational_free_energy(structure, temperature=temperature, relax=False)
        except Exception as e:
            print(f"  ⚠ 声子计算失败 ({e}), 退化为仅 MD 势能修正")
            return self.compute_temperature_correction(
                structure, temperature=temperature, md_steps=md_steps, equil_steps=equil_steps)
        if vib['n_imaginary'] > 0:
            print(f"  ⚠ MACE 弛豫后仍有 {vib['n_imaginary']} 个虚频网格点: 该相在 MACE 势能面上"
                  f"可能是真正的动力学不稳定相 (高温相/亚稳相常见);"
                  f"此时 MD 采样修正更可信, 声子熵仅供定性参考")
        if entropy_mode == "phonon":
            print(f"  [MACE] T={temperature}K | 纯声子自由能修正 ({vib['method']}): "
                  f"F_vib = {vib['f_vib']:.4f} eV/atom "
                  f"(ZPE {vib['zpe']:.4f}, -T*S {vib['minus_ts']:.4f})")
            return vib['f_vib']
        de = self.compute_temperature_correction(
            structure, temperature=temperature, md_steps=md_steps, equil_steps=equil_steps)
        total = de + vib['minus_ts']
        print(f"  [MACE] T={temperature}K | 组合修正 ({vib['method']}): "
              f"dE_pot {de:+.4f} + (-T*S) {vib['minus_ts']:+.4f} = {total:+.4f} eV/atom")
        return total

    def relax_structure(self, structure: Structure, fmax: float = 0.1) -> Structure:
        atoms = self._prepare_atoms(structure)
        atoms.calc = self.calculator
        print("  [MACE 弛豫] 正在使用 MACE 进行 0K 结构优化 (请耐心等待)...")
        dyn = BFGS(atoms)
        dyn.run(fmax=fmax)
        return Structure(
            lattice=atoms.cell.array,
            species=atoms.get_chemical_symbols(),
            coords=atoms.get_positions(),
            coords_are_cartesian=True
        )


class CHGNETEnergy(BaseMLP):
    name = "chgnet"
    def __init__(self):
        self.model = None
        if CHGNET_AVAILABLE:
            print("[CHGNET] 加载模型...")
            self.model = CHGNet.load()
            print("[CHGNET] 模型加载完成")

    def get_structure_energy(self, structure: Structure) -> tuple[float, float]:
        if self.model is None:
            raise RuntimeError("CHGNET 未加载")

        result = self.model.predict_structure(structure)
        if "e" not in result:
            raise RuntimeError(
                f"CHGNet predict_structure 返回异常，可用键: {list(result.keys())}"
            )
        e_per_atom = float(result["e"])
        return e_per_atom * len(structure), e_per_atom

    def compute_temperature_correction(self, structure, temperature=300, md_steps=5000, equil_steps=2000) -> float:
        print("[CHGNET] 计算 0K 能量...")
        _, e_0k = self.get_structure_energy(structure)
        print("[CHGNET] 注意: CHGNET 当前版本 MD 支持有限，温度修正近似为 0")
        return 0.0

    def relax_structure(self, structure: Structure, fmax: float = 0.1) -> Structure:
        print("[CHGNET] 使用 CHGNET 内置优化器进行结构弛豫...")
        from chgnet.model import StructOptimizer
        predictor = StructOptimizer(self.model)
        result = predictor.relax(structure, fmax=fmax)
        if "final_structure" not in result:
            raise RuntimeError(
                f"CHGNet relax 返回异常，可用键: {list(result.keys())}"
            )
        return result["final_structure"]


# ============================================================
# 2. 交互式多数据库溯源引擎
# ============================================================
def get_structure_from_oqmd(target_formula: str) -> Structure | None:
    print(f"  [OQMD] 正在尝试从 OQMD 数据库抓取结构...")
    url = f"https://oqmd.org/rest/v1/query/entry/chemsys/{target_formula}"
    try:
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            data = response.json()
            if data and len(data) > 0:
                oqmd_id = data[0].get('id')
                if oqmd_id:
                    struct_url = f"https://oqmd.org/rest/v1/query/entry/id/{oqmd_id}"
                    struct_resp = requests.get(struct_url, timeout=15)
                    if struct_resp.status_code == 200:
                        s_data = struct_resp.json()
                        if s_data and len(s_data) > 0:
                            cif_str = s_data[0].get('cif')
                            if cif_str:
                                print(f"  ✅ OQMD 成功返回 CIF 结构。")
                                parser = CifParser.from_string(cif_str)
                                return parser.get_structures()[0]
    except Exception as e:
        pass
    print(f"  ❌ OQMD 也未收录该结构。")
    return None


def generate_via_mattergen(target_formula: str, base_formula: str | None = None) -> Structure | None:
    """
    MatterGen 接口钩子 —— 从 base 材料生成目标结构。
    需在此函数中接入自己的 MatterGen 服务。
    """
    print(f"\n  [MatterGen] 尝试从 base={base_formula} 生成 {target_formula}...")
    print("  注意: MatterGen 是生成式模型，输出需后续 DFT/MLP 验证")
    print("  ⚠ MatterGen 未配置，跳过。请在 generate_via_mattergen() 函数中接入您的服务。")
    return None


def interactive_structure_fetcher(api_key, target_formula, initial_structure=None, mace=None):
    target_comp = Composition(target_formula)
    print(f"\n[结构溯源] 目标相 {target_formula} 在 MP 主数据库中不存在。")
    print("           将按以下层级尝试获取结构:")
    print("           Layer 1: OQMD (Open Quantum Materials Database)")
    print("           Layer 2: MACE 0K 从头优化 (需初始结构)")
    print("           Layer 3: MatterGen 生成 (需 base 材料)")
    print("           Layer 4: 手动提供 CIF")

    while True:
        print("\n请选择结构获取方式:")
        print("  1. 从 OQMD 数据库抓取")
        if MACE_AVAILABLE:
            print("  2. 使用 MACE 进行 0K 从头优化 (需初始 CIF)")
        print("  3. 使用 MatterGen 从 base 材料生成")
        print("  4. 手动提供 CIF 文件路径")
        print("  5. 退出计算")

        choice = input("请输入选项 (1/2/3/4/5): ").strip()

        if choice == "1":
            struct = get_structure_from_oqmd(target_formula)
            if struct: return struct, "OQMD"
            print("  ⚠ OQMD 抓取失败，请选择其他方式。")
            continue

        elif choice == "2" and MACE_AVAILABLE:
            if initial_structure is None:
                print("\n  [提示] MACE 优化需要一个初始猜测结构。")
                print("  建议: 基于晶体学知识，从母体结构(如 LiCoO2)用 VESTA 做掺杂替换")
                print("        生成初步 CIF，MACE 将在此基础上进行精准弛豫。")
                cif_path = input("\n  请输入初步 CIF 文件路径: ").strip()
                if not os.path.exists(cif_path):
                    print("  ❌ 文件不存在，返回主菜单。")
                    continue
                try:
                    parser = CifParser(cif_path)
                    initial_structure = parser.get_structures()[0]
                    print("  ✅ 初步结构读取成功。")
                except Exception as e:
                    print(f"  ❌ 解析失败: {e}")
                    continue

            if mace is None:
                mace = MACEEnergy()
            relaxed = mace.relax_structure(initial_structure)
            print(f"  ✅ MACE 结构优化完成。")
            return relaxed, "MACE_Relaxed"

        elif choice == "3":
            base = input("  请输入 base 材料化学式 (如 LiCoO2): ").strip()
            struct = generate_via_mattergen(target_formula, base_formula=base)
            if struct:
                if mace is None and MACE_AVAILABLE:
                    mace = MACEEnergy()
                if mace and mace.calculator is not None:
                    print("  使用 MACE 优化 MatterGen 生成结构...")
                    struct = mace.relax_structure(struct, fmax=0.05)
                return struct, "MatterGen"
            print("  ⚠ MatterGen 生成失败，请选择其他方式。")
            continue

        elif choice == "4":
            cif_path = input("  请输入 CIF 文件绝对路径: ").strip()
            if os.path.exists(cif_path):
                try:
                    parser = CifParser(cif_path)
                    struct = parser.get_structures()[0]
                    print(f"  ✅ 成功加载用户 CIF。")
                    return struct, "User_CIF"
                except Exception as e:
                    print(f"  ❌ 解析 CIF 失败: {e}")
            else:
                print("  ❌ 文件不存在。")
            continue

        elif choice == "5":
            print("  用户中断计算。")
            exit(0)
        else:
            print("  无效选项，请重新选择。")


def _doc_get(doc, key, default=None):
    if isinstance(doc, dict):
        return doc.get(key, default)
    return getattr(doc, key, default)


def _as_composition(value):
    if isinstance(value, Composition):
        return value
    if isinstance(value, dict):
        return Composition({Element(str(k)): float(v) for k, v in value.items()})
    return Composition(str(value))


def auto_or_interactive_fetch(api_key, target_formula, from_cif, target_structure):
    if from_cif and target_structure is not None:
        print(f"\n[结构溯源] 使用用户提供的 CIF 结构。")
        return target_structure, "User_CIF"

    print(f"\n[结构溯源] 尝试从 Materials Project (MP) 拉取 {target_formula}...")
    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.thermo.search(
                chemsys="-".join(sorted([str(el) for el in Composition(target_formula).elements])),
                fields=["material_id", "formula_pretty", "energy_per_atom", "thermo_type", "deprecated"]
            )
            target_reduced = Composition(target_formula).reduced_formula
            candidates = []
            for doc in docs:
                if _doc_get(doc, "deprecated"):
                    continue
                ttype = _doc_get(doc, "thermo_type")
                tname = getattr(ttype, "value", str(ttype)) if ttype is not None else ""
                if tname and tname != "GGA_GGA+U":
                    continue
                if _as_composition(_doc_get(doc, "formula_pretty")).reduced_formula == target_reduced:
                    candidates.append(doc)
            best_match_id = None
            if candidates:
                best_doc = min(
                    candidates,
                    key=lambda d: (
                        float(_doc_get(d, "energy_per_atom") or 0.0),
                        str(_doc_get(d, "material_id")),
                    ),
                )
                best_match_id = str(_doc_get(best_doc, "material_id"))
            if best_match_id:
                doc_summary = mpr.materials.summary.search(material_ids=[best_match_id], fields=["structure"])
                if doc_summary and len(doc_summary) > 0:
                    print(f"  ✅ MP 成功匹配 ID: {best_match_id}")
                    return doc_summary[0].structure, "MP"
    except Exception:
        pass

    print(f"  ⚠ MP 数据库未收录该相的准确结构。")
    return interactive_structure_fetcher(api_key, target_formula)


# ============================================================
# 3. MP 数据加载（竞争相）
# ============================================================
def load_entries_from_mp(api_key, elements):
    entries = []
    seen_ids = set()
    sorted_elements = sorted(elements)
    all_chemsys = []
    for r in range(1, len(sorted_elements) + 1):
        for subset in combinations(sorted_elements, r):
            all_chemsys.append("-".join(subset))

    print(f"\n  查询 {len(all_chemsys)} 个子体系以构建凸包...")
    with MPRester(api_key) as mpr:
        for chemsys in all_chemsys:
            try:
                docs = mpr.materials.thermo.search(
                    chemsys=chemsys,
                    fields=["formula_pretty", "energy_per_atom", "composition",
                            "material_id", "thermo_type", "deprecated"]
                )
                for doc in docs:
                    if _doc_get(doc, "deprecated"):
                        continue
                    ttype = _doc_get(doc, "thermo_type")
                    tname = getattr(ttype, "value", str(ttype)) if ttype is not None else ""
                    if tname and tname != "GGA_GGA+U":
                        continue
                    mid = str(_doc_get(doc, "material_id"))
                    if mid in seen_ids: continue
                    seen_ids.add(mid)
                    comp = _as_composition(_doc_get(doc, "composition"))
                    entries.append(ComputedEntry(
                        composition=comp,
                        energy=float(_doc_get(doc, "energy_per_atom")) * comp.num_atoms,
                        entry_id=mid,
                        correction=0.0
                    ))
            except Exception:
                pass
    print(f"  加载了 {len(entries)} 条 MP 竞争相数据。")
    return entries


def find_target_in_mp(api_key, target_formula, all_entries):
    target_comp = Composition(target_formula)
    elements = [str(el) for el in target_comp.elements]
    chemsys = "-".join(sorted(elements))
    print(f"  向 MP 搜索体系: {chemsys}")
    best_match_id = None
    best_match_struct = None
    best_match_energy = None
    try:
        with MPRester(api_key) as mpr:
            docs = mpr.materials.thermo.search(
                chemsys=chemsys,
                fields=["formula_pretty", "energy_per_atom", "composition",
                        "material_id", "energy_above_hull", "thermo_type", "deprecated"]
            )
    except Exception as e:
        print(f"  MP API 请求失败: {e}")
        return None, None, None

    candidates = []
    for doc in docs:
        if _doc_get(doc, "deprecated"):
            continue
        ttype = _doc_get(doc, "thermo_type")
        tname = getattr(ttype, "value", str(ttype)) if ttype is not None else ""
        if tname and tname != "GGA_GGA+U":
            continue
        if _as_composition(_doc_get(doc, "composition")).reduced_formula == target_comp.reduced_formula:
            candidates.append(doc)
    if not candidates:
        print(f"  ⚠ 未在 MP 数据库中找到完全相同的相")
        return None, None, None
    best_doc = min(
        candidates,
        key=lambda d: (
            float(_doc_get(d, "energy_per_atom") or 0.0),
            str(_doc_get(d, "material_id")),
        ),
    )
    best_match_id = str(_doc_get(best_doc, "material_id"))
    best_match_energy = _doc_get(best_doc, "energy_per_atom")
    print(
        f"  ✅ 精确匹配到 MP-ID: {best_match_id} "
        f"({_doc_get(best_doc, 'formula_pretty')})"
    )

    try:
        with MPRester(api_key) as mpr:
            doc_summary = mpr.materials.summary.search(material_ids=[best_match_id], fields=["structure"])
            if doc_summary and len(doc_summary) > 0:
                best_match_struct = doc_summary[0].structure
            else:
                doc = mpr.get_structure_by_material_id(best_match_id)
                if doc:
                    best_match_struct = doc
    except Exception as e:
        print(f"  获取结构失败: {e}")

    target_entry = None
    for e in all_entries:
        if e.entry_id == best_match_id:
            target_entry = e
            break

    if best_match_id and target_entry is None:
        try:
            with MPRester(api_key) as mpr:
                docs = mpr.materials.thermo.search(
                    material_ids=[best_match_id],
                    fields=["formula_pretty", "energy_per_atom", "composition", "material_id"]
                )
                if docs:
                    d = docs[0]
                    comp = _as_composition(_doc_get(d, "composition"))
                    target_entry = ComputedEntry(
                        composition=comp,
                        energy=float(_doc_get(d, "energy_per_atom")) * comp.num_atoms,
                        entry_id=best_match_id,
                        correction=0.0
                    )
                    all_entries.append(target_entry)
                    print(f"  已从 MP 创建目标 entry: {best_match_id}")
        except Exception as e:
            print(f"  创建目标 entry 失败: {e}")

    return best_match_id, best_match_struct, best_match_energy


# ============================================================
# 4. MLP 全局修正
# ============================================================
def get_structure_for_entry(entry: ComputedEntry, api_key: str) -> Structure | None:
    if not entry.entry_id or not str(entry.entry_id).startswith("mp-"):
        return None
    cache_file = CACHE_DIR / f"{entry.entry_id}.json"
    if cache_file.exists():
        try:
            return Structure.from_file(str(cache_file))
        except Exception:
            pass
    try:
        with MPRester(api_key) as mpr:
            struct = mpr.get_structure_by_material_id(entry.entry_id)
            if struct:
                struct.to(filename=str(cache_file))
                return struct
    except Exception:
        pass
    return None


def apply_global_mlp_correction(entries, mlp, api_key, temperature=300, md_steps=2000,
                                equil_steps=1000, entropy_mode="md"):
    print(f"\n[全局 MLP] 使用 {mlp.name.upper()} 重建 {temperature}K 相图 (修正方案: {entropy_mode})...")
    pd = PhaseDiagram(entries)
    stable_entries = list(pd.stable_entries)
    print(f"  凸包稳定相数量: {len(stable_entries)} (仅对这些相做 MLP)")

    corrected_entries = []
    for idx, entry in enumerate(entries, 1):
        if entry not in stable_entries:
            corrected_entries.append(entry)
            continue
        struct = get_structure_for_entry(entry, api_key)
        if struct is None:
            print(f"  ⚠ 无法获取 {entry.entry_id} 结构，保留 DFT 能量")
            corrected_entries.append(entry)
            continue
        print(f"  [{idx}/{len(entries)}] {entry.entry_id} {entry.composition.reduced_formula} ...")
        try:
            if hasattr(mlp, 'compute_free_energy_correction'):
                correction = mlp.compute_free_energy_correction(
                    struct, temperature=temperature, md_steps=md_steps,
                    equil_steps=equil_steps, entropy_mode=entropy_mode)
            else:
                correction = mlp.compute_temperature_correction(
                    struct, temperature=temperature, md_steps=md_steps, equil_steps=equil_steps)
            new_energy = entry.energy + correction * entry.composition.num_atoms
            new_entry = ComputedEntry(
                composition=entry.composition,
                energy=new_energy,
                entry_id=entry.entry_id + f"_MLP{int(temperature)}K",
                correction=0.0
            )
            corrected_entries.append(new_entry)
            print(f"    DFT: {entry.energy_per_atom:.4f} -> MLP: {new_entry.energy_per_atom:.4f} eV/atom")
        except Exception:
            print(f"    MLP 计算失败，保留 DFT 能量")
            corrected_entries.append(entry)
    return corrected_entries


# ============================================================
# 5. 电化学窗口计算 (GPD + Profile)
# ============================================================
def _extract_stable_ranges_from_gpd(results):
    sorted_results = sorted(results, key=lambda x: x['voltage'], reverse=True)
    stable_ranges = []
    current = None
    for r in sorted_results:
        if r['is_stable']:
            if current is None:
                current = {'v_min': r['voltage'], 'v_max': r['voltage']}
            else:
                current['v_min'] = min(current['v_min'], r['voltage'])
                current['v_max'] = max(current['v_max'], r['voltage'])
        else:
            if current is not None:
                stable_ranges.append(current)
                current = None
    if current is not None:
        stable_ranges.append(current)
    if not stable_ranges:
        return []
    merged = []
    for sr in sorted(stable_ranges, key=lambda x: x['v_min']):
        if not merged or sr['v_min'] > merged[-1]['v_max'] + 0.01:
            merged.append(sr)
        else:
            merged[-1]['v_max'] = max(merged[-1]['v_max'], sr['v_max'])
    return merged


def compute_ec_window_gpd(entries, target_entry, li_ref, tolerance=0.05):
    pd = PhaseDiagram(entries)
    li_element = Element("Li")
    target_comp = target_entry.composition

    if li_element not in pd.elements:
        print("  ❌ Li 不在相图中")
        return None, None, None, None, None

    critical_chempots = sorted(pd.get_transition_chempots(li_element), reverse=True)
    print(f"  Li 临界化学势数量: {len(critical_chempots)}")
    if len(critical_chempots) > 0:
        print(f"  化学势范围: {max(critical_chempots):.3f} ~ {min(critical_chempots):.3f} eV")

    test_chempots = []
    if len(critical_chempots) > 0:
        test_chempots.append(critical_chempots[0] + 0.3)
        for i in range(len(critical_chempots) - 1):
            mu_high = critical_chempots[i]
            mu_low = critical_chempots[i + 1]
            interval_width = mu_high - mu_low
            n_points = max(10, int(interval_width / 0.02))
            n_points = min(n_points, 50)
            for j in range(n_points + 1):
                frac = j / n_points
                mu = mu_high * (1 - frac) + mu_low * frac
                test_chempots.append(mu)
        test_chempots.append(critical_chempots[-1] - 0.3)
    else:
        test_chempots = [li_ref + 2.0, li_ref + 1.0, li_ref, li_ref - 1.0, li_ref - 2.0, li_ref - 3.0]

    test_chempots = sorted(set(test_chempots), reverse=True)
    print(f"  GPD 采样点数: {len(test_chempots)}")

    results = []
    for mu_li in test_chempots:
        voltage = -(mu_li - li_ref)
        chempots = {li_element: mu_li}
        try:
            gpd = GrandPotentialPhaseDiagram(entries, chempots)
            target_gpd_entry = GrandPotPDEntry(target_entry, chempots)
            e_above = gpd.get_e_above_hull(target_gpd_entry)
            is_stable = (e_above is not None and e_above <= tolerance)
            decomp = {}
            if not is_stable and e_above is not None:
                try:
                    decomp_dict, _ = gpd.get_decomp_and_e_above_hull(target_gpd_entry, check_stable=False)
                    if decomp_dict:
                        for entry, amt in decomp_dict.items():
                            if hasattr(entry, 'original_entry'):
                                formula = entry.original_entry.composition.reduced_formula
                            else:
                                formula = entry.composition.reduced_formula
                            if formula not in [target_comp.reduced_formula, "Li"]:
                                decomp[formula] = float(amt)
                except Exception:
                    pass
            results.append({
                'voltage': voltage, 'chempot': mu_li, 'is_stable': is_stable,
                'e_above_hull': e_above if e_above is not None else float('inf'), 'decomp': decomp,
            })
        except Exception as e:
            print(f"  GPD 失败 at mu_Li={mu_li:.4f}: {e}")
            continue

    stable_ranges = _extract_stable_ranges_from_gpd(results)
    if not stable_ranges:
        print("  GPD: 未找到稳定区间")
        return None, None, None, None, results

    v_red_tol = min(r['v_min'] for r in stable_ranges)
    v_ox_tol = max(r['v_max'] for r in stable_ranges)

    refine_tol = min(1e-3, tolerance / 10.0)

    def _e_above_at_mu(mu_li):
        chempots = {li_element: mu_li}
        gpd = GrandPotentialPhaseDiagram(entries, chempots)
        return gpd.get_e_above_hull(GrandPotPDEntry(target_entry, chempots))

    def _refine_boundary(v_stable, v_unstable):
        mu_s, mu_u = li_ref - v_stable, li_ref - v_unstable
        try:
            for _ in range(60):
                mu_m = 0.5 * (mu_s + mu_u)
                if _e_above_at_mu(mu_m) <= refine_tol:
                    mu_s = mu_m
                else:
                    mu_u = mu_m
            return -(mu_s - li_ref)
        except Exception:
            return v_stable

    v_red, v_ox = v_red_tol, v_ox_tol
    lower_out = [r['voltage'] for r in results if (not r['is_stable']) and r['voltage'] < v_red_tol]
    if lower_out:
        v_red = _refine_boundary(v_red_tol, max(lower_out))
    upper_out = [r['voltage'] for r in results if (not r['is_stable']) and r['voltage'] > v_ox_tol]
    if upper_out:
        v_ox = _refine_boundary(v_ox_tol, min(upper_out))
    print(f"  容差窗口 (tol={tolerance:g} eV/atom): {v_red_tol:.3f} ~ {v_ox_tol:.3f} V")
    print(f"  精确窗口 (tol={refine_tol:g} eV/atom): {v_red:.3f} ~ {v_ox:.3f} V")

    if len(stable_ranges) > 1:
        print(f"  注意: 发现 {len(stable_ranges)} 个分离的稳定区间")
        for i, sr in enumerate(stable_ranges):
            print(f"    区间 {i+1}: {sr['v_min']:.3f} ~ {sr['v_max']:.3f} V")

    decomp_red = {}
    candidates_red = [r for r in results if not r['is_stable'] and r['voltage'] < v_red]
    if candidates_red:
        closest = max(candidates_red, key=lambda x: x['voltage'])
        decomp_red = closest['decomp']
    decomp_ox = {}
    candidates_ox = [r for r in results if not r['is_stable'] and r['voltage'] > v_ox]
    if candidates_ox:
        closest = min(candidates_ox, key=lambda x: x['voltage'])
        decomp_ox = closest['decomp']

    return v_red, v_ox, decomp_red, decomp_ox, results


def compute_ec_window_profile(entries, target_entry, li_ref, tolerance=0.05):
    pd = PhaseDiagram(entries)
    li_element = Element("Li")
    target_comp = target_entry.composition

    if li_element not in pd.elements:
        print("  ❌ Li 不在相图中")
        return None, None, None, None, None

    e_hull = pd.get_e_above_hull(target_entry)
    print(f"  目标相 {target_comp.reduced_formula} 的 energy_above_hull = {e_hull:.4f} eV/atom")
    if e_hull is not None and e_hull > tolerance:
        print(f"  参考: 全局相图中该相高于凸包 {e_hull:.4f} eV/atom")
        print(f"        但仍可能存在局部稳定的化学势区间")

    try:
        profile = pd.get_element_profile(li_element, target_comp)
    except Exception as e:
        print(f"  get_element_profile 失败: {e}")
        return None, None, None, None, None

    if not profile:
        print("  profile 为空")
        return None, None, None, None, None

    print(f"  Profile 区间数量: {len(profile)}")

    intervals = []
    for data in profile:
        chempot = data['chempot']
        voltage = -(chempot - li_ref)
        evolution = data['evolution']
        reaction = data['reaction']
        entries_list = data['entries']

        decomp = {}
        for entry in entries_list:
            f = entry.composition.reduced_formula
            if f != target_comp.reduced_formula and f != "Li":
                decomp[f] = 1.0

        intervals.append({
            'voltage': voltage,
            'chempot': chempot,
            'evolution': evolution,
            'decomp': decomp,
            'reaction': str(reaction)
        })

    stable_voltages = []
    decomp_at_voltage = {}
    for i, iv in enumerate(intervals):
        if abs(iv['evolution']) < 1e-6:
            v_left = iv['voltage']
            v_right = intervals[i+1]['voltage'] if i + 1 < len(intervals) else iv['voltage'] - 0.1
            stable_voltages.extend([v_left, v_right])
            mid_v = 0.5 * (v_left + v_right)
            decomp_at_voltage[mid_v] = iv['decomp']

    if stable_voltages:
        v_red = min(stable_voltages)
        v_ox = max(stable_voltages)
        decomp_red = {}
        decomp_ox = {}
        if decomp_at_voltage:
            v_near_red = min(decomp_at_voltage, key=lambda v: abs(v - v_red))
            v_near_ox = min(decomp_at_voltage, key=lambda v: abs(v - v_ox))
            decomp_red = decomp_at_voltage[v_near_red]
            decomp_ox = decomp_at_voltage[v_near_ox]
        print(f"  ✅ 找到严格稳定平台 (Profile 方法)")
        return v_red, v_ox, decomp_red, decomp_ox, intervals

    print("  ⚠ 未找到严格稳定平台，启用亚稳窄窗自动捕捉 (Tolerance Edge Scan)...")
    gpd_tol = 0.02
    res = compute_ec_window_gpd(entries, target_entry, li_ref, tolerance=gpd_tol)
    if res[0] is not None:
        v_red, v_ox, decomp_red, decomp_ox, _ = res
        print(f"  ✅ 亚稳窄窗捕捉成功 (允差 {gpd_tol} eV/atom)")
        return v_red, v_ox, decomp_red, decomp_ox, intervals

    print("  ❌ 无法捕捉到任何合理电压边界。")
    return None, None, None, None, None


def compute_ec_window(entries, target_entry, li_ref, tolerance=0.05):
    print("\n2. DFT 计算窗口 (GrandPotentialPhaseDiagram)...")
    result = compute_ec_window_gpd(entries, target_entry, li_ref, tolerance)
    if result[0] is not None:
        return result + ("GPD",)

    gpd_scan = result[4] or [] 

    print("\n  GPD 未找到严格稳定窗口，尝试 get_element_profile (适用于亚稳相)...")
    result = compute_ec_window_profile(entries, target_entry, li_ref, tolerance)
    if result[0] is not None:
        v_red, v_ox, decomp_red, decomp_ox, intervals = result
        return v_red, v_ox, decomp_red, decomp_ox, gpd_scan, "Profile"

    return None, None, None, None, gpd_scan, "Failed"


# ============================================================
# 5b. 可视化导出模块
# ============================================================

def plot_ec_window(gpd_results, v_red, v_ox, decomp_red, decomp_ox,
                   target_formula, method_tag, output_prefix):
    if not gpd_results:
        print("  ⚠ 无 GPD 数据，跳过电化学窗口图")
        return None, None

    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_results = [r for r in sorted(gpd_results, key=lambda x: x['voltage'])
                      if np.isfinite(r['e_above_hull'])]
    if not sorted_results:
        print("  ⚠ GPD 数据全部无效，跳过电化学窗口图")
        plt.close(fig)
        return None, None
    voltages = [r['voltage'] for r in sorted_results]
    e_above = [r['e_above_hull'] for r in sorted_results]
    is_stable = [r['is_stable'] for r in sorted_results]

    v_stable = [v for v, s in zip(voltages, is_stable) if s]
    e_stable = [e for e, s in zip(e_above, is_stable) if s]
    v_unstable = [v for v, s in zip(voltages, is_stable) if not s]
    e_unstable = [e for e, s in zip(e_above, is_stable) if not s]

    if v_unstable:
        ax.scatter(v_unstable, e_unstable, c='#e74c3c', s=25, alpha=0.5,
                   label='Unstable', zorder=2, edgecolors='none')
    if v_stable:
        ax.scatter(v_stable, e_stable, c='#27ae60', s=50, marker='s',
                   label='Stable', zorder=3, edgecolors='black', linewidth=0.5)

    if v_red is not None and v_ox is not None:
        ax.axvline(v_red, color='#3498db', linestyle='--', linewidth=2,
                   label=f'V_red = {v_red:.3f} V')
        ax.axvline(v_ox, color='#e67e22', linestyle='--', linewidth=2,
                   label=f'V_ox = {v_ox:.3f} V')
        ax.axvspan(v_red, v_ox, alpha=0.08, color='green')

        trans = ax.get_xaxis_transform()
        if decomp_red:
            text = 'Red: ' + ', '.join([f'{k}' for k in decomp_red.keys()])
            ax.text(v_red, 0.72, text, transform=trans,
                    fontsize=9, color='#3498db', ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
        if decomp_ox:
            text = 'Ox: ' + ', '.join([f'{k}' for k in decomp_ox.keys()])
            ax.text(v_ox, 0.72, text, transform=trans,
                    fontsize=9, color='#e67e22', ha='left', va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax.set_xlabel('Voltage (V vs Li/Li$^+$)', fontsize=13)
    ax.set_ylabel('Energy Above Hull (eV/atom)', fontsize=13)
    ax.set_title(f'Electrochemical Stability Window — {target_formula}\n({method_tag})',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.set_ylim(bottom=min(e_above) - 0.05 if e_above else -0.05,
                top=max(e_above) + 0.1 if e_above else 0.5)
    ax.grid(True, alpha=0.3, linestyle='--')

    png_path = f"{output_prefix}_ec_window.png"
    dat_path = f"{output_prefix}_ec_window.dat"

    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    with open(dat_path, 'w') as f:
        f.write(f"# Electrochemical Window Data for {target_formula}\n")
        f.write(f"# Method: {method_tag}\n")
        f.write(f"# V_red = {v_red:.6f} V, V_ox = {v_ox:.6f} V\n")
        f.write("# Voltage(V)  E_above_hull(eV/atom)  Is_Stable(1=stable,0=unstable)\n")
        for r in sorted_results:
            f.write(f"{r['voltage']:.6f}  {r['e_above_hull']:.6f}  {int(r['is_stable'])}\n")

    print(f"  📊 电化学窗口图: {png_path}")
    print(f"  📄 窗口数据 DAT: {dat_path}")
    return png_path, dat_path


def _deoverlap_pd_labels(fig):
    
    if not fig.axes:
        return
    if any(getattr(a, 'name', '') == '3d' for a in fig.axes):
        return 

    from matplotlib.text import Annotation
    import matplotlib.patheffects as pe

    texts = []
    for a in fig.axes:
        texts.extend(t for t in a.texts if t.get_text().strip())
    if len(texts) < 2:
        return

    fig.canvas.draw()
    try:
        renderer = fig.canvas.get_renderer()
    except AttributeError:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        renderer = FigureCanvasAgg(fig).get_renderer()

    n = len(texts)
    boxes = [t.get_window_extent(renderer) for t in texts]
    bad = [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            if boxes[i].overlaps(boxes[j]):
                bad[i] = bad[j] = True
    if not any(bad):
        return 

    items = []   # [label_axes, dx, dy, px, py, formula]
    for i, t in enumerate(texts):
        if not bad[i]:
            continue
        tax = t.axes if t.axes is not None else fig.axes[0]
        px, py = t.get_transform().transform(t.get_position()) 
        if isinstance(t, Annotation) and getattr(t, 'xycoords', None) == 'data':
            dx, dy = float(t.xy[0]), float(t.xy[1])   
            px, py = tax.transData.transform((dx, dy))  
        else:  
            dx, dy = tax.transData.inverted().transform((px, py))
        items.append([tax, dx, dy, float(px), float(py), t.get_text()])
        t.remove()

    probe_ax = items[0][0]
    probe = probe_ax.text(0, 0, "88", fontsize=11, fontweight='bold')
    fig.canvas.draw()
    pb = probe.get_window_extent(renderer)
    probe.remove()
    tw_px = max(pb.width * 1.4, 14.0)
    th_px = max(pb.height * 1.6, 18.0)

    placed = [(boxes[i].x0, boxes[i].y0, boxes[i].x1, boxes[i].y1)
              for i in range(n) if not bad[i]]

    mapping = []
    for k, (tax, dx, dy, px, py, formula) in enumerate(items, 1):
        inv = tax.transData.inverted()
        chosen = None
        for ring in range(1, 20):
            nslots = 6 * ring
            for s in range(nslots):
                ang = 2 * np.pi * s / nslots
                cx = px + ring * tw_px * 1.6 * np.cos(ang)
                cy = py + th_px * 0.8 + ring * th_px * 1.6 * np.sin(ang)
                box = (cx - tw_px / 2, cy, cx + tw_px / 2, cy + th_px)
                clash = any(not (box[2] < b[0] or box[0] > b[2] or
                                 box[3] < b[1] or box[1] > b[3])
                            for b in placed)
                if not clash:
                    chosen = (cx, cy, box)
                    break
            if chosen:
                break
        if chosen is None: 
            cx, cy = px, py + th_px * (1.2 * k)
            chosen = (cx, cy, (cx - tw_px / 2, cy, cx + tw_px / 2, cy + th_px))

        tx, ty = inv.transform((chosen[0], chosen[1]))
        ann = tax.annotate(
            str(k), xy=(dx, dy), xytext=(tx, ty),
            fontsize=11, fontweight='bold', color='black',
            ha='center', va='bottom', zorder=31,
            arrowprops=dict(arrowstyle='-', color='0.35', lw=0.8,
                            shrinkA=1, shrinkB=3))
        ann.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white')])
        placed.append(chosen[2])
        mapping.append((k, formula))

    legend_text = "\n".join(f"{k}: {f}" for k, f in mapping)
    x1 = max(a.get_position().x1 for a in fig.axes)
    ymid = 0.5 * (min(a.get_position().y0 for a in fig.axes) +
                  max(a.get_position().y1 for a in fig.axes))
    fig.text(min(x1 + 0.02, 0.98), ymid, legend_text,
             fontsize=10, va='center', ha='left',
             bbox=dict(boxstyle='round,pad=0.45', fc='0.97', ec='0.7', lw=0.8))


def _plot_highdim_hull_projection(entries_unique, pd, target_formula, output_prefix):

    if Element("Li") in pd.elements:
        x_el = Element("Li")
    else:
        x_el = sorted(pd.elements, key=lambda el: el.X)[0]

    rows = []
    for e in entries_unique:
        rows.append((e.composition.get_atomic_fraction(x_el),
                     pd.get_e_above_hull(e),
                     e.composition.reduced_formula))
    xs = np.array([r[0] for r in rows])
    ehs = np.array([r[1] for r in rows])
    labs = [r[2] for r in rows]
    stable = ehs <= 1e-3

    fig, ax = plt.subplots(figsize=(12, 9))
    order = np.argsort(xs[stable])
    xs_s, ehs_s = xs[stable][order], ehs[stable][order]
    ax.plot(xs_s, ehs_s, '-', color='0.4', lw=1.2, zorder=1)
    ax.scatter(xs[~stable], ehs[~stable], s=16, c='0.75', edgecolors='none',
               zorder=2, label='metastable')
    ax.scatter(xs_s, ehs_s, s=60, c='black', zorder=3,
               label=f'stable ({len(pd.elements)}-component hull)')

    t_red = Composition(target_formula).reduced_formula
    target_eh = None
    for e in entries_unique:
        if e.composition.reduced_formula == t_red:
            target_eh = pd.get_e_above_hull(e)
            ax.scatter([e.composition.get_atomic_fraction(x_el)], [target_eh],
                       marker='*', s=420, c='red', edgecolors='black', linewidths=1.0,
                       zorder=5, label=f'target: {target_formula}')
            break

    for x, y, lab, st in zip(xs, ehs, labs, stable):
        if st:
            ax.text(x, y + 0.004, lab, fontsize=9, ha='center', va='bottom')

    ymax = min(max(0.08, float(np.percentile(ehs, 90))), 0.25)
    if target_eh is not None and target_eh > ymax:
        ymax = target_eh * 1.08
    ax.set_ylim(-0.015, ymax)
    ax.set_xlim(-0.03, max(1.03, xs.max() + 0.03))
    ax.set_xlabel(f"Mole fraction of {x_el.symbol}  $x_{{{x_el.symbol}}}$", fontsize=13)
    ax.set_ylabel("Energy above hull (eV/atom)", fontsize=13)
    ax.set_title(f"{target_formula} — {len(pd.elements)}-component system: "
                 f"hull-distance projection (exact $E_{{hull}}$ in full composition space)",
                 fontsize=13)
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right', fontsize=10)

    try:
        _deoverlap_pd_labels(fig)
    except Exception as _e:
        print(f"  ⚠ 标签去重叠跳过(不影响出图): {_e}")

    png_path = f"{output_prefix}_phase_diagram.png"
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  📊 高维投影相图 ({len(pd.elements)} 元 -> x_{x_el.symbol} 投影): {png_path}")


def plot_phase_diagram(entries, target_formula, output_prefix):

    by_formula = {}
    for e in entries:
        key = e.composition.reduced_formula
        if key not in by_formula or e.energy_per_atom < by_formula[key].energy_per_atom:
            by_formula[key] = e
    entries_unique = list(by_formula.values())
    if len(entries_unique) < len(entries):
        print(f"  📌 相图合并同化学式重复条目: {len(entries)} -> {len(entries_unique)} "
              f"(高能量多晶型不影响凸包)")

    pd = PhaseDiagram(entries_unique)

    if len(pd.elements) > 4:
        print(f"  ℹ {len(pd.elements)} 元体系超出 PDPlotter 的 1-4 元限制, "
              f"改用 Li 分数-E_above_hull 投影图 (纵轴仍在完整相图中精确计算)")
        try:
            _plot_highdim_hull_projection(entries_unique, pd, target_formula, output_prefix)
        except Exception as e:
            print(f"  ⚠ 高维投影相图生成失败: {e}")
    else:
      try:
        from pymatgen.analysis.phase_diagram import PDPlotter
        plotter = PDPlotter(pd, backend="matplotlib", markersize=8)
        fig_or_ax = plotter.get_plot()

        if hasattr(fig_or_ax, 'savefig'):
            fig = fig_or_ax
        elif hasattr(fig_or_ax, 'get_figure'):
            fig = fig_or_ax.get_figure()
        else:
            fig = plt.gcf()

        if fig.axes and getattr(fig.axes[0], 'name', '') != '3d':
            w, h = fig.get_size_inches()
            fig.set_size_inches(max(w, 12.0), max(h, 9.0))

        try:
            _deoverlap_pd_labels(fig)
        except Exception as _e:
            print(f"  ⚠ 标签去重叠跳过(不影响出图): {_e}")

        png_path = f"{output_prefix}_phase_diagram.png"
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  📊 能量凸包图: {png_path}")
      except Exception as e:
        print(f"  ⚠ 能量凸包图生成失败: {e}")

    dat_path = f"{output_prefix}_phase_diagram.dat"
    with open(dat_path, 'w') as f:
        f.write(f"# Phase Diagram (Convex Hull) Data for {target_formula}\n")
        f.write("# Entry_ID  Formula  Energy_per_atom(eV)  E_above_hull(eV/atom)  Is_Stable(1=on_hull)\n")
        for e in entries_unique:
            e_hull = pd.get_e_above_hull(e)
            is_stable = 1 if e_hull <= 1e-4 else 0
            f.write(f"{e.entry_id}  {e.composition.reduced_formula}  "
                    f"{e.energy_per_atom:.6f}  {e_hull:.6f}  {is_stable}\n")
    print(f"  📄 凸包数据 DAT: {dat_path}")
    return dat_path


def plot_grand_potential(entries, target_entry, li_ref, target_formula, output_prefix):
    pd = PhaseDiagram(entries)
    li_element = Element("Li")

    if li_element not in pd.elements:
        print("  ⚠ Li 不在相图中，跳过巨势相图")
        return None, None

    critical_chempots = sorted(pd.get_transition_chempots(li_element), reverse=True)
    mu_min = critical_chempots[-1] - 0.5 if critical_chempots else li_ref - 3.0
    mu_max = critical_chempots[0] + 0.5 if critical_chempots else li_ref + 1.0
    mu_range = np.linspace(mu_min, mu_max, 300)

    fig, ax = plt.subplots(figsize=(11, 7))
    phase_data = {}

    for mu in mu_range:
        voltage = -(mu - li_ref)
        chempots = {li_element: mu}
        try:
            gpd = GrandPotentialPhaseDiagram(entries, chempots)
            for entry in gpd.stable_entries:
                formula = entry.composition.reduced_formula
                gp = entry.energy / entry.composition.num_atoms
                if formula not in phase_data:
                    phase_data[formula] = {'voltage': [], 'gp': []}
                phase_data[formula]['voltage'].append(voltage)
                phase_data[formula]['gp'].append(gp)
        except Exception:
            continue

    target_comp = Composition(target_formula).reduced_formula
    sorted_phases = sorted(phase_data.keys(), key=lambda x: len(phase_data[x]['voltage']), reverse=True)
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    color_map = {ph: colors[i % 20] for i, ph in enumerate(sorted_phases)}

    for ph in sorted_phases:
        data = phase_data[ph]
        if len(data['voltage']) < 2:
            continue
        vd = {}
        for v, g in zip(data['voltage'], data['gp']):
            vd[v] = g
        v_sorted = sorted(vd.keys())
        g_sorted = [vd[v] for v in v_sorted]
        lw = 2.5 if ph == target_comp else 1.2
        alpha = 1.0 if ph == target_comp else 0.7
        zorder = 5 if ph == target_comp else 2
        label = f"{ph} {'(target)' if ph == target_comp else ''}"
        ax.plot(v_sorted, g_sorted, '-', color=color_map[ph],
                linewidth=lw, alpha=alpha, zorder=zorder, label=label)

    ax.set_xlabel('Voltage (V vs Li/Li$^+$)', fontsize=13)
    ax.set_ylabel('Grand Potential (eV/atom)', fontsize=13)
    ax.set_title(f'Grand Potential Phase Diagram — {target_formula}', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=8, ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    png_path = f"{output_prefix}_grand_potential.png"
    dat_path = f"{output_prefix}_grand_potential.dat"

    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    with open(dat_path, 'w') as f:
        f.write(f"# Grand Potential Phase Diagram Data for {target_formula}\n")
        f.write(f"# Li_ref = {li_ref:.6f} eV/atom\n")
        f.write("# Phase  Voltage(V)  Grand_Potential(eV/atom)\n")
        for ph in sorted_phases:
            data = phase_data[ph]
            vd = {}
            for v, g in zip(data['voltage'], data['gp']):
                vd[v] = g
            for v in sorted(vd.keys()):
                f.write(f"{ph}  {v:.6f}  {vd[v]:.6f}\n")

    print(f"  📊 巨势相图: {png_path}")
    print(f"  📄 巨势数据 DAT: {dat_path}")
    return png_path, dat_path


def export_all_visualizations(entries, target_entry, li_ref, gpd_results,
                              v_red, v_ox, decomp_red, decomp_ox,
                              target_formula, method_tag, output_prefix):
    print(f"\n{'='*60}")
    print("4. 导出可视化图表与数据")
    print(f"{'='*60}")

    if gpd_results:
        plot_ec_window(gpd_results, v_red, v_ox, decomp_red, decomp_ox,
                       target_formula, method_tag, output_prefix)

    plot_phase_diagram(entries, target_formula, output_prefix)
    plot_grand_potential(entries, target_entry, li_ref, target_formula, output_prefix)

    print(f"\n  ✅ 所有图表已导出到当前目录，前缀: {output_prefix}_")


# ============================================================
# 6. 材料选择
# ============================================================
def get_material_info():
    print("\n" + "="*60)
    print("选择材料输入方式:")
    print("  1. 预定义材料")
    print("  2. 自定义化学式")
    print("  3. 从 CIF 文件读取")
    print("="*60)
    choice = input("请输入选项 (1/2/3): ").strip()
    if choice == "1":
        print("\n预定义材料:")
        print("  1. LiCoO2 (LCO)")
        print("  2. Li6PS5Cl (LPSC)")
        print("  3. Li2O")
        print("  4. Li3PS4")
        print("  5. LiNi0.8Co0.1Mn0.1O2 (NCM811)")
        print("  6. LiNi0.5Co0.2Mn0.3O2 (NCM523)")
        print("  7. LiNi0.6Co0.2Mn0.2O2 (NCM622)")
        print("  8. LiNi1/3Co1/3Mn1/3O2 (NCM333)")
        sub_choice = input("请输入选项 (1-8): ").strip()
        predefined = {
            "1": ("LiCoO2", ["Li", "Co", "O"], "3.0 ~ 4.2 V"),
            "2": ("Li6PS5Cl", ["Li", "P", "S", "Cl"], "0.5 ~ 2.5 V"),
            "3": ("Li2O", ["Li", "O"], "2.5 ~ 3.0 V"),
            "4": ("Li3PS4", ["Li", "P", "S"], "2.0 ~ 3.0 V"),
            "5": ("LiNi0.8Co0.1Mn0.1O2", ["Li", "Ni", "Co", "Mn", "O"], "3.0 ~ 4.3 V"),
            "6": ("LiNi0.5Co0.2Mn0.3O2", ["Li", "Ni", "Co", "Mn", "O"], "3.0 ~ 4.3 V"),
            "7": ("LiNi0.6Co0.2Mn0.2O2", ["Li", "Ni", "Co", "Mn", "O"], "3.0 ~ 4.3 V"),
            "8": ("LiNi1/3Co1/3Mn1/3O2", ["Li", "Ni", "Co", "Mn", "O"], "3.0 ~ 4.3 V"),
        }
        if sub_choice not in predefined: return None, None, None
        return predefined[sub_choice]
    elif choice == "2":
        formula = input("请输入化学式 (如: Li10GeP2S12): ").strip()
        try:
            comp = Composition(formula)
            elements = [str(el) for el in comp.elements]
            exp_window = input("请输入实验参考窗口: ").strip() or "未知"
            return formula, elements, exp_window
        except Exception as e:
            print(f"解析化学式失败: {e}"); return None, None, None
    elif choice == "3":
        cif_path = input("请输入 CIF 文件路径: ").strip()
        if not os.path.exists(cif_path): print(f"文件不存在: {cif_path}"); return None, None, None
        try:
            parser = CifParser(cif_path)
            structures = parser.get_structures()
            if not structures: print("无法解析 CIF 文件"); return None, None, None
            structure = structures[0]
            formula = structure.composition.reduced_formula
            elements = [str(el) for el in structure.composition.elements]
            exp_window = input("请输入实验参考窗口: ").strip() or "未知"
            return formula, elements, exp_window, structure, cif_path
        except Exception as e:
            print(f"读取 CIF 异常: {e}"); return None, None, None
    else: return None, None, None


# ============================================================
# 7. 主计算流程
# ============================================================
def main():
    print("="*60)
    print("通用电化学窗口计算 v4.7 (GPD + 精确边界 + Profile + MLP + 声子振动熵 + 高维相图投影 + 可视化)")
    print("="*60)

    result = get_material_info()
    if result is None: return
    if len(result) == 5:
        target_formula, elements, exp_window, target_structure, cif_path = result
        from_cif = True
    else:
        target_formula, elements, exp_window = result
        from_cif = False
        target_structure = None

    print(f"\n1. 加载 MP 竞争相数据: {target_formula}")
    print(f"   元素: {elements}")

    entries = load_entries_from_mp(API_KEY, elements)
    structure, struct_source = auto_or_interactive_fetch(API_KEY, target_formula, from_cif, target_structure)

    target = None
    target_comp = Composition(target_formula)
    for e in entries:
        if e.composition.reduced_formula == target_comp.reduced_formula:
            target = e
            break

    if target is None:
        print(f"\n[能量溯源] MP 数据库中未找到 {target_formula} 的能量信息。")
        if MACE_AVAILABLE:
            print("  将自动使用 MACE 进行 0K 单点能计算作为初始基准。")
            mace = MACEEnergy()
            energy, _ = mace.get_structure_energy(structure)
            if energy is not None:
                target = ComputedEntry(
                    composition=structure.composition,
                    energy=energy,
                    entry_id=f"MACE_0K_{target_formula}",
                    correction=0.0
                )
                entries.append(target)
                print(f"   ✅ 目标能量 (MACE 0K): {energy/len(structure):.4f} eV/atom")
        else:
            print("   ❌ 缺少能量且无 MACE，无法继续计算。")
            return

    print(f"\n  当前使用的能量基准: {target.energy_per_atom:.4f} eV/atom")
    print(f"  结构来源: {struct_source}")

    li_ref = None
    for e in entries:
        if e.composition.is_element and str(e.composition.elements[0]) == "Li":
            li_ref = e.energy_per_atom; break
    if li_ref is None:
        print("   ❌ 未在数据中找到 Li 单质参考能量")
        li_ref_input = input("   请手动输入 Li 参考能量 (eV/atom)，或按回车使用默认值 -2.3867: ").strip()
        if li_ref_input:
            li_ref = float(li_ref_input)
            print(f"   Li 参考: 用户输入 {li_ref:.4f} eV/atom")
        else:
            li_ref = -2.3867
            print(f"   ⚠ Li 参考: 使用硬编码默认值 {li_ref:.4f} eV/atom (PBE)")
    else:
        print(f"   Li 参考: {li_ref:.4f} eV/atom")

    tolerance = float(input(f"\n容差 (eV/atom, 默认0.05): ").strip() or 0.05)
    temperatures = [300] if not input(f"\n温度 (K, 默认300): ").strip() else [float(t) for t in input().split(",")]
    md_steps = int(input(f"\nMLP MD 采样步数 (默认2000步, CPU 建议<=2000): ").strip() or 2000)
    equil_steps = int(input(f"MLP MD 平衡化步数 (默认1000步): ").strip() or 1000)

    mlp_mode = None
    mlp = None
    entropy_mode = "md"
    use_mlp = input(f"\n是否使用 MLP (MACE/CHGNET) 进行温度修正? (y/n): ").strip().lower()
    if use_mlp == 'y':
        print("\n选择 MLP 模型:")
        print("  1. MACE (推荐，支持完整 MD 温度修正 + 声子振动熵)")
        print("  2. CHGNET (快速静态计算，MD 支持有限)")
        mlp_choice = input("请输入选项 (1/2): ").strip()
        if mlp_choice == "1" and MACE_AVAILABLE:
            print("\n选择 MACE 模型家族:")
            available_families = []
            for fid, cfg in MACE_MODEL_CONFIG.items():
                if cfg["available"]:
                    available_families.append((fid, cfg["name"]))
                    print(f"  {len(available_families)}. {cfg['name']}")
            
            if not available_families:
                print("  ⚠ 没有可用的 MACE 模型家族")
                mlp = None
            else:
                family_choice = input(f"请输入选项 (1-{len(available_families)}, 默认1): ").strip() or "1"
                try:
                    family_idx = int(family_choice) - 1
                    if 0 <= family_idx < len(available_families):
                        model_family = available_families[family_idx][0]
                    else:
                        model_family = available_families[0][0]
                except ValueError:
                    model_family = available_families[0][0]
                
                cfg = MACE_MODEL_CONFIG[model_family]
                available_sizes = list(cfg["sizes"].keys())
                print(f"\n选择 {cfg['name']} 模型大小:")
                for i, sz in enumerate(available_sizes, 1):
                    print(f"  {i}. {sz}")
                size_choice = input(f"请输入选项 (1-{len(available_sizes)}, 默认medium): ").strip()
                try:
                    size_idx = int(size_choice) - 1
                    model_size = available_sizes[size_idx] if 0 <= size_idx < len(available_sizes) else "medium"
                except ValueError:
                    model_size = "medium"
                
                mlp = MACEEnergy(model_family=model_family, model_size=model_size)
        elif mlp_choice == "2" and CHGNET_AVAILABLE:
            mlp = CHGNETEnergy()
        else:
            print("  所选 MLP 不可用，回退到纯 DFT")
            mlp = None

        if mlp:
            print("\n选择 MLP 应用模式:")
            print("  1. 仅目标相 (快速，但混合 DFT/MLP 理论水平)")
            print("  2. 全局凸包稳定相 (慢，但 300K 相图自洽，推荐)")
            mode_choice = input("请输入选项 (1/2): ").strip()
            if mode_choice == "2":
                mlp_mode = "global"
            else:
                mlp_mode = "target"
                print("\n  ⚠⚠⚠ 警告: 仅目标相模式在热力学上严格不自洽")
                print("     竞争相仍使用 DFT 能量，仅目标相使用 MLP 能量")
                print("     结果仅供定性趋势分析，不可用于定量比较")
                
            if mlp.name == "mace":
                print("\n选择温度修正方案 (振动熵 -T*S 由 MACE 有限位移声子获得, 无需 DFT):")
                print("  1. MD 势能修正 (原方案, 不含振动熵)")
                print("  2. MD 势能修正 + 声子振动熵 -T*S (推荐)")
                print("  3. 纯声子自由能 F_vib(T) (含零点能, 无需 MD, 速度最快)")
                em = input("请输入选项 (1/2/3, 默认2): ").strip() or "2"
                entropy_mode = {"1": "md", "2": "md+entropy", "3": "phonon"}.get(em, "md+entropy")
                if entropy_mode != "md" and mlp_mode == "global":
                    print("  ⚠ 提示: 全局模式下每个凸包稳定相都需一次声子计算, "
                          "总耗时约为纯 MD 方案的 2~3 倍")
            else:
                entropy_mode = "md"

    v_red_dft, v_ox_dft, decomp_red_dft, decomp_ox_dft, detail_data, method_used = compute_ec_window(
        entries, target, li_ref, tolerance=tolerance
    )

    dft_result = None
    if v_red_dft is not None:
        dft_result = (v_red_dft, v_ox_dft)
        print(f"\n{'='*60}")
        tag = "GPD" if method_used == "GPD" else "Profile/亚稳近似"
        print(f"[DFT 结果 - {tag}] {target_formula}")
        print(f"  结构来源: {struct_source}")
        print(f"  电化学窗口: {v_red_dft:.3f} ~ {v_ox_dft:.3f} V vs Li/Li+")
        print(f"  窗口宽度: {v_ox_dft - v_red_dft:.3f} V")
        print(f"  实验参考: {exp_window}")
        print(f"{'='*60}")
        print(f"\n还原极限 ({v_red_dft:.3f}V) 分解产物:")
        if decomp_red_dft:
            for f, a in sorted(decomp_red_dft.items(), key=lambda x: -x[1]):
                print(f"    {f}: {a:.4f}")
        else:
            print("    无")
        print(f"氧化极限 ({v_ox_dft:.3f}V) 分解产物:")
        if decomp_ox_dft:
            for f, a in sorted(decomp_ox_dft.items(), key=lambda x: -x[1]):
                print(f"    {f}: {a:.4f}")
        else:
            print("    无")
        if method_used == "Profile":
            print("\n  (注: 使用 Profile 分解电压近似，窗口边界为分解反应临界点)")
    else:
        print(f"\n⚠ {target_formula} 在 DFT 下无法计算电化学窗口")

    output_prefix = f"ec_window_{target_formula}"
    export_all_visualizations(
        entries, target, li_ref, detail_data,
        v_red_dft, v_ox_dft, decomp_red_dft, decomp_ox_dft,
        target_formula, method_used if dft_result else "Failed", output_prefix
    )

    all_mace_results = {}
    if mlp and dft_result:
        for temp in temperatures:
            print(f"\n{'='*60}")
            print(f"3. MLP ({mlp.name.upper()}) 温度修正: {temp}K")
            print(f"{'='*60}")

            if mlp_mode == "global":
                print("\n[全局 MLP 模式] 将对凸包稳定相重建 300K 相图...")
                corrected_entries = apply_global_mlp_correction(
                    entries, mlp, API_KEY, temperature=temp, md_steps=md_steps,
                    equil_steps=equil_steps, entropy_mode=entropy_mode
                )
                target_corrected = None
                for e in corrected_entries:
                    if e.entry_id and target.entry_id and e.entry_id.startswith(target.entry_id):
                        target_corrected = e
                        break
                if target_corrected is None:
                    if structure:
                        print("\n[目标相补充修正] 目标相为亚稳态，补充其 MLP 能量...")
                        corr = (mlp.compute_free_energy_correction(structure, temperature=temp,
                        md_steps=md_steps, equil_steps=equil_steps, entropy_mode=entropy_mode)
                        if hasattr(mlp, 'compute_free_energy_correction') else
                        mlp.compute_temperature_correction(structure, temperature=temp,
                        md_steps=md_steps, equil_steps=equil_steps))
                        new_energy = target.energy + corr * target.composition.num_atoms
                        target_corrected = ComputedEntry(
                            composition=target.composition,
                            energy=new_energy,
                            entry_id=target.entry_id + f"_MLP{int(temp)}K",
                            correction=0.0
                        )
                        corrected_entries.append(target_corrected)
                    else:
                        target_corrected = target
                entries_for_calc = corrected_entries
                target_for_calc = target_corrected
            else:
                if structure is None:
                    print("  ⚠ 无目标相结构，无法做 MLP 修正")
                    continue
                print("\n[仅目标相模式] 仅修正目标相能量...")
                corr = (mlp.compute_free_energy_correction(structure, temperature=temp,
                        md_steps=md_steps, equil_steps=equil_steps, entropy_mode=entropy_mode)
                        if hasattr(mlp, 'compute_free_energy_correction') else
                        mlp.compute_temperature_correction(structure, temperature=temp,
                        md_steps=md_steps, equil_steps=equil_steps))
                new_energy = target.energy + corr * target.composition.num_atoms
                target_corrected = ComputedEntry(
                    composition=target.composition,
                    energy=new_energy,
                    entry_id=target.entry_id + f"_MLP{int(temp)}K",
                    correction=0.0
                )
                entries_for_calc = []
                for e in entries:
                    if e.entry_id == target.entry_id:
                        entries_for_calc.append(target_corrected)
                    else:
                        entries_for_calc.append(e)
                target_for_calc = target_corrected

            (v_red_mace, v_ox_mace, decomp_red_mace, decomp_ox_mace,
             detail_mace, method_mace) = compute_ec_window(
                entries_for_calc, target_for_calc, li_ref, tolerance=tolerance
            )
            if v_red_mace is not None:
                print(f"\n{'='*60}")
                print(f"[MLP {temp}K 结果 - {method_mace}] {target_formula}")
                print(f"  电化学窗口: {v_red_mace:.3f} ~ {v_ox_mace:.3f} V vs Li/Li+")
                print(f"  窗口宽度: {v_ox_mace - v_red_mace:.3f} V")
                print(f"{'='*60}")
                all_mace_results[f"{temp}K"] = {
                    'voltage_window': [round(v_red_mace, 3), round(v_ox_mace, 3)],
                    'window_width': round(v_ox_mace - v_red_mace, 3),
                    'method': method_mace,
                    'mlp_mode': mlp_mode
                }
                try:
                    export_all_visualizations(
                        entries_for_calc, target_for_calc, li_ref, detail_mace,
                        v_red_mace, v_ox_mace, decomp_red_mace, decomp_ox_mace,
                        target_formula,
                        f"{method_mace}+{mlp.name.upper()}{int(temp)}K",
                        f"ec_window_{target_formula}_{mlp.name.upper()}{int(temp)}K"
                    )
                except Exception as e:
                    print(f"  ⚠ MLP 图表导出失败(不影响计算结果): {e}")

    output = {
        'formula': target_formula,
        'structure_source': struct_source,
        'experimental_reference': exp_window,
        'parameters': {
            'tolerance': tolerance,
            'mlp_md_steps': md_steps,
            'mlp_equil_steps': equil_steps,
            'mlp_mode': mlp_mode,
            'mlp_entropy_mode': entropy_mode,
            'mlp_engine': mlp.name if mlp else None
        },
        'dft_0k': {
            'voltage_window': [round(v_red_dft, 3), round(v_ox_dft, 3)] if dft_result else None,
            'window_width': round(v_ox_dft - v_red_dft, 3) if dft_result else 0,
            'method': method_used if dft_result else None,
        },
        'mlp_temperature_correction': all_mace_results if all_mace_results else None
    }
    filename = f"ec_window_{target_formula}.json"
    with open(filename, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n结果已保存到 {filename}")
    print("\n" + "="*60)
    print("计算完成!")
    print("="*60)


if __name__ == "__main__":
    main()

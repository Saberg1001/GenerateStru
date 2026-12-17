#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
由化学式清单驱动的批量结构生成。

两个脚本的分工
------------
generate_stru.py
    单目标引擎。给定一个基体结构/化学式、目标化学式、一次 host -> dopant
    取代及其数值参数（超胞、采样、筛选、弛豫），生成并排序候选结构。

batch_generate.py（本文件）
    编排器。读取化学式清单，为每个目标规划一个或多个取代阶段，整条路径只扩胞
    一次，逐阶段调用引擎，并记录进度和结果。

通用 JSON profile（profiles/default.json）提供运行默认值；项目可覆盖或直接
在命令行传入相同字段。GPU、本地基体、输出根目录都是 profile/CLI 设置，
不是独立脚本。

主要流程
--------
1. 读取化学式清单；以目标化学式作为唯一追踪键，base 为必填的母体化学式。
2. 为每个目标规划一个或多个组成操作阶段：
   parent -> intermediate -> ... -> target。
   每个阶段执行一次 host -> dopant 取代、非 Li 空位或非 Li 间隙操作，
   Li 作为独立电荷补偿通道按阶段目标组成增减。
   超胞每个目标只扩一次：体积倍数是所有阶段分母的最小公倍数。
   默认不再额外放大（--min-formula-units 0），只受 --max-supercell-atoms
   上限约束；通过 stage 1 的 --supercell-multiplier 应用。后续阶段用
   --scaling 1,1,1 --keep-cell 保持同一胞，保证每一步组成都是整数。
   默认允许有理逼近：精确整数化放不进预算时退到预算内最大倍数。
   只有显式 --no-allow-stoichiometry-approximation 才强制精确匹配并跳过。
3. 逐阶段调用 generate_stru.py，默认使用固定的
   --n-candidates / --n-relax / --relax-steps；默认参数为
   --fmax 0.05 --relax-optimizer FIRE --device auto。
   可选 --adaptive-budget 会按阶段位置和超胞大小自动缩放这三项。
   最终阶段写入 <output-root>/<target formula>/，中间阶段写入
   <output-root>/_stages/。
4. 写实时日志和机器可读的 progress.csv。
5. 每次运行结束在 run.log 中打印总览；逐目标明细见 progress.csv、
   <target>/summary.json 和 <target>/ranking.csv。

日志刻意复用 generate_stru.py 打印的同一批行：
    [BaseStru]       基体结构来源
    [Stoichiometry]  实际取代/组成
    [Candidates]     生成的唯一候选数
    [Screen]         单点筛选进度（done/total）
    [Relax]          选中候选、逐候选收敛、弛豫批次进度
    summary.json     最终计数和最低能量（每阶段后读取）

Profile
-------
profiles/default.json 是完整模板：输入 TSV、输出根目录、批量配置和全部
可转发的引擎默认值。项目专用 profile 可以覆盖 label / tasks，
而无需修改本脚本：

    profiles/default.json  {"input": "formula/LPSC-exp.tsv",
                            "output_root": "output/LPSC-exp",
                            "defaults": {"no_mp": false, ...}}

    python batch_generate.py --profile profiles/default.json
    python batch_generate.py --profile profiles/default.json --check-bases
    python batch_generate.py --profile profiles/default.json --sync-bases
    python batch_generate.py --profile profiles/default.json --device cuda

典型用法
--------
    # 只查看规划阶段，不运行
    /home/ziyiguo/project/mattergen/.venv/bin/python \
        batch_generate.py --dry-run

    # 运行全部规划任务
    /home/ziyiguo/project/mattergen/.venv/bin/python \
        batch_generate.py

    # 只运行指定任务，并从之前的 checkpoint 续跑
    /home/ziyiguo/project/mattergen/.venv/bin/python \
        batch_generate.py --only Li5.7PS4.7Cl1.3 Li5.5PS4.5Cl1.5 --resume

    # 在另一个终端跟踪日志
    tail -f output/LPSC-exp/run.log

说明
----
* 规划器要求 "base" 列是具体母体化学式（例如 Li6PS5Cl），优先选择阶段更少且已有本地 CIF 的母体。
* 本地 parent CIF 会在 basestru/（递归子目录）、output/、output_local/、
  profile 输出根目录及其 _stages/ 中查找。找不到时，除非指定 --no-mp，
  否则允许 generate_stru.py 回退到 Materials Project。
* 运行结束会把组成与目标化学式精确一致（元素比例 1:1）的
  best_structure.cif 按运行批次复制到 basestru/<run_tag>/<formula>.cif；
  不要求弛豫收敛，近似组成的结构不会进入 basestru。
  --no-collect-bases 可关闭。
* 有些组成无法通过取代、空位、间隙与 Li 补偿达到，或需要非负 Li 以外的
  中间组成；这些任务会以 SKIPPED 和原因报告，而不是被静默改变化学式。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from mlip_env import resolve_mlip_python
except ImportError:  # imported as main.batch_generate
    from main.mlip_env import resolve_mlip_python

try:
    from potentials import (
        MLIP_CHOICES,
        validate_model_choice,
        validate_model_for_mlip,
    )
except ImportError:  # imported as main.batch_generate
    from main.potentials import (
        MLIP_CHOICES,
        validate_model_choice,
        validate_model_for_mlip,
    )

try:
    from generation_params import add_engine_arguments
except ImportError:  # imported as main.batch_generate
    from main.generation_params import add_engine_arguments

try:
    from oxidation_states import (
        CHARGE_TOLERANCE,
        find_neutral_valence_model,
        oxidation_candidates as _oxidation_candidates,
    )
except ImportError:  # imported as main.batch_generate
    from main.oxidation_states import (
        CHARGE_TOLERANCE,
        find_neutral_valence_model,
        oxidation_candidates as _oxidation_candidates,
    )

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
GENERATE = SCRIPT_DIR / "generate_stru.py"
# 数据目录都在项目根目录（main 的上一级），与脚本分开
DEFAULT_CSV = PROJECT_ROOT / "formula" / "LPSC-exp.tsv"
BASESTRU_DIR = SCRIPT_DIR / "basestru"
OUTPUT_ROOT = PROJECT_ROOT / "output" / "LPSC-exp"
PROPERTY_DIR = SCRIPT_DIR / "property_calculation"
if str(PROPERTY_DIR) not in sys.path:
    sys.path.insert(0, str(PROPERTY_DIR))
try:
    from run_property import (
        find_local as find_local_structure,
        mp_lookup as mp_lookup_structure,
        resolve_api_key as resolve_property_api_key,
    )
except ImportError:  # imported as main.batch_generate
    from property_calculation.run_property import (
        find_local as find_local_structure,
        mp_lookup as mp_lookup_structure,
        resolve_api_key as resolve_property_api_key,
    )

from property_jobs import (
    PropertyJob,
    job_is_done,
    read_json as read_property_json,
    write_job_status,
    write_json_atomic as write_property_json_atomic,
    write_property_indexes,
)


S_HALOGEN_FILTER = "free-anion-prefer"

# 批量入口额外开放给 profile/CLI 的引擎参数。这些字段不在 batch 自己的
# 固定参数列表里，但会原样转发给每个 generate_stru.py 子进程。
BATCH_ENGINE_FIELDS = (
    "n_candidates",
    "n_relax",
    "fmax",
    "relax_steps",
    "relax_optimizer",
    "mlip",
    "model",
    "device",
    "max_supercell_atoms",
    "min_formula_units",
    "host_wyckoff",
    "host_framework_element",
    "host_framework_cutoff",
    "substitution_sampler",
    "basestru_dir",
    "use_basestru",
    "allow_stoichiometry_approximation",
    "stoichiometry_tolerance",
    "n_samples",
    "min_distance",
    "interstitial_min_distances",
    "min_site_site_distance",
    "candidate_pool_size",
    "seed",
    "relax_cell",
    "screen_batch_size",
    "relax_natoms_per_batch",
    "relax_chunk_size",
    "relax_timeout",
)

# 批量模式的引擎默认值与单目标引擎略有不同：保留既有批量行为。
BATCH_ENGINE_DEFAULTS = {
    "host_framework_element": "P,Si,Ge,Sn,As,Sb",
    "substitution_sampler": "random",
    "max_supercell_atoms": 2000,
}

BATCH_ENGINE_HELP = {
    "n_candidates": "基准候选数；自适应预算会按阶段位置和超胞原子数缩放",
    "n_relax": "基准弛豫候选数；自适应预算会按阶段位置和超胞原子数缩放",
    "relax_steps": "基准弛豫步数；自适应预算只增不减",
    "mlip": (
        "MLIP 后端：mattersim / mace / chgnet / sevenn / grace / orb；"
        "none 只生成结构（不筛选、不弛豫）。MACE/Orb 会自动使用各自环境"
    ),
    "max_supercell_atoms": (
        "超胞原子数预算（最终超胞按整条替换路径一次扩胞）；"
        "小掺杂量还会自动提高到至少 1500"
    ),
    "min_formula_units": (
        "每个目标至少扩到这么多 f.u.（默认 0，不做额外放大）。"
        "体积倍数取整条替换路径所需最小倍数的整数倍，组成仍精确；"
        "增大该值可统一胞大小、提高能量可比性"
    ),
}

# 自适应阶段预算：小/早期阶段筛选更宽、弛豫更多；大/后期阶段弛豫更少但步数更多。
ADAPTIVE_ATOM_SMALL = 200
ADAPTIVE_ATOM_LARGE = 800
ADAPTIVE_N_RELAX_MIN = 3

# profile 中的内联任务列表；非 None 时可直接运行 --profile，无需 TSV。
# 每项为 {"formula": 目标化学式, "base": 母体化学式}。
PROFILE_TASKS: Optional[List[Dict[str, str]]] = None
PROFILE_PROPERTIES: Optional[Dict] = None

CATIONS = {
    "Li", "P", "As", "Sb", "Si", "Sn", "Ge", "Zr",
    "Al", "Fe", "In", "Y", "Zn", "Ca", "W",
}
ANIONS = {"S", "O", "Se", "Cl", "Br", "I", "F"}
# Framework cations require a framework/interstitial strategy, not Li sites.
FRAMEWORK_CATIONS = {"P", "As", "Sb", "Si", "Sn", "Ge", "Zr", "W"}

FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
SCREEN_RE = re.compile(
    r"^\[Screen\]\s+(\d+)/(\d+)\s+elapsed=([0-9.]+)\s+min\s+ETA=([0-9.]+)"
)
RELAX_SELECT_RE = re.compile(r"^\[Relax\]\s+筛选前\s+(\d+)\s+名候选")
RELAX_CAND_RE = re.compile(
    r"^\[Relax\]\s+candidate=(\d+)\s+converged=(\w+)\s+"
    r"steps=(\d+)\s+energy_per_atom=([-+0-9.eE]+)(?:\s+error=(.*))?"
)
RELAX_PROGRESS_RE = re.compile(
    r"^\[Relax\]\s+(\d+)/(\d+)\s+batch_seconds=([0-9.]+)"
)


# ---------------------------------------------------------------------------
# 化学式工具
# ---------------------------------------------------------------------------

def _expand_parentheses(match: re.Match) -> str:
    inner = match.group(1)
    multiplier = float(match.group(2) or 1.0)
    return "".join(
        f"{element}{float(number or 1.0) * multiplier:g}"
        for element, number in FORMULA_TOKEN.findall(inner)
    )


def parse_formula(formula: str) -> Dict[str, float]:
    """解析带小数下标和简单括号的化学式。"""
    text = str(formula).replace(" ", "")
    while "(" in text:
        expanded = re.sub(
            r"\(([^()]*)\)([0-9]*\.?[0-9]*)",
            _expand_parentheses,
            text,
        )
        if expanded == text:
            raise ValueError(f"无法解析化学式: {formula}")
        text = expanded

    counts: Dict[str, float] = defaultdict(float)
    for element, number in FORMULA_TOKEN.findall(text):
        counts[element] += float(number) if number else 1.0
    return dict(counts)


def format_formula(counts: Dict[str, float], digits: int = 8) -> str:
    parts: List[str] = []
    for element in sorted(counts, key=lambda item: (item != "Li", item)):
        amount = counts[element]
        if abs(amount) < 1e-9:
            continue
        if abs(amount - round(amount)) < 1e-6:
            text = str(int(round(amount)))
        else:
            text = f"{amount:.{digits}f}".rstrip("0").rstrip(".")
        parts.append(element if text == "1" else f"{element}{text}")
    return "".join(parts)


def formula_key(formula: str) -> Tuple[Tuple[str, float], ...]:
    counts = parse_formula(formula)
    return tuple(sorted((element, round(amount, 4)) for element, amount in counts.items()))


def normalize_formula_key(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(text)).lower()


def formula_lookup_key(text: str):
    """与元素顺序无关的匹配键；非化学式退回普通字符串规范化。"""
    text = str(text).strip()
    try:
        counts = parse_formula(text)
    except Exception:
        counts = {}
    if counts:
        return ("formula", formula_key(text))
    return ("text", normalize_formula_key(text))


def formula_dirname(formula: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.()+\-]+", "_", str(formula).strip())


def charge(counts: Dict[str, float], oxidation: Dict[str, int]) -> float:
    return sum(oxidation.get(element, 0.0) * amount for element, amount in counts.items())


def find_valence_model(*formulas: str) -> Optional[Dict[str, int]]:
    """Find one oxidation-state assignment shared by all formulas."""
    return find_neutral_valence_model(
        *(parse_formula(formula) for formula in formulas)
    )


def charge_balanced_li(counts: Dict[str, float], oxidation: Dict[str, int]) -> float:
    non_li_charge = sum(
        oxidation.get(element, 0.0) * amount
        for element, amount in counts.items()
        if element != "Li"
    )
    return -non_li_charge / oxidation["Li"]


def same_site_class(
    host: str,
    dopant: str,
    oxidation: Optional[Dict[str, int]] = None,
) -> bool:
    if oxidation:
        host_charge = oxidation.get(host, 0)
        dopant_charge = oxidation.get(dopant, 0)
        if host_charge and dopant_charge:
            return (host_charge > 0) == (dopant_charge > 0)
    return (host in CATIONS and dopant in CATIONS) or (
        host in ANIONS and dopant in ANIONS
    )


# ---------------------------------------------------------------------------
# 规划
# ---------------------------------------------------------------------------

@dataclass
class Stage:
    base_formula: str
    target_formula: str
    host: Optional[str] = None
    dopant: Optional[str] = None
    amount: float = 0.0
    stage_charge: float = 0.0
    base_only: bool = False
    kind: str = "substitute"
    element: Optional[str] = None
    site_policy: str = "auto"
    requested_target_formula: Optional[str] = None
    def operation_label(self) -> str:
        if self.base_only:
            return "base-only"
        if self.kind == "substitute":
            return f"{self.host}->{self.dopant} {self.amount:g}"
        return f"{self.kind}({self.element}) {self.amount:g}"

    def __getitem__(self, index):
        """Read-only compatibility with the historical five-item path tuple."""
        values = (
            self.host, self.dopant, self.amount,
            self.target_formula, self.stage_charge,
        )
        return values[index]


@dataclass
class Task:
    index: int
    task_id: str
    formula: str
    label: str
    parent: Optional[str] = None
    stages: List[Stage] = field(default_factory=list)
    status: str = "pending"
    error: str = ""
    stage_results: List[Dict] = field(default_factory=list)
    elapsed_s: float = 0.0
    candidate_count: int = 0
    screened_count: int = 0
    selected_for_relaxation: int = 0
    relaxed_count: int = 0
    converged_count: int = 0
    best_energy_per_atom_ev: Optional[float] = None
    best_converged: Optional[bool] = None
    output_dir: Optional[Path] = None
    supercell_multiplier: Optional[int] = None
    supercell_atoms: Optional[int] = None
    base_structure: Optional[str] = None
    structure: Optional[str] = None

    def stage_details(self) -> str:
        if not self.stages:
            return ""
        details = []
        for stage in self.stages:
            if stage.base_only:
                details.append("base-only")
            else:
                details.append(
                    f"{stage.operation_label()}"
                    f" ({stage.base_formula} -> {stage.target_formula})"
                )
        return "; ".join(details)


def plan_path(
    parent_counts: Dict[str, float],
    target_counts: Dict[str, float],
    oxidation: Dict[str, int],
    max_depth: int = 6,
) -> Optional[List[Stage]]:
    """Plan substitutions and non-Li defects with monotonic residuals.

    Li is compensation, not a defect edge: after each non-Li operation its
    amount is recalculated from the shared oxidation model. Intermediate
    formulas are neutral; completion requires the final Li residual to vanish.
    """
    tolerance = 1e-7
    elements = set(parent_counts) | set(target_counts)
    seen = set()

    def state_key(state: Dict[str, float]):
        return tuple(sorted((e, round(state.get(e, 0.0), 8)) for e in elements))

    def recurse(
        state: Dict[str, float],
        depth: int,
        path: List[Stage],
    ) -> Optional[List[Stage]]:
        if all(
            abs(state.get(e, 0.0) - target_counts.get(e, 0.0)) <= tolerance
            for e in elements
            if e != "Li"
        ):
            if abs(state.get("Li", 0.0) - target_counts.get("Li", 0.0)) <= 1e-3:
                return path
            return None
        if depth >= max_depth:
            return None

        hosts = sorted(
            e for e in elements
            if state.get(e, 0.0) > target_counts.get(e, 0.0) + tolerance
        )
        dopants = sorted(
            e for e in elements
            if state.get(e, 0.0) < target_counts.get(e, 0.0) - tolerance
        )
        moves = []
        for host in hosts:
            for dopant in dopants:
                if "Li" in (host, dopant):
                    other = dopant if host == "Li" else host
                    if other in FRAMEWORK_CATIONS:
                        continue
                if not same_site_class(host, dopant, oxidation):
                    continue
                amount = min(
                    state[host] - target_counts.get(host, 0.0),
                    target_counts.get(dopant, 0.0) - state.get(dopant, 0.0),
                )
                if amount > tolerance:
                    moves.append((0, -amount, host, dopant, amount))
        for host in hosts:
            if host == "Li":
                continue
            amount = state[host] - target_counts.get(host, 0.0)
            moves.append((1, -amount, host, None, amount))
        for dopant in dopants:
            if dopant == "Li":
                continue
            amount = target_counts[dopant] - state.get(dopant, 0.0)
            moves.append((2, -amount, None, dopant, amount))
        # Existing sublattices are preferred over generic interstitials.
        moves.sort(key=lambda item: (
            0 if item[0] == 0 and "Li" not in (item[2], item[3]) else item[0] + 1,
            item[1], item[2] or "", item[3] or "",
        ))

        for priority, _score, host, dopant, amount in moves:
            kind = ("substitute", "vacancy", "interstitial")[priority]
            element = host if kind == "vacancy" else dopant if kind == "interstitial" else None
            next_state = dict(state)
            if kind in {"substitute", "vacancy"}:
                next_state[host] = next_state.get(host, 0.0) - amount
            if kind in {"substitute", "interstitial"}:
                next_state[dopant] = next_state.get(dopant, 0.0) + amount
            next_li = charge_balanced_li(next_state, oxidation)
            if next_li < -tolerance:
                continue
            next_state["Li"] = max(0.0, next_li)
            key = state_key(next_state)
            if key in seen:
                continue
            seen.add(key)
            intermediate = format_formula(next_state)
            policy = (
                "anion-sublattice"
                if element in ANIONS or host in ANIONS
                else "host-sublattice"
            )
            if kind == "interstitial":
                policy = "geometry-void"
            stage = Stage(
                base_formula=format_formula(state),
                target_formula=intermediate,
                host=host if kind == "substitute" else None,
                dopant=dopant if kind == "substitute" else None,
                element=element,
                kind=kind,
                amount=amount,
                stage_charge=charge(next_state, oxidation),
                site_policy=policy,
            )
            result = recurse(next_state, depth + 1, path + [stage])
            if result is not None:
                return result
        return None

    return recurse(dict(parent_counts), 0, [])


def choose_dummy_pair(
    formula: str,
    oxidation: Optional[Dict[str, int]] = None,
) -> Optional[Tuple[str, str]]:
    counts = parse_formula(formula)
    host = next(
        (
            element
            for element in counts
            if element != "Li" and counts[element] > 1e-6
        ),
        None,
    )
    if host is None:
        return None
    pool = []
    if oxidation:
        host_charge = oxidation.get(host, 0)
        pool = [
            element
            for element, charge in oxidation.items()
            if element != "Li"
            and element != host
            and charge * host_charge > 0
        ]
    if not pool:
        pool = list(ANIONS if host in ANIONS else CATIONS)
    for dopant in sorted(pool):
        if dopant != "Li" and dopant != host and dopant not in counts:
            return host, dopant
    return None


def plan_supercell_multiplier(
    stages: Sequence[Stage],
    base_path: Path,
    max_atoms: int,
    min_formula_units: int = 0,
    allow_approximation: bool = True,
) -> Tuple[Optional[int], int, str]:
    """按整条替换路径一次算出需要的体积倍数 M（只在阶段 1 生效）。

    对每个阶段，用其目标式在当前基胞 f.u. 下的下标分母算最小体积倍数 m_i，
    取 lcm 得到 M。这样阶段 1 直接扩到 M、后续阶段固定 --scaling 1,1,1，
    不会出现「体积倍数按阶段相乘」或「小胞里凑不整」的问题。

    默认不做额外放大（min_formula_units=0）；设置该值时才把 M 乘一个
    整数因子，使超胞至少含 min_formula_units 个 f.u.。

    默认允许近似：如果精确整数化需要超过 max_atoms，就退到预算允许的
    最大倍数，并把每个中间阶段改成该胞中实际可达的整数组成。
    原始目标保留在 requested_target_formula 中用于报告与偏差校验。
    只有 allow_approximation=False 时才直接规划失败。

    返回 (M, 原子数, 错误信息)；近似路径同样返回实际采用的 M。
    """
    # 延迟导入：--list/--dry-run 只有存在本地 base 时才需要 pymatgen
    import generate_stru as engine
    from pymatgen.core import Structure

    structure = Structure.from_file(str(base_path))
    primitive = structure.get_primitive_structure()
    formula_units = engine.get_formula_units(primitive, stages[0].base_formula)
    base_total = sum(parse_formula(stages[0].base_formula).values())
    max_atom_ratio = max(
        sum(parse_formula(stage.target_formula).values()) / base_total
        for stage in stages
    )
    atoms_per_base_cell = max(
        len(primitive),
        1,
        math.ceil(len(primitive) * max_atom_ratio - 1e-9),
    )
    max_multiplier = max(1, max_atoms // atoms_per_base_cell)

    def actual_atoms(volume_multiplier):
        units = formula_units * volume_multiplier
        counts = [len(primitive) * volume_multiplier]
        for stage in stages:
            counts.append(sum(
                engine.round_count(amount * units, strict=False)
                for amount in parse_formula(stage.target_formula).values()
            ))
        return max(counts)

    multiplier = 1
    approximate = False
    for stage in stages:
        if stage.base_only:
            continue
        minimal, _denominators, exact = engine.required_volume_multiplier(
            stage.base_formula,
            stage.target_formula,
            formula_units,
            max_multiplier,
        )
        if minimal is None or not exact:
            if not allow_approximation:
                return None, len(primitive) * max_multiplier, (
                    f"规划期拒绝：阶段 {stage.base_formula} -> "
                    f"{stage.target_formula} 在原子预算 {max_atoms} 内"
                    "无法精确整数化；当前已禁用近似，请提高 "
                    "--max-supercell-atoms 或调整目标组成"
                )
            approximate = True
            multiplier = max_multiplier
            break
        multiplier = multiplier * minimal // math.gcd(multiplier, minimal)

    if not approximate:
        units = formula_units * multiplier
        if min_formula_units and units < min_formula_units:
            factor = -(-min_formula_units // units)
            multiplier *= factor

    # Rounding several element counts can cross the budget by a few atoms.
    while approximate and multiplier > 1 and actual_atoms(multiplier) > max_atoms:
        multiplier -= 1
    atoms = actual_atoms(multiplier)
    if atoms > max_atoms:
        return None, atoms, (
            f"规划期拒绝：需要体积倍数 {multiplier}"
            f"（≈{atoms} 原子，包含操作前基胞），超过原子预算 {max_atoms}；"
            "请提高 --max-supercell-atoms"
        )
    if approximate:
        # Downstream stages need the achieved rational composition, not the
        # unrounded nominal formula. Preserve the requested target separately.
        previous_formula = stages[0].base_formula
        units = formula_units * multiplier
        for stage in stages:
            requested = stage.target_formula
            achieved = {
                element: engine.round_count(amount * units, strict=False) / units
                for element, amount in parse_formula(requested).items()
            }
            stage.requested_target_formula = requested
            stage.base_formula = previous_formula
            stage.target_formula = format_formula(achieved, digits=12)
            previous_formula = stage.target_formula
    return multiplier, atoms, ""


def plan_task(
    task: Task,
    known_targets: set,
    max_atoms: int = 2000,
    min_formula_units: int = 0,
    allow_approximation: bool = True,
) -> Tuple[Optional[str], List[Stage], str]:
    """返回 (parent, stages, error)。"""
    target_counts = parse_formula(task.formula)
    try:
        parent_counts = parse_formula(task.label)
    except ValueError:
        return None, [], f"base 必须是合法化学式: {task.label}"
    unknown = sorted(
        element
        for element in set(parent_counts) | set(target_counts)
        if not _oxidation_candidates(element)
    )
    if unknown:
        return None, [], (
            f"base/target 含不支持的元素 {', '.join(unknown)}: {task.label}"
        )
    if find_valence_model(task.formula) is None:
        return None, [], (
            f"target 电荷不守恒: {task.formula}；"
            "在支持的氧化态组合下总电荷无法配平为 0"
        )
    parents = [task.label]

    best_score = None
    best_parent = None
    best_stages: List[Stage] = []
    reasons: List[str] = []

    for parent in parents:
        parent_counts = parse_formula(parent)
        oxidation = find_valence_model(parent, task.formula)
        if oxidation is None:
            reasons.append(f"{parent}: 价态模型无法同时平衡 parent/target")
            continue
        if abs(charge(target_counts, oxidation)) > CHARGE_TOLERANCE:
            reasons.append(f"{parent}: target 电荷不守恒")
            continue

        same_composition = all(
            abs(parent_counts.get(element, 0.0) - target_counts.get(element, 0.0)) < 1e-6
            for element in set(parent_counts) | set(target_counts)
        )
        if same_composition:
            allowed = find_task_base_path(task, parent) is not None
            if not allowed:
                allowed = formula_key(parent) in known_targets
            if not allowed:
                reasons.append(f"{parent}: target 与 parent 相同但无本地/CIF 来源")
                continue
            dummy = choose_dummy_pair(parent, oxidation)
            if dummy is None:
                reasons.append(f"{parent}: 无法为 base-only 任务选择占位取代元素")
                continue
            stage = Stage(
                base_formula=parent,
                target_formula=task.formula,
                host=dummy[0],
                dopant=dummy[1],
                amount=0.0,
                stage_charge=0.0,
                base_only=True,
            )
            local = 2 if find_task_base_path(task, parent) is not None else 0
            if local:
                # 本地已有 CIF 的 base 最理想。
                score = (0, -local, 0.0)
            else:
                # 目标之所以成为“自己的 parent”，只是因为它出现在另一行；
                # 优先使用真实的取代路径，但保留这个回退方案。
                score = (1.5, 0.0, 0.0)
            if best_score is None or score < best_score:
                best_score = score
                best_parent = parent
                best_stages = [stage]
            continue

        path = plan_path(parent_counts, target_counts, oxidation)
        if not path:
            reasons.append(
                f"{parent}: 找不到 host->dopant 取代路径；也未找到 "
                "substitute/vacancy/interstitial 路径"
                "（非 Li 增删无法达到目标，或中间 Li 为负）"
            )
            continue

        last_counts = parse_formula(path[-1].target_formula)
        if abs(last_counts.get("Li", 0.0) - target_counts.get("Li", 0.0)) > 1e-3:
            reasons.append(f"{parent}: 最终 Li 与 target 不一致")
            continue

        stages = path
        stages[-1].target_formula = task.formula

        local = 2 if find_task_base_path(task, parent) is not None else 0
        score = (
            len(stages),
            -local,
            sum(abs(stage.stage_charge) for stage in stages),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_parent = parent
            best_stages = stages

    if best_parent is None:
        return None, [], "; ".join(reasons) or "没有可用 parent"

    # 规划期就把最终超胞大小算出来：多阶段掺杂只在阶段 1 扩胞一次，后续阶段
    # 固定 1,1,1。超出原子预算的在这里直接拒绝，避免白跑阶段 1 之后才崩。
    if best_stages and not any(stage.base_only for stage in best_stages):
        base_path = find_task_base_path(task, best_parent)
        if base_path is not None:
            multiplier, atoms, error = plan_supercell_multiplier(
                best_stages,
                base_path,
                max_atoms,
                min_formula_units,
                allow_approximation,
            )
            if error:
                return best_parent, best_stages, error
            task.supercell_multiplier = multiplier
            task.supercell_atoms = atoms
    return best_parent, best_stages, ""


# ---------------------------------------------------------------------------
# 基体查找
# ---------------------------------------------------------------------------

def find_base_path(formula: str) -> Optional[Path]:
    key = formula_lookup_key(formula)
    name = formula_dirname(formula)
    search_dirs = [
        BASESTRU_DIR,
        PROJECT_ROOT / "output",
        PROJECT_ROOT / "output_local",
        OUTPUT_ROOT,
    ]
    for directory in search_dirs:
        if not directory.exists():
            continue
        direct = [
            directory / f"{formula}.cif",
            directory / name / "best_structure.cif",
        ]
        for path in direct:
            if path.is_file():
                return path
        for path in directory.glob("*.cif"):
            if formula_lookup_key(path.stem) == key:
                return path
        for path in directory.glob("*/best_structure.cif"):
            if formula_lookup_key(path.parent.name) == key:
                return path
        # basestru 允许按运行批次分子目录保存，递归查找后才进入 output
        if directory == BASESTRU_DIR:
            for path in BASESTRU_DIR.rglob("*.cif"):
                if formula_lookup_key(path.stem) == key:
                    return path

    stages_root = OUTPUT_ROOT / "_stages"
    if stages_root.exists():
        for path in stages_root.glob("*/*/best_structure.cif"):
            stage_name = re.sub(r"^\d+_", "", path.parent.name)
            if formula_lookup_key(stage_name) == key:
                return path
def find_task_base_path(task: Task, formula: Optional[str] = None) -> Optional[Path]:
    """Resolve the explicit parent CIF before searching local/MP sources."""
    base_formula = formula or task.label
    if task.base_structure and formula_key(base_formula) == formula_key(task.label):
        path = Path(task.base_structure).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"显式 base_structure 不存在: {path} (task={task.task_id})"
            )
        return path
    return find_base_path(base_formula)


# ---------------------------------------------------------------------------
# 日志 / 进度
# ---------------------------------------------------------------------------

class RunLogger:
    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_dir = self.log_path.parent / f"{self.log_path.stem}_raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.log_path, "a", encoding="utf-8", buffering=1)

    def log(self, message: str = "") -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def write_progress(path: Path, tasks: Sequence[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    fields = [
        "task_index",
        "id",
        "formula",
        "base",
        "parent",
        "stages",
        "supercell_atoms",
        "status",
        "candidate_count",
        "screened_count",
        "selected_for_relaxation",
        "relaxed_count",
        "converged_count",
        "best_energy_per_atom_ev",
        "best_converged",
        "output_dir",
        "error",
        "elapsed_s",
    ]
    existing = {}
    if path.is_file():
        try:
            with open(path, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    text = (row.get("formula") or row.get("id") or "").strip()
                    if not text:
                        continue
                    key = formula_lookup_key(text)
                    if row.get("status") == "done_resumed":
                        row["status"] = "done"
                    elif row.get("status") == "skipped_resumed":
                        row["status"] = "skipped"
                    existing[key] = row
        except (OSError, csv.Error):
            existing = {}

    for task in tasks:
        task_key = formula_lookup_key(task.formula)
        # 被 --resume 跳过的任务已有完整行；保留历史计数，不要用空默认值覆盖。
        if (
            task.status in {"done_resumed", "skipped_resumed"}
            and task_key in existing
        ):
            existing[task_key]["id"] = task.task_id
            continue
        existing[task_key] = {
            "task_index": task.index,
            "id": task.task_id,
            "formula": task.formula,
            "base": task.label,
            "parent": task.parent or "",
            "stages": len(task.stages),
            "supercell_atoms": (
                "" if task.supercell_atoms is None else task.supercell_atoms
            ),
            "status": task.status,
            "candidate_count": task.candidate_count,
            "screened_count": task.screened_count,
            "selected_for_relaxation": task.selected_for_relaxation,
            "relaxed_count": task.relaxed_count,
            "converged_count": task.converged_count,
            "best_energy_per_atom_ev": (
                "" if task.best_energy_per_atom_ev is None
                else f"{task.best_energy_per_atom_ev:.6f}"
            ),
            "best_converged": (
                "" if task.best_converged is None else task.best_converged
            ),
            "output_dir": (
                "" if task.output_dir is None else str(task.output_dir)
            ),
            "error": task.error,
            "elapsed_s": f"{task.elapsed_s:.1f}",
        }

    rows = sorted(
        existing.values(),
        key=lambda row: (
            int(row.get("task_index") or 0)
            if str(row.get("task_index") or "0").isdigit()
            else 0,
            row.get("id", ""),
        ),
    )
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_plan(path: Path, tasks: Sequence[Task]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "task_index",
        "id",
        "formula",
        "base",
        "parent",
        "stages",
        "supercell_atoms",
        "stage_details",
        "status",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for task in tasks:
            writer.writerow(
                {
                    "task_index": task.index,
                    "id": task.task_id,
                    "formula": task.formula,
                    "base": task.label,
                    "parent": task.parent or "",
                    "stages": len(task.stages),
                    "supercell_atoms": (
                        "" if task.supercell_atoms is None
                        else task.supercell_atoms
                    ),
                    "stage_details": task.stage_details(),
                    "status": task.status,
                    "error": task.error,
                }
            )


# ---------------------------------------------------------------------------
# 子进程
# ---------------------------------------------------------------------------

def _lerp(start: float, end: float, fraction: float) -> float:
    return start + (end - start) * fraction


def _round_budget(value: float, step: int, minimum: int) -> int:
    return max(minimum, int(round(value / step)) * step)


def adaptive_stage_budget(
    task: Task,
    stage_index: int,
    args: argparse.Namespace,
) -> Dict[str, int]:
    """返回每个阶段的 n_candidates / n_relax / relax_steps。

    每个目标的胞只扩一次，因此各阶段原子数大致相同。小胞和早期阶段更便宜，
    因此筛选更宽、弛豫更多；大胞和后期阶段弛豫更少但步数更多。

    自适应默认关闭；开启后显式传入这三个设置中的任意一个，会关闭该项的自适应；
    --no-adaptive-budget 会关闭全部三项。
    """
    budget = {
        "n_candidates": max(1, args.n_candidates),
        "n_relax": max(1, args.n_relax),
        "relax_steps": max(1, args.relax_steps),
    }
    if not getattr(args, "adaptive_budget", False):
        return budget

    atoms = task.supercell_atoms
    if atoms:
        size = min(
            1.0,
            max(
                0.0,
                (atoms - ADAPTIVE_ATOM_SMALL)
                / max(ADAPTIVE_ATOM_LARGE - ADAPTIVE_ATOM_SMALL, 1),
            ),
        )
    else:
        size = 0.5

    total_stages = max(len(task.stages), 1)
    stage_fraction = (
        stage_index / (total_stages - 1) if total_stages > 1 else 0.0
    )
    complexity = 0.75 * stage_fraction + 0.25 * size

    # 宽度和弛豫数使用独立的阶段/尺寸因子，因此大胞即使处于 stage 1
    # 也会压低早期阶段的弛豫倍数。
    if getattr(args, "adaptive_candidates", True):
        stage_factor = _lerp(1.5, 0.75, stage_fraction)
        size_factor = _lerp(1.0, 0.8, size)
        budget["n_candidates"] = _round_budget(
            args.n_candidates * stage_factor * size_factor,
            10,
            10,
        )
    if getattr(args, "adaptive_n_relax", True):
        stage_factor = _lerp(2.0, 0.5, stage_fraction)
        size_factor = _lerp(1.0, 0.45, size)
        budget["n_relax"] = max(
            ADAPTIVE_N_RELAX_MIN,
            int(round(args.n_relax * stage_factor * size_factor)),
        )
        budget["n_relax"] = min(budget["n_relax"], budget["n_candidates"])
    if getattr(args, "adaptive_relax_steps", True):
        # 后期/大胞使用更多步数，但不会少于基础值。
        budget["relax_steps"] = max(
            args.relax_steps,
            _round_budget(
                _lerp(args.relax_steps, 1.5 * args.relax_steps, complexity),
                100,
                1,
            ),
        )
    return budget


def build_command(
    task: Task,
    stage: Stage,
    stage_index: int,
    output_dir: Path,
    base_path: Optional[Path],
    args: argparse.Namespace,
    budget: Dict[str, int],
) -> List[str]:
    base_only = bool(stage.base_only)
    n_candidates = 1 if base_only else budget["n_candidates"]
    n_relax = 1 if base_only else budget["n_relax"]

    command = [
        resolve_mlip_python(args.mlip, default=sys.executable),
        str(GENERATE),
        "--base-formula",
        stage.base_formula,
        "--target-formula",
        stage.target_formula,
        "--compensating-element",
        "Li",
        "--operation-kind",
        stage.kind,
        "--site-policy",
        stage.site_policy,
        "--output",
        str(output_dir),
        "--n-candidates",
        str(n_candidates),
        "--n-relax",
        str(n_relax),
        "--fmax",
        str(args.fmax),
        "--relax-steps",
        str(budget["relax_steps"]),
        "--relax-optimizer",
        args.relax_optimizer,
        "--mlip",
        args.mlip,
        "--device",
        args.device,
    ]
    if base_path is not None:
        command += ["--base-structure", str(base_path)]

    if stage.kind == "substitute":
        command += ["--host", stage.host, "--dopant", stage.dopant]
    else:
        command += ["--operation-element", stage.element]
    if stage.requested_target_formula:
        command += [
            "--requested-target-formula", stage.requested_target_formula
        ]

    model = getattr(args, "model", None)
    if model in (None, "default"):
        model = os.environ.get("MLIP_MODEL") or os.environ.get("MATTERSIM_MODEL")
    if model and str(model).lower() != "default":
        command += ["--model", str(model)]
    if (
        stage_index == 0
        and not base_only
        and task.supercell_multiplier
        and task.supercell_multiplier > 1
    ):
        # 整条替换路径需要的体积倍数，只在阶段 1 扩胞一次
        command += ["--supercell-multiplier", str(task.supercell_multiplier)]
    if stage_index > 0:
        # 保持父结构同一胞大小：generate_stru 默认会先约化到 primitive，
        # 只给 1,1,1 会让胞退回 primitive，阶段 2 的分数取代又凑不整。
        command += ["--scaling", "1,1,1", "--keep-cell"]
    site_filter = args.host_site_filter
    if site_filter is None and not base_only:
        if stage.host == "S" and stage.dopant in {"O", "Se", "Cl", "Br", "I", "F"}:
            site_filter = args.s_halogen_filter
        else:
            site_filter = "all"
    if not base_only and site_filter != "all":
        command += ["--host-site-filter", site_filter]
    if not base_only and stage.amount < 0.05:
        engine_max_atoms = max(args.max_supercell_atoms, 1500)
    else:
        engine_max_atoms = args.max_supercell_atoms

    if args.host_wyckoff:
        command += ["--host-wyckoff", str(args.host_wyckoff)]
    command += [
        "--host-framework-element", str(args.host_framework_element),
        "--host-framework-cutoff", str(args.host_framework_cutoff),
        "--max-supercell-atoms", str(engine_max_atoms),
        "--substitution-sampler", str(args.substitution_sampler),
        "--stoichiometry-tolerance", str(args.stoichiometry_tolerance),
        "--n-samples", str(args.n_samples),
        "--min-distance", str(args.min_distance),
        "--interstitial-min-distances", str(args.interstitial_min_distances),
        "--min-site-site-distance", str(args.min_site_site_distance),
        "--candidate-pool-size", str(args.candidate_pool_size),
        "--seed", str(args.seed),
        "--screen-batch-size", str(args.screen_batch_size),
        "--relax-natoms-per-batch", str(args.relax_natoms_per_batch),
        "--relax-chunk-size", str(args.relax_chunk_size),
        "--relax-timeout", str(args.relax_timeout),
    ]
    if args.basestru_dir:
        command += ["--basestru-dir", str(args.basestru_dir)]
    if not args.use_basestru:
        command += ["--no-use-basestru"]
    command += [
        "--allow-stoichiometry-approximation"
        if args.allow_stoichiometry_approximation
        else "--no-allow-stoichiometry-approximation"
    ]
    if not args.relax_cell:
        command += ["--no-relax-cell"]
    return command


def parse_child_line(line: str, logger: RunLogger) -> None:
    line = line.rstrip("\n")
    if line.startswith("[BaseStru]"):
        logger.log(f"  base: {line}")
        return
    if line.startswith("[Candidates]"):
        logger.log(f"  gen: {line}")
        return
    if line.startswith("[Stoichiometry]"):
        logger.log(f"  stoich: {line}")
        return
    if line.startswith("[Substitution]"):
        logger.log(f"  sub: {line}")
        return

    match = SCREEN_RE.match(line)
    if match:
        logger.log(
            f"  screen: {match.group(1)}/{match.group(2)} "
            f"elapsed={match.group(3)} min ETA={match.group(4)} min"
        )
        return

    match = RELAX_SELECT_RE.match(line)
    if match:
        logger.log(f"  relax select: 前 {match.group(1)} 名候选")
        return

    match = RELAX_CAND_RE.match(line)
    if match:
        error = (match.group(5) or "").strip()
        suffix = f" error={error}" if error else ""
        logger.log(
            f"  relax candidate={match.group(1)} "
            f"converged={match.group(2)} steps={match.group(3)} "
            f"E/atom={match.group(4)}{suffix}"
        )
        return

    match = RELAX_PROGRESS_RE.match(line)
    if match:
        logger.log(
            f"  relax progress: {match.group(1)}/{match.group(2)} "
            f"(batch {match.group(3)} s)"
        )
        return

    if any(token in line for token in ("Traceback", "Error", "错误", "失败", "⚠")):
        logger.log(f"  !! {line}")


def read_json(path: Path) -> Dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def strip_json_comments(text: str) -> str:
    """去掉 JSONC 的 // 和 /* */ 注释，忽略字符串内部的斜杠。"""
    result = []
    index = 0
    in_string = False
    escaped = False
    length = len(text)
    while index < length:
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue

        if char == "/" and index + 1 < length:
            next_char = text[index + 1]
            if next_char == "/":
                index += 2
                while index < length and text[index] not in "\r\n":
                    index += 1
                continue
            if next_char == "*":
                index += 2
                while index + 1 < length and not (
                    text[index] == "*" and text[index + 1] == "/"
                ):
                    index += 1
                index = min(index + 2, length)
                result.append(" ")
                continue

        result.append(char)
        index += 1
    return "".join(result)


def run_base_only_stage(
    task: Task,
    stage: Stage,
    output_dir: Path,
    base_path: Optional[Path],
    logger: RunLogger,
) -> Dict:
    """base-only 任务直接发布已有基体结构。

    generate_stru.py 无法表达“零取代”，传 amount=0 会失败。base CIF
    本身已经是目标组成，因此直接复制到任务输出目录，并写入后续流程
    所需的结果汇总。
    """
    if base_path is None:
        raise RuntimeError(f"base-only 任务缺少 base 结构: {stage.base_formula}")
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_path, output_dir / "base_input.cif")
    shutil.copy2(base_path, output_dir / "best_structure.cif")
    summary = {
        "base_only": True,
        "base_formula": stage.base_formula,
        "base_structure": str(base_path),
        "candidate_count": 1,
        "screened_count": 0,
        "selected_for_relaxation": 0,
        "relaxed_count": 0,
        "converged_count": 0,
        "best_energy_per_atom_ev": None,
        "best_converged": None,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    logger.log(f"  base-only: copied {base_path} -> {output_dir / 'best_structure.cif'}")
    return summary


def task_output_dir(task: Task) -> Path:
    return OUTPUT_ROOT / formula_dirname(task.formula)


def stage_output_dir(task: Task, stage_index: int) -> Path:
    if stage_index == len(task.stages) - 1:
        return task_output_dir(task)
    return (
        OUTPUT_ROOT
        / "_stages"
        / task.task_id
        / f"{stage_index + 1:02d}_{formula_dirname(task.stages[stage_index].target_formula)}"
    )


def run_task(task: Task, args: argparse.Namespace, logger: RunLogger) -> None:
    task.output_dir = task_output_dir(task)
    task.status = "running"
    started = time.time()
    previous_best: Optional[Path] = None

    try:
        # 规划期没算出体积倍数时（父体是本次运行才生成的链式任务），
        # 在跑阶段 1 之前补算；超预算直接失败，不浪费任何计算。
        if (
            task.supercell_multiplier is None
            and task.stages
            and not task.stages[0].base_only
        ):
            base0 = find_task_base_path(task, task.stages[0].base_formula)
            if base0 is not None:
                multiplier, atoms, error = plan_supercell_multiplier(
                    task.stages,
                    base0,
                    args.max_supercell_atoms,
                    args.min_formula_units,
                    args.allow_stoichiometry_approximation,
                )
                if error:
                    raise RuntimeError(error)
                task.supercell_multiplier = multiplier
                task.supercell_atoms = atoms
                if multiplier is None:
                    logger.log(
                        f"  supercell: auto（精确整数化超出预算，"
                        f"引擎将按预算做有理逼近，原子数上限≈{atoms}）"
                    )
                else:
                    logger.log(
                        f"  supercell: 按整条替换路径一次扩胞 ×{multiplier}"
                        f"（≈{atoms} 原子）"
                    )

        stage_jobs: List[Dict] = []
        for stage_index, stage in enumerate(task.stages):
            output_dir = stage_output_dir(task, stage_index)
            if stage_index == 0:
                base_path = find_task_base_path(task, stage.base_formula)
            else:
                base_path = previous_best
            if base_path is None and args.no_mp:
                raise RuntimeError(
                    f"找不到本地 base 结构 {stage.base_formula}，且指定了 --no-mp"
                )
            if base_path is None:
                logger.log(
                    f"  base {stage.base_formula} 本地不存在，将回退 Materials Project"
                )

            if stage.base_only:
                run_base_only_stage(
                    task, stage, output_dir, base_path, logger
                )
                if stage_index < len(task.stages) - 1:
                    previous_best = output_dir / "best_structure.cif"
                continue

            budget = adaptive_stage_budget(task, stage_index, args)
            command = build_command(
                task, stage, stage_index, output_dir, base_path, args, budget
            )
            logger.log(
                f"  stage {stage_index + 1}/{len(task.stages)}: "
                f"{stage.operation_label()} "
                f"base={stage.base_formula} -> target={stage.target_formula}"
            )
            logger.log(
                f"  budget: atoms≈{task.supercell_atoms or '?'} "
                f"n_candidates={budget['n_candidates']} "
                f"n_relax={budget['n_relax']} "
                f"relax_steps={budget['relax_steps']}"
                + ("" if getattr(args, "adaptive_budget", False) else " (fixed)")
            )
            logger.log(f"  output: {output_dir}")
            logger.log(f"  command: {' '.join(command)}")
            stage_jobs.append(
                {
                    "stage_index": stage_index,
                    "output_dir": str(output_dir),
                    "argv": command[2:],
                }
            )
            if stage_index < len(task.stages) - 1:
                previous_best = output_dir / "best_structure.cif"

        if stage_jobs:
            plan_dir = OUTPUT_ROOT / "_task_plans"
            plan_dir.mkdir(parents=True, exist_ok=True)
            plan_path = plan_dir / f"{task.task_id}.json"
            plan_path.write_text(
                json.dumps({"stages": stage_jobs}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            raw_path = logger.raw_dir / f"{task.task_id}_task.log"
            worker_python = resolve_mlip_python(
                args.mlip, default=sys.executable
            )
            worker_command = [
                worker_python,
                str(SCRIPT_DIR / "task_worker.py"),
                "--plan",
                str(plan_path),
            ]
            logger.log(f"  worker: {' '.join(worker_command)}")
            worker_started = time.time()
            with open(raw_path, "w", encoding="utf-8") as raw:
                process = subprocess.Popen(
                    worker_command,
                    cwd=str(SCRIPT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    raw.write(line)
                    raw.flush()
                    parse_child_line(line, logger)
                returncode = process.wait()
                if process.stdout is not None:
                    process.stdout.close()
            if returncode != 0:
                raise RuntimeError(
                    f"task_worker.py 退出码 {returncode}，原始输出见 {raw_path}"
                )
            logger.log(
                f"  worker done in {time.time() - worker_started:.1f}s"
            )

        task.stage_results = []
        for stage_index, stage in enumerate(task.stages):
            summary_path = stage_output_dir(task, stage_index) / "summary.json"
            if not summary_path.is_file():
                raise RuntimeError(f"没有生成 summary.json: {summary_path}")
            task.stage_results.append(read_json(summary_path))

        final = task.stage_results[-1] if task.stage_results else {}
        task.candidate_count = int(final.get("candidate_count", 0))
        task.screened_count = int(final.get("screened_count", 0))
        task.selected_for_relaxation = int(final.get("selected_for_relaxation", 0))
        task.relaxed_count = int(final.get("relaxed_count", 0))
        task.converged_count = int(final.get("converged_count", 0))
        task.best_energy_per_atom_ev = final.get("best_energy_per_atom_ev")
        task.best_converged = final.get("best_converged")
        task.status = "base_done" if any(stage.base_only for stage in task.stages) else "done"
        task.elapsed_s = time.time() - started
        logger.log(
            f"  TASK DONE {task.task_id} {task.formula}: "
            f"candidates={task.candidate_count} screened={task.screened_count} "
            f"relaxed={task.relaxed_count} converged={task.converged_count} "
            f"best_E/atom={task.best_energy_per_atom_ev} "
            f"output={task.output_dir}"
        )
        if task.relaxed_count and task.converged_count == 0:
            logger.log(f"  WARNING {task.task_id}: 任务完成，但没有收敛结构")
    except Exception as exc:
        task.status = "failed"
        task.error = str(exc)
        task.elapsed_s = time.time() - started
        try:
            fail_dir = task_output_dir(task)
            fail_dir.mkdir(parents=True, exist_ok=True)
            (fail_dir / "error.txt").write_text(
                "\n".join(
                    [
                        f"task: {task.task_id}",
                        f"formula: {task.formula}",
                        f"base: {task.label}",
                        "status: failed",
                        f"reason: {exc}",
                        f"log: {OUTPUT_ROOT / 'run.log'}",
                        "",
                        "traceback:",
                        traceback.format_exc().rstrip(),
                        "",
                    ]
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        logger.log(f"  TASK FAILED {task.task_id}: {exc}")
        logger.log("  traceback:")
        for line in traceback.format_exc().rstrip().splitlines():
            logger.log(f"    {line}")


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def resolve_profile_path(raw: str) -> Path:
    """解析 profile 路径：绝对路径原样使用，否则依次查项目根目录和脚本目录。"""
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path.resolve()
    for base in (PROJECT_ROOT, SCRIPT_DIR):
        candidate = base / path
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def resolve_csv_path(raw: str) -> Path:
    """解析 CSV 路径：绝对路径原样使用，否则优先相对脚本目录。"""
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path.resolve()
    for base in (PROJECT_ROOT, SCRIPT_DIR):
        candidate = base / path
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def apply_profile(parser: argparse.ArgumentParser, path: Path) -> None:
    """读取 JSON profile：模块配置 + 本项目的 CLI 默认值。

    profile 替代了以前“每个项目写一个包装 .py”的做法。
    路径相对本脚本解析。
    """
    global DEFAULT_CSV, OUTPUT_ROOT
    global PROFILE_TASKS, PROFILE_PROPERTIES

    raw_text = Path(path).read_text(encoding="utf-8")
    data = json.loads(strip_json_comments(raw_text))
    if "bases" in data:
        raise ValueError(
            "顶层 bases/base 性质批处理已移除；target 请使用 tasks，"
            "已有 CIF 请用 run_property.py --structure"
        )
    defaults_block = data.get("defaults") or {}
    if "parent_library" in data:
        raise ValueError(
            "parent_library 已移除；请把 base 写成具体母体化学式"
        )
    if "known_bases" in data:
        raise ValueError(
            "known_bases 已移除；base 请写具体母体化学式"
        )
    if "relax" in data or "relax" in defaults_block:
        raise ValueError(
            'relax 已移除；只生成结构请设置 "mlip": "none"'
        )

    if "csv" in data or "csv" in defaults_block:
        raise ValueError('csv 已改名为 input；请使用 "input": "..."')
    if data.get("input"):
        DEFAULT_CSV = (PROJECT_ROOT / data["input"]).resolve()
    if data.get("output_root"):
        OUTPUT_ROOT = (PROJECT_ROOT / data["output_root"]).resolve()
    profile_properties_only = bool(data.get("properties_only", False))
    cli_properties_only = "--properties-only" in sys.argv
    if "tasks" in data:
        PROFILE_TASKS = (
            None if data["tasks"] is None
            else normalize_profile_tasks(
                data["tasks"],
                require_base=not (profile_properties_only or cli_properties_only),
            )
        )
    PROFILE_PROPERTIES = data.get("properties")
    if "properties_only" in data:
        parser.set_defaults(properties_only=profile_properties_only)
    if "require_local_base" in data:
        raise ValueError(
            "require_local_base 已移除；base 请使用本地 CIF 或同批次任务"
        )

    defaults = {
        "csv": str(DEFAULT_CSV),
        "output_root": str(OUTPUT_ROOT),
    }
    for key in (
        "n_candidates",
        "n_relax",
        "fmax",
        "relax_steps",
        "adaptive_budget",
        "host_site_filter",
        "s_halogen_filter",
        "relax_optimizer",
        "mlip",
        "model",
        "device",
        "max_supercell_atoms",
        "min_formula_units",
        "no_mp",
        "label",
        "log",
        *BATCH_ENGINE_FIELDS,
    ):
        if key in data:
            defaults[key] = data[key]
        elif key in defaults_block:
            defaults[key] = defaults_block[key]
    parser.set_defaults(**defaults)


def collect_tasks(
    csv_path: Path,
    args: argparse.Namespace,
    use_profile_tasks: bool = False,
) -> List[Task]:
    """读取行，应用 label / --only / --limit 过滤并去重。

    profile 提供内联 tasks 且未显式给出 --csv 时，直接使用内联任务。
    """
    if use_profile_tasks and PROFILE_TASKS is not None:
        tasks = load_profile_tasks(PROFILE_TASKS)
    else:
        tasks = load_tasks(csv_path, use_recommended=args.use_recommended)
    if args.label:
        wanted = {label.strip() for label in args.label}
        tasks = [task for task in tasks if task.label.strip() in wanted]
    tasks = filter_tasks(tasks, args.only, args.limit)
    return dedupe_tasks_by_formula(tasks, keep_duplicates=args.keep_duplicates)


def default_basestru_tag(root: Path) -> str:
    """按输出目录生成 basestru 子目录名，例如 output/LPSC-exp/mattersim-1M。"""
    try:
        relative = root.resolve().relative_to((PROJECT_ROOT / "output").resolve())
        tag = "_".join(relative.parts)
    except ValueError:
        tag = root.name
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_") or "run"


def structure_matches_formula(cif_path: Path, formula: str) -> bool:
    """检查 CIF 的实际组成是否与目标化学式严格一致（元素比例 1:1）。"""
    try:
        from pymatgen.core import Structure

        structure = Structure.from_file(str(cif_path))
        target = parse_formula(formula)
    except Exception:
        return False

    actual = structure.composition.get_el_amt_dict()
    if set(actual) != set(target):
        return False
    target_total = sum(target.values())
    actual_total = sum(actual.values())
    if target_total <= 0 or actual_total <= 0:
        return False
    return all(
        abs(actual.get(element, 0.0) / actual_total - amount / target_total) <= 1e-4
        for element, amount in target.items()
    )


def collect_exact_bases(root: Path, tag: str) -> int:
    """把组成与目标化学式精确一致的任务复制到 basestru/<tag>/<formula>.cif。

    不要求弛豫收敛，只要求 best_structure.cif 的实际元素比例与任务目标
    完全一致；近似组成的结构不会进入 basestru。
    """
    progress = root / "progress.csv"
    if not progress.is_file():
        return 0

    dest_dir = BASESTRU_DIR / tag
    copied = 0
    with open(progress, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            formula = (row.get("formula") or row.get("id") or "").strip()
            status = (row.get("status") or "").strip()
            if not formula or status not in {"done", "done_resumed", "base_done"}:
                continue
            if status in {"done", "done_resumed"}:
                try:
                    if int(float(row.get("relaxed_count") or 0)) <= 0:
                        continue
                except ValueError:
                    continue

            output_text = (row.get("output_dir") or "").strip()
            output_dir = (
                Path(output_text)
                if output_text
                else root / formula_dirname(formula)
            )
            if not output_dir.is_dir():
                output_dir = root / formula_dirname(formula)
            cif = output_dir / "best_structure.cif"
            if not cif.is_file():
                continue
            if not structure_matches_formula(cif, formula):
                print(
                    f"[basestru] skip {cif}: composition != {formula}"
                )
                continue

            dest = dest_dir / f"{formula_dirname(formula)}.cif"
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cif, dest)
            copied += 1
            print(f"[basestru] {cif} -> {dest}")
    return copied


def sync_bases() -> int:
    """把组成精确匹配的任务 best_structure.cif 按批次复制到 basestru/。"""
    roots = [
        PROJECT_ROOT / "output" / "output",
        PROJECT_ROOT / "output_local",
        PROJECT_ROOT / "output" / "experiment",
        OUTPUT_ROOT,
    ]
    total = 0
    for root in roots:
        if not root.is_dir():
            continue
        tag = default_basestru_tag(root)
        copied = collect_exact_bases(root, tag)
        if copied:
            print(f"[basestru] {root} -> {BASESTRU_DIR / tag}: {copied} file(s)")
        total += copied
    print(f"[basestru] collected {total} exact base structure(s)")
    return 0


def check_bases(tasks: Sequence[Task], args: argparse.Namespace) -> int:
    """报告仍缺失的基体结构（沿依赖关系追踪）。"""
    known_targets = {formula_key(task.formula) for task in tasks}
    by_formula = {}
    for task in tasks:
        by_formula.setdefault(formula_key(task.formula), task)

    missing: Dict[str, List[str]] = {}
    errors: List[str] = []
    checked = set()

    def resolve(task: Task, stack: frozenset) -> None:
        key = formula_key(task.formula)
        if key in checked or task.status.startswith("skipped"):
            return
        checked.add(key)
        try:
            _parent, stages, _error = plan_task(
                task,
                known_targets,
                args.max_supercell_atoms,
                args.min_formula_units,
                args.allow_stoichiometry_approximation,
            )
            if not stages:
                return
            base = stages[0].base_formula
            if find_task_base_path(task, base) is not None:
                return
        except (OSError, ValueError) as exc:
            errors.append(f"{task.task_id}: {exc}")
            return
        dependency = by_formula.get(formula_key(base))
        if (
            dependency is not None
            and dependency is not task
            and dependency.formula not in stack
        ):
            resolve(dependency, stack | {task.formula})
            return
        missing.setdefault(base, []).append(task.task_id)

    for task in tasks:
        resolve(task, frozenset())

    if not missing and not errors:
        print(f"all bases ready ({len(tasks)} tasks)")
        return 0

    print(f"missing {len(missing)} base structure(s):")
    for formula, task_ids in sorted(missing.items()):
        print(f"  {formula:30s} <- {', '.join(task_ids)}")
    for error in errors:
        print(f"  {error}")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按化学式清单批量生成结构（可多阶段取代）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help=(
            "本次要跑的组分清单（TSV，必填列：化学式 / base；"
            "可选列：推荐化学式；旧的 ID 列会被忽略）。"
            "相对路径先按脚本目录解析。若与 profile 的 input 不同且未指定 "
            "--output-root，会自动使用 output/<csv 文件名>/（日志在其中 run.log）"
        ),
    )
    parser.add_argument(
        "--output-root",
        default=str(OUTPUT_ROOT),
        help="最终结构输出根目录",
    )
    parser.add_argument("--log", default=None, help="实时日志文件路径")
    parser.add_argument(
        "--adaptive-budget",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "按阶段位置和超胞原子数自动调整 n_candidates / n_relax / "
            "relax_steps：小胞、前段筛选更宽、弛豫更多；大胞、后段减少 "
            "n_relax 并增加 relax_steps。默认关闭，使用固定预算"
        ),
    )
    parser.add_argument(
        "--host-site-filter",
        default=None,
        choices=["all", "free-anion", "free-anion-prefer"],
        help="覆盖所有阶段的位点筛选；默认按阶段自动决定",
    )
    parser.add_argument(
        "--s-halogen-filter",
        default=S_HALOGEN_FILTER,
        choices=["all", "free-anion", "free-anion-prefer"],
        help="S→卤素阶段的默认位点筛选；旧 LPSC 续算可用 free-anion",
    )
    add_engine_arguments(
        parser,
        defaults=BATCH_ENGINE_DEFAULTS,
        fields=BATCH_ENGINE_FIELDS,
        help_overrides=BATCH_ENGINE_HELP,
    )
    parser.add_argument(
        "--profile",
        default=None,
        help=(
            "JSON profile（支持 // 和 /* */ 注释）: input / tasks / output_root / "
            "label / defaults. "
            "input 为 TSV 清单路径；tasks 为内联任务列表（每项含 formula/base），"
            "提供后可省略 TSV。显式 --csv 优先。"
            "profiles/default.json 是包含全部可调字段的完整模板"
        ),
    )
    parser.add_argument(
        "--label",
        nargs="+",
        default=None,
        help="Only run rows whose base formula is one of these (e.g. Li6PS5Cl)",
    )
    parser.add_argument(
        "--sync-bases",
        action="store_true",
        help="Collect exact-composition best_structure.cif into basestru/<run>/ and exit",
    )
    parser.add_argument(
        "--no-collect-bases",
        action="store_true",
        help="Do not copy exact-composition best_structure.cif into basestru/<run>/ after a run",
    )
    parser.add_argument(
        "--ec-window",
        action="store_true",
        help=(
            "结构生成结束后，对每个 best_structure.cif 计算电化学稳定窗口 "
            "(V vs Li/Li+)，结果写回各目标目录并汇总为 ec_window_summary.csv"
        ),
    )
    parser.add_argument(
        "--ec-window-tolerance",
        type=float,
        default=0.05,
        help="电化学窗口稳定容差 (eV/atom)",
    )
    parser.add_argument(
        "--thermo",
        action="store_true",
        help="计算形成能与相稳定性（MP 凸包），结果写回各目标目录",
    )
    parser.add_argument(
        "--thermo-tolerance",
        type=float,
        default=0.05,
        help="相稳定性判稳容差 (eV/atom)",
    )
    parser.add_argument(
        "--property-mlip",
        default="chgnet",
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="所有性质计算共用的 MLIP（弛豫 + 能量/力），与结构生成的 --mlip 独立",
    )
    parser.add_argument(
        "--gas-stability",
        "--water-stability",
        dest="gas_stability",
        action="store_true",
        help=(
            "结构生成结束后，对每个 best_structure.cif 计算 O2/CO2/H2O 气氛稳定性，"
            "结果写回各目标目录并汇总为 gas_stability_summary.csv"
        ),
    )
    parser.add_argument(
        "--gas-stability-temperature",
        "--water-stability-temperature",
        dest="gas_stability_temperature",
        type=float,
        default=300.0,
        help="气氛稳定性计算温度 (K)",
    )
    parser.add_argument(
        "--gas-stability-gases",
        "--water-stability-gases",
        dest="gas_stability_gases",
        nargs="+",
        default=["O2", "CO2", "H2O"],
        choices=["O2", "CO2", "H2O"],
        help="气氛稳定性计算包含的气体",
    )
    parser.add_argument(
        "--elastic",
        action="store_true",
        help=(
            "结构生成结束后，用 MLIP 计算每个 best_structure.cif 的弹性常数/"
            "杨氏模量，结果写回各目标目录并汇总为 elastic_summary.csv"
        ),
    )
    parser.add_argument(
        "--elastic-strain",
        type=float,
        default=0.005,
        help="弹性常数有限差分应变幅度",
    )
    parser.add_argument(
        "--property-no-relax",
        action="store_true",
        help="性质计算直接使用输入结构，不做 MLIP 弛豫",
    )
    parser.add_argument(
        "--msd",
        action="store_true",
        help=(
            "结构生成结束后，用 MLIP 跑 NVT MD 计算 MSD/自扩散系数，"
            "结果写回各目标目录并汇总为 msd_summary.csv"
        ),
    )
    parser.add_argument(
        "--msd-temperature",
        type=float,
        default=600.0,
        help="MSD 的 MD 温度 (K)",
    )
    parser.add_argument(
        "--msd-steps",
        type=int,
        default=50000,
        help="MSD 生产采样步数（1 fs/步，默认 50 ps）",
    )
    parser.add_argument(
        "--msd-species",
        nargs="+",
        default=None,
        help="MSD 跟踪元素；默认优先 Li，否则全部元素",
    )
    parser.add_argument(
        "--msd-equil-steps",
        type=int,
        default=2000,
        help="MSD 平衡步数",
    )
    parser.add_argument(
        "--msd-sample-interval",
        type=int,
        default=10,
        help="MSD 每隔多少步记录一次",
    )
    parser.add_argument(
        "--msd-ensemble",
        default="nvt",
        choices=["nvt", "npt", "nve"],
        help="MSD 系综",
    )
    parser.add_argument(
        "--msd-pressure-gpa",
        type=float,
        default=0.0,
        help="NPT 压力 (GPa)",
    )
    parser.add_argument(
        "--msd-charge",
        type=float,
        default=1.0,
        help="载流子电荷数",
    )
    parser.add_argument(
        "--msd-carrier-fraction",
        type=float,
        default=1.0,
        help="参与导电的载流子比例",
    )
    parser.add_argument(
        "--property-config",
        default=None,
        help="前端性质选择 JSON；包含 targets/conditions 两段",
    )
    parser.add_argument(
        "--properties-only",
        action="store_true",
        help="跳过结构生成，只对已有目标结构计算所选性质",
    )
    parser.add_argument(
        "--properties",
        nargs="+",
        default=None,
        choices=["ec", "o2", "co2", "h2o", "youngs", "msd"],
        help="目标结构的性质选择（CLI 快捷方式，等价于 property-config.targets）",
    )
    parser.add_argument(
        "--check-bases",
        action="store_true",
        help="Report base structures that are still missing and exit",
    )
    parser.add_argument(
        "--no-mp",
        action="store_true",
        help="禁止回退 Materials Project；本地没有 base CIF 时跳过任务",
    )
    parser.add_argument(
        "--allow-mp",
        action="store_true",
        help="覆盖 profile 里的 no_mp（允许回退 Materials Project）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只规划并打印/写出 plan.csv，不调用 generate_stru.py",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="只列出任务和规划，不运行",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="跳过有效完成结构，以及指纹匹配且结果有效的已完成性质；补算其余任务",
    )
    parser.add_argument(
        "--retry-skipped",
        action="store_true",
        help="配合 --resume 重试之前跳过的任务",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="只运行指定化学式",
    )
    parser.add_argument("--limit", type=int, default=None, help="只运行前 N 个任务")
    parser.add_argument(
        "--use-recommended",
        action="store_true",
        help="如果存在推荐化学式列且非空，优先使用推荐化学式",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="兼容旧参数；化学式是唯一追踪键，重复化学式会报错",
    )
    return parser


def load_tasks(path: Path, use_recommended: bool = False) -> List[Task]:
    tasks: List[Task] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"空文件: {path}")
        # 处理 "base" 表头可能带有的前导空格。
        field_map = {name.strip(): name for name in reader.fieldnames}
        formula_field = field_map.get("化学式")
        base_field = field_map.get("base")
        recommended_field = field_map.get("推荐化学式")
        if not formula_field or not base_field:
            raise ValueError(
                f"缺少 化学式/base 列: {reader.fieldnames}"
            )

        for index, row in enumerate(reader, start=1):
            formula = (row.get(formula_field) or "").strip()
            label = (row.get(base_field) or "").strip()
            if not formula and not label:
                continue
            if not formula:
                raise ValueError(f"第 {index} 行缺少 化学式")
            if not label:
                raise ValueError(f"第 {index} 行缺少 base")

            if use_recommended and recommended_field:
                recommended = (row.get(recommended_field) or "").strip()
                if recommended:
                    formula = recommended
            tasks.append(
                Task(
                    index=index,
                    task_id=formula,
                    formula=formula,
                    label=label,
                )
            )
    return tasks


def normalize_profile_tasks(
    raw: object, require_base: bool = True
) -> List[Dict[str, str]]:
    """校验 profile 内联任务列表，返回统一的 task 结构。"""
    if not isinstance(raw, list):
        raise ValueError("profile 的 tasks 必须是列表")
    result: List[Dict[str, str]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"tasks 第 {index} 项必须是对象")
        formula = str(item.get("formula") or "").strip()
        base = str(item.get("base") or item.get("label") or "").strip()
        if not formula:
            raise ValueError(f"tasks 第 {index} 项缺少 formula")
        if not base:
            if require_base:
                raise ValueError(f"tasks 第 {index} 项缺少 base")
            base = formula
        result.append(
            {
                "formula": formula,
                "base": base,
                "base_structure": str(
                    item.get("base_structure") or ""
                ).strip(),
                "structure": str(item.get("structure") or "").strip(),
            }
        )
    return result


def load_profile_tasks(tasks_data: Sequence[Dict[str, str]]) -> List[Task]:
    return [
        Task(
            index=index,
            task_id=item["formula"],
            formula=item["formula"],
            label=item["base"],
            base_structure=item.get("base_structure") or None,
            structure=item.get("structure") or None,
        )
        for index, item in enumerate(tasks_data, start=1)
    ]


def filter_tasks(
    tasks: Sequence[Task],
    only: Optional[Sequence[str]],
    limit: Optional[int],
) -> List[Task]:
    selected = list(tasks)
    if only:
        wanted = {item.lower() for item in only}
        selected = [
            task
            for task in selected
            if task.task_id.lower() in wanted or task.formula.lower() in wanted
        ]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


def dedupe_tasks_by_formula(
    tasks: Sequence[Task], keep_duplicates: bool = False
) -> List[Task]:
    """每个化学式只保留第一个任务。

    化学式现在是任务、日志和 progress.csv 的唯一追踪键，因此重复化学式
    无法再靠 ID 区分。默认直接丢弃重复行；显式要求保留时给出明确错误。
    """
    seen: Dict[Tuple[Tuple[str, float], ...], Task] = {}
    unique: List[Task] = []
    duplicates: List[Task] = []
    for task in tasks:
        key = formula_key(task.formula)
        if key in seen:
            duplicates.append(task)
            continue
        seen[key] = task
        unique.append(task)
    if duplicates and keep_duplicates:
        formulas = ", ".join(task.formula for task in duplicates)
        raise ValueError(
            "化学式是唯一追踪键，不能保留重复化学式: "
            f"{formulas}；请合并重复行或去掉 --keep-duplicates"
        )
    return unique


def order_tasks(tasks: Sequence[Task]) -> List[Task]:
    """尽可能先运行 target 是其他任务 parent 的任务。"""
    by_formula = {}
    for task in tasks:
        by_formula.setdefault(formula_key(task.formula), task)
    by_id = {task.task_id: task for task in tasks}
    dependencies: Dict[str, List[str]] = {task.task_id: [] for task in tasks}
    for task in tasks:
        if not task.parent:
            continue
        parent_task = by_formula.get(formula_key(task.parent))
        if parent_task is not None and parent_task is not task:
            dependencies[task.task_id].append(parent_task.task_id)

    ordered: List[Task] = []
    visited = set()
    visiting = set()

    def visit(task: Task) -> None:
        if task.task_id in visited:
            return
        if task.task_id in visiting:
            return
        visiting.add(task.task_id)
        for dependency_id in dependencies[task.task_id]:
            visit(by_id[dependency_id])
        visiting.remove(task.task_id)
        visited.add(task.task_id)
        ordered.append(task)

    for task in tasks:
        visit(task)
    return ordered


def apply_previous_progress(
    tasks: Sequence[Task],
    progress_path: Path,
    retry_skipped: bool,
) -> None:
    if not progress_path.is_file():
        return
    with open(progress_path, newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            text = (row.get("formula") or row.get("id") or "").strip()
            if text:
                rows[formula_lookup_key(text)] = row
    for task in tasks:
        previous = rows.get(formula_lookup_key(task.formula))
        if not previous:
            continue
        status = previous.get("status", "")
        if status in {"done", "base_done"} and task.output_dir and task.output_dir.exists():
            task.status = "done_resumed"
        elif status == "skipped" and not retry_skipped:
            task.status = "skipped_resumed"
            task.error = previous.get("error", "")


_PROPERTY_GAS_ORDER = ("O2", "CO2", "H2O")


def _cfg_truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _cfg_mapping(value) -> Dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple, set)):
        return {str(item): True for item in value}
    return {}


def _cfg_enabled(mapping: Dict, *names: str) -> bool:
    for name in names:
        for key in (name, name.lower(), name.upper()):
            if key in mapping:
                return _cfg_truthy(mapping[key])
    return False


def _cfg_gases(mapping: Dict) -> List[str]:
    gases = []
    listed = mapping.get("gases") or mapping.get("gas") or []
    if isinstance(listed, str):
        listed = [listed]

    gas_block = mapping.get("gas_stability")
    if isinstance(gas_block, dict):
        listed = list(listed) + [
            gas for gas in _PROPERTY_GAS_ORDER
            if _cfg_truthy(gas_block.get(gas))
        ]
    elif isinstance(gas_block, (list, tuple, set, str)):
        listed = list(listed) + (
            [gas_block] if isinstance(gas_block, str) else list(gas_block)
        )
    elif _cfg_truthy(gas_block):
        listed = list(listed) + list(_PROPERTY_GAS_ORDER)

    for gas in listed:
        gas = str(gas).upper()
        if gas in _PROPERTY_GAS_ORDER and gas not in gases:
            gases.append(gas)
    for gas in _PROPERTY_GAS_ORDER:
        if _cfg_enabled(mapping, gas, f"{gas}_stability") and gas not in gases:
            gases.append(gas)
    return [gas for gas in _PROPERTY_GAS_ORDER if gas in gases]


def apply_property_config(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config_override: Optional[Dict] = None,
) -> Dict:
    config: Dict = dict(config_override or {})
    if args.property_config:
        path = Path(args.property_config).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            parser.error(f"property config 不存在: {path}")
        try:
            file_config = json.loads(path.read_text(encoding="utf-8"))
            config = {**config, **file_config}
        except Exception as exc:
            parser.error(f"读取 property config 失败: {exc}")

    targets = _cfg_mapping(config.get("targets"))
    conditions = config.get("conditions") or {}
    if "bases" in config:
        parser.error(
            "properties.bases/base 性质批处理已移除；请删除该配置，"
            "已有 CIF 请用 run_property.py --structure"
        )
    if "base_energy_source" in conditions:
        parser.error("conditions.base_energy_source 已随 base 性质批处理移除")
    if "properties_only" in config:
        args.properties_only = bool(config["properties_only"])

    for name in args.properties or []:
        targets[name] = True

    gases = _cfg_gases(targets)
    if gases:
        args.gas_stability = True
        gases_given = any(
            token == "--gas-stability-gases"
            or token.startswith("--gas-stability-gases=")
            or token == "--water-stability-gases"
            or token.startswith("--water-stability-gases=")
            for token in sys.argv[1:]
        )
        current = (
            {str(gas).upper() for gas in (args.gas_stability_gases or [])}
            if gases_given
            else set()
        )
        args.gas_stability_gases = [
            gas for gas in _PROPERTY_GAS_ORDER if gas in current or gas in gases
        ]
    if _cfg_enabled(
        targets, "mechanical_properties", "youngs_modulus", "elastic", "youngs"
    ):
        args.elastic = True
    if _cfg_enabled(
        targets, "ionic_conductivity", "conductivity", "msd", "diffusion"
    ):
        args.msd = True
    if _cfg_enabled(
        targets,
        "thermodynamic_stability", "thermo", "phase_stability",
        "formation_energy", "convex_hull",
    ):
        args.thermo = True
    if _cfg_enabled(
        targets, "electrochemical_window", "ec_window", "ec"
    ):
        args.ec_window = True

    if "gas_temperature" in conditions:
        args.gas_stability_temperature = float(conditions["gas_temperature"])
    if "gas_pressures" in conditions:
        args.gas_stability_pressures = {
            str(gas).upper(): float(value)
            for gas, value in dict(conditions["gas_pressures"]).items()
        }
    retired = [
        key for key in ("gas_energy_source", "thermo_energy_source", "plots")
        if key in conditions
    ]
    if retired:
        print(
            f"[property-config] 忽略已移除的条件 {retired}："
            "目标相能量统一由性质 MLIP 重算，图表默认生成"
        )
    mlips = {
        str(conditions[key])
        for key in ("property_mlip", "elastic_mlip", "msd_mlip")
        if key in conditions
    }
    if len(mlips) > 1:
        parser.error(f"所有性质共用一个 MLIP，conditions 中给出了多个: {sorted(mlips)}")
    if mlips:
        args.property_mlip = mlips.pop()
    if "property_no_relax" in conditions:
        args.property_no_relax = bool(conditions["property_no_relax"])
    if "elastic_strain" in conditions:
        args.elastic_strain = float(conditions["elastic_strain"])
    if "msd_temperature" in conditions:
        args.msd_temperature = float(conditions["msd_temperature"])
    if "msd_steps" in conditions:
        args.msd_steps = int(conditions["msd_steps"])
    if "msd_species" in conditions:
        args.msd_species = [str(item) for item in conditions["msd_species"]]
    if "msd_equil_steps" in conditions:
        args.msd_equil_steps = int(conditions["msd_equil_steps"])
    if "msd_sample_interval" in conditions:
        args.msd_sample_interval = int(conditions["msd_sample_interval"])
    if "msd_ensemble" in conditions:
        args.msd_ensemble = str(conditions["msd_ensemble"])
    if "msd_pressure_gpa" in conditions:
        args.msd_pressure_gpa = float(conditions["msd_pressure_gpa"])
    if "msd_charge" in conditions:
        args.msd_charge = float(conditions["msd_charge"])
    if "msd_carrier_fraction" in conditions:
        args.msd_carrier_fraction = float(conditions["msd_carrier_fraction"])

    if args.properties_only and not (
        args.gas_stability or args.elastic or args.msd or args.ec_window
        or args.thermo
    ):
        parser.error("--properties-only 至少需要选择一项目标性质")

    args.property_conditions = conditions
    return config


def _selected_property_names(args: argparse.Namespace) -> List[str]:
    enabled = {
        "gas_stability": bool(args.gas_stability),
        "ec_window": bool(args.ec_window),
        "thermo_stability": bool(args.thermo),
        "elastic": bool(args.elastic),
        "msd": bool(args.msd),
    }
    order = ("gas_stability", "ec_window", "thermo_stability", "elastic", "msd")
    return [name for name in order if enabled[name]]


def _property_arguments(
    property_name: str, args: argparse.Namespace
) -> List[str]:
    command = [
        "--mlip", str(args.property_mlip),
        "--device", str(args.device),
    ]
    if args.property_no_relax:
        command.append("--no-relax")
    if property_name == "gas_stability":
        command += ["--temperature", str(args.gas_stability_temperature)]
        for gas, value in sorted(
            (getattr(args, "gas_stability_pressures", None) or {}).items()
        ):
            command += ["--pressure", f"{gas}={value}"]
        return command
    if property_name == "ec_window":
        return command + ["--tolerance", str(args.ec_window_tolerance)]
    if property_name == "thermo_stability":
        return command + ["--tolerance", str(args.thermo_tolerance)]
    if property_name == "elastic":
        return command + ["--strain", str(args.elastic_strain)]
    if property_name == "msd":
        command += [
            "--temperature", str(args.msd_temperature),
            "--steps", str(args.msd_steps),
            "--equil-steps", str(args.msd_equil_steps),
            "--sample-interval", str(args.msd_sample_interval),
            "--ensemble", str(args.msd_ensemble),
            "--pressure-gpa", str(args.msd_pressure_gpa),
            "--charge", str(args.msd_charge),
            "--carrier-fraction", str(args.msd_carrier_fraction),
        ]
        if args.msd_species:
            command += ["--species", *[str(item) for item in args.msd_species]]
        return command
    raise ValueError(f"unknown property: {property_name}")


def _new_property_job(
    root: Path,
    formula: str,
    property_name: str,
    structure: Path,
    args: argparse.Namespace,
) -> Tuple[PropertyJob, bool]:
    output_dir = root / "property" / formula_dirname(formula) / property_name
    requested_gases = (
        list(args.gas_stability_gases)
        if property_name == "gas_stability"
        else []
    )
    job = PropertyJob(
        formula=formula,
        property=property_name,
        structure=structure,
        output_dir=output_dir,
        arguments=_property_arguments(property_name, args),
        requested_gases=requested_gases,
    )
    return job, bool(args.resume and job_is_done(job))


RESULT_LOG_TAIL_LINES = 200
GENERATION_DONE = {"done", "base_done", "done_resumed", "property_ready"}


def _relative(path: Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def _log_tail(path: Path, lines: int = RESULT_LOG_TAIL_LINES) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(text[-lines:])


def build_run_result(
    root: Path, tasks: Sequence[Task], log_path: Path, raw_dir: Path
) -> Dict:
    """Collect per-target structure + property results into one backend-facing dict.

    Paths are relative to ``root``; failed targets carry no structure fields.
    """
    root = Path(root)
    property_names = _selected_property_names_from_disk(root)
    entries = []
    for task in tasks:
        out_dir = Path(task.output_dir or task_output_dir(task))
        cif = out_dir / "best_structure.cif"
        summary = read_property_json(out_dir / "summary.json")
        ok = task.status in GENERATION_DONE and cif.is_file()
        raw_log = raw_dir / f"{task.task_id}_task.log"
        entry: Dict = {
            "target_formula": task.formula,
            "base_formula": summary.get("base_formula") or task.label,
            "status": "ok" if ok else "error",
            "error": "" if ok else (task.error or task.status),
            "log": _relative(raw_log, root) if raw_log.is_file() else None,
        }
        if ok:
            entry.update(
                {
                    "best_structure_cif": _relative(cif, root),
                    "energy_eV": summary.get("best_energy_ev"),
                    "converged": summary.get("best_converged"),
                    "num_atoms": summary.get("num_atoms"),
                }
            )
        properties = {}
        for name in property_names:
            prop_dir = root / "property" / formula_dirname(task.formula) / name
            status = read_property_json(prop_dir / "status.json")
            if not status:
                continue
            payload = read_property_json(prop_dir / f"{name}.json")
            properties[name] = {
                "status": "ok" if status.get("status") == "done" else "error",
                "error": status.get("error") or payload.get("error") or "",
                "result_json": _relative(prop_dir / f"{name}.json", root),
                "log": _relative(prop_dir / "run.log", root),
                "result": payload.get("result") if status.get("status") == "done" else None,
            }
        if properties:
            entry["properties"] = properties
        entries.append(entry)

    failed = any(
        e["status"] != "ok"
        or any(p["status"] != "ok" for p in (e.get("properties") or {}).values())
        for e in entries
    )
    return {
        "status": "error" if failed else "ok",
        "result": {
            "output_root": str(root.resolve()),
            "run_log": _relative(log_path, root),
            "run_log_tail": _log_tail(log_path),
            "tasks": entries,
        },
    }


def _selected_property_names_from_disk(root: Path) -> List[str]:
    order = ("gas_stability", "ec_window", "thermo_stability", "elastic", "msd")
    present = {path.parent.name for path in (Path(root) / "property").glob("*/*/status.json")}
    return [name for name in order if name in present]


def write_run_result(root: Path, tasks: Sequence[Task], log_path: Path, raw_dir: Path) -> Dict:
    payload = build_run_result(root, tasks, log_path, raw_dir)
    write_property_json_atomic(Path(root) / "result.json", payload)
    return payload


def _record_blocked_property(job: PropertyJob, message: str) -> None:
    job.output_dir.mkdir(parents=True, exist_ok=True)
    job.log_path.write_text(message + "\n", encoding="utf-8")
    write_job_status(job, "failed", error=message, return_code=1)


def run_property_tasks(
    root: Path, tasks: List[Task], args: argparse.Namespace, logger: RunLogger
) -> Dict[str, int]:
    stats = {"total": 0, "done": 0, "failed": 0, "skipped": 0}
    target_properties = _selected_property_names(args)
    if not target_properties:
        return stats

    jobs: List[PropertyJob] = []
    if target_properties:
        for task in tasks:
            output_dir = task.output_dir or task_output_dir(task)
            structure = output_dir / "best_structure.cif"
            for property_name in target_properties:
                stats["total"] += 1
                job, skipped = _new_property_job(
                    root, task.formula, property_name, structure, args
                )
                if structure.is_file() and task.status in {
                    "done", "base_done", "done_resumed", "property_ready"
                }:
                    if skipped:
                        stats["done"] += 1
                        stats["skipped"] += 1
                    else:
                        jobs.append(job)
                else:
                    message = task.error or "structure generation/preparation did not produce best_structure.cif"
                    _record_blocked_property(job, message)
                    stats["failed"] += 1

    run_root = root / "property" / "_runs"
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    for property_name in ("gas_stability", "ec_window", "thermo_stability", "elastic", "msd"):
        group = [job for job in jobs if job.property == property_name]
        if not group:
            continue
        logger.log(f"[property] {property_name}: scheduling {len(group)} job(s)")
        for job in group:
            write_job_status(job, "pending")
        mlip = str(args.property_mlip)
        plan = {
            "property": property_name,
            "mlip": mlip,
            "arguments": group[0].arguments,
            "jobs": [job.to_dict() for job in group],
        }
        plan_path = run_root / f"{run_id}-{property_name}.json"
        worker_log = run_root / f"{run_id}-{property_name}.log"
        write_property_json_atomic(plan_path, plan)
        interpreter = resolve_mlip_python(mlip, default=sys.executable)
        command = [
            interpreter,
            str(PROPERTY_DIR / "property_worker.py"),
            "--plan", str(plan_path),
        ]
        try:
            with worker_log.open("w", encoding="utf-8") as handle:
                process = subprocess.run(
                    command,
                    cwd=str(PROJECT_ROOT),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            return_code = process.returncode
        except Exception as exc:
            return_code = 1
            worker_log.write_text(
                f"worker launch failed: {type(exc).__name__}: {exc}\n",
                encoding="utf-8",
            )
        for job in group:
            status = read_property_json(job.status_path)
            if status.get("status") == "done" and job_is_done(job):
                stats["done"] += 1
                logger.log(f"[property] DONE {job.formula}/{property_name}")
                continue
            if status.get("status") != "failed":
                message = f"property worker exited {return_code} before completing this job; see {worker_log}"
                _record_blocked_property(job, message)
            else:
                message = status.get("error") or f"property worker exited {return_code}"
            stats["failed"] += 1
            logger.log(
                f"[property] FAILED {job.formula}/{property_name}: {message}"
            )
        logger.log(f"[property] {property_name}: worker exit={return_code}")

    try:
        job_count, material_count = write_property_indexes(root / "property")
        logger.log(
            f"[property-summary] jobs={job_count} materials={material_count} "
            f"path={root / 'property'}"
        )
    except Exception as exc:
        logger.log(f"[property-summary] 失败: {type(exc).__name__}: {exc}")
    return stats


def run_property_only_tasks(
    root: Path, tasks: List[Task], args: argparse.Namespace, logger: RunLogger
) -> None:
    """Prepare target directories for property-only jobs.

    Resolution order: explicit structure -> local generated result -> MP.
    """
    if not tasks:
        logger.log("[property-only] 没有任务")
        return
    api_key = resolve_property_api_key()
    roots: List[Path] = []
    for candidate in (root, PROJECT_ROOT / "output", SCRIPT_DIR / "output"):
        if candidate not in roots:
            roots.append(candidate)

    for task in tasks:
        out_dir = root / formula_dirname(task.formula)
        out_dir.mkdir(parents=True, exist_ok=True)
        source = ""
        summary: Dict = {}
        structure_path: Optional[Path] = None

        raw_structure = task.structure or task.base_structure
        if raw_structure:
            path = Path(raw_structure).expanduser()
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            path = path.resolve()
            if path.is_file():
                structure_path = path
                source = "explicit"
                sibling = path.parent / "summary.json"
                if sibling.is_file():
                    summary = read_json(sibling)
            else:
                task.status = "failed"
                task.error = f"结构不存在: {path}"
                task.output_dir = out_dir
                logger.log(f"[property-only] {task.formula}: {task.error}")
                continue
        else:
            local = find_local_structure(task.formula, roots)
            if local is not None:
                structure_path = Path(local["structure"])
                summary = dict(local.get("summary") or {})
                source = "local"
            elif api_key and not args.no_mp:
                try:
                    mp = mp_lookup_structure(task.formula, api_key, out_dir)
                except Exception as exc:
                    logger.log(
                        f"[property-only] {task.formula}: MP 查询失败 "
                        f"{type(exc).__name__}: {exc}"
                    )
                    mp = None
                if mp is not None:
                    structure_path = Path(mp["structure"])
                    source = "mp"
                    summary = {"mp_id": mp.get("mp_id")}

        if structure_path is None:
            task.status = "failed"
            task.error = "找不到结构（CIF / 本地生成 / MP 均无）"
            task.output_dir = out_dir
            logger.log(f"[property-only] {task.formula}: {task.error}")
            continue

        dest = out_dir / "best_structure.cif"
        if structure_path.resolve() != dest.resolve():
            shutil.copy2(structure_path, dest)
        target_formula = summary.get("target_formula") or task.formula
        summary.update(
            {
                "target_formula": target_formula,
                "property_only": True,
                "explicit_structure": source == "explicit",
                "structure_source": source,
                "best_structure_file": str(dest),
            }
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        task.output_dir = out_dir
        task.status = "property_ready"
        logger.log(
            f"[property-only] {task.formula} <- {source}: {structure_path}"
        )


def main() -> int:
    raw_args = sys.argv[1:]

    def flag_given(name: str) -> bool:
        return any(
            token == name or token.startswith(name + "=") for token in raw_args
        )

    csv_given = flag_given("--csv")
    output_given = flag_given("--output-root")
    log_given = flag_given("--log")

    parser = build_parser()
    pre, _ = parser.parse_known_args()
    if pre.profile:
        try:
            apply_profile(parser, resolve_profile_path(pre.profile))
        except Exception as exc:
            print(f"读取 profile 失败: {exc}", file=sys.stderr)
            return 2

    default_csv = resolve_csv_path(str(parser.get_default("csv")))
    args = parser.parse_args()
    apply_property_config(args, parser, PROFILE_PROPERTIES)
    try:
        if args.model and str(args.model).lower() != "default":
            validate_model_choice(args.model)
        validate_model_for_mlip(args.mlip, args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.allow_mp:
        args.no_mp = False

    # 显式 CLI 值优先于该设置的自适应策略。
    adaptive = bool(args.adaptive_budget)
    args.adaptive_budget = adaptive
    args.adaptive_candidates = adaptive and not flag_given("--n-candidates")
    args.adaptive_n_relax = adaptive and not flag_given("--n-relax")
    args.adaptive_relax_steps = adaptive and not flag_given("--relax-steps")

    csv_path = resolve_csv_path(args.csv)

    # 用 --csv 指定了另一份清单、又没给输出根时，按清单名单独开一个运行目录，
    # 避免不同清单的 progress.csv / 结果互相覆盖。
    global OUTPUT_ROOT
    if csv_given and not output_given and csv_path != default_csv:
        args.output_root = str(PROJECT_ROOT / "output" / csv_path.stem)
        print(
            f"[run] csv={csv_path} -> output root {args.output_root}"
            + ("" if log_given else ", log <output root>/run.log")
        )

    if args.sync_bases:
        return sync_bases()
    if args.check_bases:
        return check_bases(
            collect_tasks(csv_path, args, use_profile_tasks=not csv_given),
            args,
        )

    output_root = Path(args.output_root).expanduser().resolve()
    OUTPUT_ROOT = output_root
    # A stale result.json would look like a finished run if this one crashes.
    (OUTPUT_ROOT / "result.json").unlink(missing_ok=True)

    tasks = collect_tasks(csv_path, args, use_profile_tasks=not csv_given)
    using_profile_tasks = not csv_given and PROFILE_TASKS is not None
    if not tasks:
        print("没有匹配的任务", file=sys.stderr)
        return 2

    known_targets = {formula_key(task.formula) for task in tasks}
    for task in tasks:
        if task.status == "skipped" and task.error.startswith("重复化学式"):
            task.output_dir = task_output_dir(task)
            continue
        try:
            parent, stages, error = plan_task(
                task,
                known_targets,
                args.max_supercell_atoms,
                args.min_formula_units,
                args.allow_stoichiometry_approximation,
            )
        except (OSError, ValueError) as exc:
            parent, stages, error = None, [], str(exc)
        task.parent = parent
        task.stages = stages
        task.output_dir = task_output_dir(task)
        if stages and not error:
            task.status = "planned"
        else:
            task.status = "skipped"
            task.error = error

    tasks = order_tasks(tasks)

    if args.log:
        log_path = Path(args.log).expanduser()
        if not log_path.is_absolute():
            log_path = (PROJECT_ROOT / log_path).resolve()
    else:
        # 日志直接放在本次输出目录里：output/<name>/run.log
        log_path = Path(OUTPUT_ROOT) / "run.log"
    logger = RunLogger(log_path)

    planned = sum(1 for task in tasks if task.stages)
    skipped = len(tasks) - planned
    logger.log("=" * 78)
    logger.log("Batch structure generation")
    if using_profile_tasks:
        logger.log("tasks:       profile inline")
    else:
        logger.log(f"csv:         {csv_path}")
    logger.log(f"tasks:       {len(tasks)} (planned={planned}, skipped={skipped})")
    logger.log(f"output root: {OUTPUT_ROOT}")
    logger.log(
        "settings:    "
        f"n_candidates={args.n_candidates} n_relax={args.n_relax} "
        f"fmax={args.fmax} relax_steps={args.relax_steps} "
        f"optimizer={args.relax_optimizer} mlip={args.mlip} device={args.device} "
        f"adaptive_budget={'on' if args.adaptive_budget else 'off'}"
    )
    logger.log(f"log:         {log_path}")
    logger.log("=" * 78)

    if args.dry_run or args.list:
        for position, task in enumerate(tasks, start=1):
            if task.stages:
                logger.log(
                    f"[{position:03d}/{len(tasks)}] {task.task_id} {task.formula} "
                    f"base={task.label} parent={task.parent} "
                    f"stages={len(task.stages)} :: {task.stage_details()}"
                )
            else:
                logger.log(
                    f"[{position:03d}/{len(tasks)}] {task.task_id} {task.formula} "
                    f"base={task.label} SKIPPED: {task.error}"
                )
        plan_path = OUTPUT_ROOT / "plan.csv"
        write_plan(plan_path, tasks)
        logger.log(f"plan written to {plan_path}")
        logger.close()
        return 0

    progress_path = OUTPUT_ROOT / "progress.csv"
    if args.resume:
        apply_previous_progress(tasks, progress_path, args.retry_skipped)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_progress(progress_path, tasks)

    if args.properties_only:
        logger.log("[properties-only] 跳过结构生成，只计算所选性质")
        run_property_only_tasks(OUTPUT_ROOT, tasks, args, logger)
        write_progress(progress_path, tasks)
    generation_tasks = [] if args.properties_only else list(enumerate(tasks, start=1))
    for position, task in generation_tasks:
        if task.status in {"done_resumed", "skipped_resumed"}:
            logger.log(
                f"[{position:03d}/{len(tasks)}] {task.task_id} "
                f"{task.formula} -> {task.status}"
            )
            continue
        if not task.stages:
            logger.log(
                f"[{position:03d}/{len(tasks)}] {task.task_id} "
                f"{task.formula} -> SKIPPED: {task.error}"
            )
            write_progress(progress_path, tasks)
            continue

        logger.log("")
        logger.log(
            f"[{position:03d}/{len(tasks)}] {task.task_id} {task.formula} "
            f"base={task.label} parent={task.parent} stages={len(task.stages)}"
        )
        logger.log(f"  plan: {task.stage_details()}")
        run_task(task, args, logger)
        write_progress(progress_path, tasks)

    done = sum(1 for task in tasks if task.status in {"done", "base_done", "done_resumed"})
    failed = sum(1 for task in tasks if task.status == "failed")
    no_convergence = sum(
        1
        for task in tasks
        if task.status in {"done", "base_done", "done_resumed"}
        and task.relaxed_count > 0
        and task.converged_count == 0
    )
    logger.log("")
    logger.log("=" * 78)
    logger.log("RUN SUMMARY")
    logger.log(
        f"total={len(tasks)} done={done} failed={failed} "
        f"skipped={sum(1 for task in tasks if task.status.startswith('skipped'))} "
        f"done_without_convergence={no_convergence}"
    )
    logger.log(f"progress: {progress_path}")
    logger.log(f"log:      {log_path}")
    logger.log("=" * 78)

    if not args.no_collect_bases:
        try:
            tag = default_basestru_tag(OUTPUT_ROOT)
            copied = collect_exact_bases(OUTPUT_ROOT, tag)
            logger.log(
                f"basestru:     {copied} exact structure(s) -> "
                f"{BASESTRU_DIR / tag}"
            )
        except Exception as exc:  # 收集失败不影响主流程
            logger.log(f"[basestru] 收集失败: {exc}")

    property_stats = {"total": 0, "done": 0, "failed": 0, "skipped": 0}
    try:
        property_stats = run_property_tasks(OUTPUT_ROOT, tasks, args, logger)
        if property_stats["total"]:
            logger.log(
                "[property-summary] "
                f"total={property_stats['total']} done={property_stats['done']} "
                f"failed={property_stats['failed']} resumed={property_stats['skipped']}"
            )
    except Exception as exc:
        property_stats["failed"] = max(1, property_stats["failed"])
        logger.log(f"[property] 调度失败: {type(exc).__name__}: {exc}")
        logger.log(traceback.format_exc())

    logger.log(f"result: {OUTPUT_ROOT / 'result.json'}")
    logger.close()
    try:
        payload = write_run_result(OUTPUT_ROOT, tasks, log_path, logger.raw_dir)
    except Exception as exc:
        print(f"[result] 写 result.json 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    # Exit code mirrors result.json so the backend sees one consistent verdict.
    return 0 if payload["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

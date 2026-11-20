#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""性质计算共用部分：输入 CIF -> MLIP 弛豫/能量 -> 性质模块 -> 规范 JSON。

每个性质模块（ec_window / gas_stability / thermo_stability / elastic / msd）
只需提供：

    PROPERTY      结果文件名 ``<PROPERTY>.json``
    NEEDS_MP      是否需要 Materials Project 竞争相
    DESCRIPTION   CLI 描述
    add_arguments(parser)               性质专属参数
    compute(prepared, args, context)    返回性质结果字典

统一流程（``execute``）：

    1. 读 CIF，去掉氧化态（所有组成都是中性元素组成）。
    2. 用所选 MLIP（默认 CHGNet）弛豫晶胞+原子，再算总能量。
    3. 调用性质模块，写出 ``{"status": "ok", "result": {...}}``；
       失败时写出 ``{"status": "error", "error": "..."}`` 并抛出异常。

结果中的图片/数据文件名都相对于该 JSON 所在目录。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = MAIN_DIR.parent
for _path in (SCRIPT_DIR, MAIN_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from pymatgen.core import Composition, Element, Structure
from pymatgen.entries.computed_entries import ComputedEntry

from mlip_env import ensure_mlip_env
from potentials import MLIP_CHOICES

DEFAULT_MLIP = "chgnet"
EV_TO_KJ_PER_MOL = 96.4853


# =============================================================================
# 1. 文件与结构
# =============================================================================

def read_json(path: Path) -> Dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def to_jsonable(value):
    """numpy -> Python；NaN/inf -> None，保证输出是严格 JSON。"""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return cleaned or "target"


def parse_structure(path: Path) -> Structure:
    """读结构并去掉氧化态，后续所有组成都是中性元素组成。"""
    path = Path(path)
    if path.suffix.lower() in {".cif", ".mcif"}:
        from pymatgen.io.cif import CifParser

        parser = CifParser(str(path))
        if hasattr(parser, "parse_structures"):
            structure = parser.parse_structures(primitive=False)[0]
        else:
            structure = parser.get_structures()[0]
    else:
        structure = Structure.from_file(str(path))
    structure.remove_oxidation_states()
    return structure


# =============================================================================
# 2. Materials Project 竞争相
# =============================================================================

_MP_ENTRY_CACHE: Dict[Tuple[str, ...], List[ComputedEntry]] = {}


def resolve_api_key(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except Exception:
        pass
    return os.environ.get("MP_API_KEY", "")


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


def load_mp_entries(api_key: str, elements: Sequence[str]) -> List[ComputedEntry]:
    """拉取 elements 所有子体系的 MP GGA/GGA+U 条目（进程内缓存）。"""
    from itertools import combinations

    from mp_api.client import MPRester

    symbols = tuple(sorted({str(item) for item in elements}))
    if symbols in _MP_ENTRY_CACHE:
        return list(_MP_ENTRY_CACHE[symbols])

    subsystems = [
        "-".join(subset)
        for size in range(1, len(symbols) + 1)
        for subset in combinations(symbols, size)
    ]
    print(f"  [MP] 拉取竞争相 {'-'.join(symbols)}（{len(subsystems)} 个子体系）")
    entries: List[ComputedEntry] = []
    seen = set()
    with MPRester(api_key, mute_progress_bars=True) as mpr:
        for chemsys in subsystems:
            try:
                docs = mpr.materials.thermo.search(
                    chemsys=chemsys,
                    fields=[
                        "formula_pretty", "energy_per_atom", "composition",
                        "material_id", "thermo_type", "deprecated",
                    ],
                )
            except Exception:
                continue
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
    print(f"  [MP] {len(entries)} 条竞争相")
    _MP_ENTRY_CACHE[symbols] = entries
    return list(entries)


def element_references(
    entries: Sequence[ComputedEntry], symbols: Sequence[str]
) -> Tuple[Dict[str, float], List[str]]:
    """每个元素最低能单质的 eV/atom；返回 (refs, 缺失元素)。"""
    refs: Dict[str, float] = {}
    missing: List[str] = []
    for symbol in symbols:
        element = Element(str(symbol))
        values = [
            entry.energy_per_atom
            for entry in entries
            if entry.composition.is_element and entry.composition.elements[0] == element
        ]
        if values:
            refs[str(symbol)] = float(min(values))
        else:
            missing.append(str(symbol))
    return refs, missing


# =============================================================================
# 3. MLIP：calculator、弛豫、能量
# =============================================================================

def build_calculator(mlip: str, model: Optional[str], device: str):
    from potentials import create_potential, resolve_device

    wrapper = create_potential(mlip, device=device, model=model)
    if mlip == "mattersim":
        from mattersim.forcefield.potential import MatterSimCalculator

        return (
            MatterSimCalculator(potential=wrapper.potential, device=wrapper.device),
            wrapper.device,
        )
    return wrapper.calculator, getattr(wrapper, "device", resolve_device(device))


def relax_atoms(atoms, calculator, fmax: float, steps: int, relax_cell: bool) -> Dict:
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


@dataclass
class Context:
    """一次运行内复用的资源：calculator 与 MP key。"""

    calculator: object
    device: str
    mlip: str
    model: Optional[str]
    api_key: str = ""


def create_context(args: argparse.Namespace, needs_mp: bool) -> Context:
    api_key = resolve_api_key(getattr(args, "api_key", None)) if needs_mp else ""
    if needs_mp and not api_key:
        raise RuntimeError("缺少 MP API key：请设置 MP_API_KEY（项目根目录 .env）或传 --api-key")
    calculator, device = build_calculator(args.mlip, args.model, args.device)
    print(f"[MLIP] {args.mlip} model={args.model or 'default'} device={device}")
    return Context(calculator, device, args.mlip, args.model, api_key)


@dataclass
class Prepared:
    """弛豫后的目标结构及其 MLIP 能量。"""

    formula: str
    label: str
    out_dir: Path
    input_path: Path
    structure: Structure
    atoms: object
    energy_eV: float
    relax: Dict
    relaxed_file: Optional[str]

    @property
    def composition(self) -> Composition:
        return self.structure.composition.element_composition

    @property
    def energy_per_atom_eV(self) -> float:
        return self.energy_eV / len(self.structure)


def prepare(
    structure_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    context: Context,
    formula: Optional[str] = None,
) -> Prepared:
    from pymatgen.io.ase import AseAtomsAdaptor

    structure = parse_structure(structure_path)
    formula = formula or structure.composition.reduced_formula
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.pbc = True

    relax = {
        "relaxed": False,
        "relax_cell": bool(args.relax_cell),
        "fmax_eV_A": float(args.fmax),
        "max_steps": int(args.relax_steps),
        "converged": None,
        "steps": None,
    }
    relaxed_file = None
    if not args.no_relax:
        print(
            f"  [弛豫] {context.mlip}, 晶胞={'是' if args.relax_cell else '否'}, "
            f"fmax={args.fmax} eV/Å, max_steps={args.relax_steps}"
        )
        relax.update(relax_atoms(atoms, context.calculator, args.fmax, args.relax_steps, args.relax_cell))
        relax["relaxed"] = True
        print(f"  [弛豫] {'收敛' if relax['converged'] else '未完全收敛'}，{relax['steps']} 步")
        structure = AseAtomsAdaptor.get_structure(atoms)
        relaxed_file = "relaxed.cif"
        structure.to(filename=str(out_dir / relaxed_file))

    atoms.calc = context.calculator
    context.calculator.reset()
    energy = float(atoms.get_potential_energy())
    print(f"  [能量] {energy / len(atoms):.4f} eV/atom ({context.mlip})")
    return Prepared(
        formula=str(formula),
        label=safe_name(formula),
        out_dir=out_dir,
        input_path=Path(structure_path),
        structure=structure,
        atoms=atoms,
        energy_eV=energy,
        relax=relax,
        relaxed_file=relaxed_file,
    )


# =============================================================================
# 4. 绘图：中文字体与表格
# =============================================================================

_FONT_URL = "https://github.com/notofonts/noto-cjk/raw/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf"
_FONT_NAME = "NotoSansSC-Regular.otf"
_FONT_CACHE = Path.home() / ".cache" / "generate-stru" / "fonts"
_FONT_READY: Optional[bool] = None


def _find_cjk_font() -> Optional[Path]:
    candidates = []
    if os.environ.get("CJK_FONT_PATH"):
        candidates.append(Path(os.environ["CJK_FONT_PATH"]).expanduser())
    candidates += [
        SCRIPT_DIR / "assets" / "fonts" / _FONT_NAME,
        PROJECT_ROOT / "assets" / "fonts" / _FONT_NAME,
        _FONT_CACHE / _FONT_NAME,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    if os.environ.get("CJK_FONT_DISABLE_DOWNLOAD"):
        return None
    target = _FONT_CACHE / _FONT_NAME
    try:
        import urllib.request

        _FONT_CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  [字体] 首次运行，下载中文字体到 {target}")
        urllib.request.urlretrieve(_FONT_URL, target)
    except Exception as exc:
        print(f"  [字体] 下载失败: {exc}")
        return None
    return target if target.is_file() and target.stat().st_size > 0 else None


def pyplot():
    """返回启用了中文字体的 Agg pyplot。"""
    global _FONT_READY
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if _FONT_READY is None:
        _FONT_READY = False
        path = _find_cjk_font()
        if path is not None:
            try:
                from matplotlib import font_manager

                font_manager.fontManager.addfont(str(path))
                name = font_manager.FontProperties(fname=str(path)).get_name()
                matplotlib.rcParams["font.family"] = [name, "DejaVu Sans"]
                matplotlib.rcParams["axes.unicode_minus"] = False
                _FONT_READY = True
            except Exception as exc:
                print(f"  [字体] 启用失败: {exc}")
    return plt


def fmt(value, digits: int = 3, unit: str = "") -> str:
    try:
        text = f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"
    if text.lstrip("-").strip("0.") == "":
        text = text.lstrip("-")
    return f"{text} {unit}".strip()


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_sci(value, digits: int = 2, unit: str = "") -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}".strip()
    exponent = int(math.floor(math.log10(abs(value))))
    if -2 <= exponent < 3:
        return f"{value:.{digits + max(0, -exponent)}f} {unit}".strip()
    text =f"{value / 10.0 ** exponent:.{digits}f}×10{str(exponent).translate(_SUPERSCRIPT)}"
    return f"{text} {unit}".strip()


def table_payload(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> Dict:
    """表格的 JSON 形式，前端可直接渲染。"""
    return {"columns": list(columns), "rows": [list(row) for row in rows]}


def render_table(
    path: Path,
    title: str,
    subtitle: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    *,
    width: float = 12.5,
    wrap: Optional[Dict[int, int]] = None,
    left_columns: Sequence[int] = (),
    bold_columns: Sequence[int] = (),
    text_color: Optional[Callable[[int, int, str], Optional[str]]] = None,
    fontsize: float = 11.0,
) -> str:
    """把一张表画成 PNG（统一的深色表头、斑马纹样式）。"""
    plt = pyplot()
    wrap = wrap or {}
    cells = [
        [
            textwrap.fill(str(value), width=wrap[col]) if col in wrap else str(value)
            for col, value in enumerate(row)
        ]
        for row in rows
    ]
    lines = max([1] + [cell.count("\n") + 1 for row in cells for cell in row])
    row_height = 0.42 + 0.26 * lines
    header = 1.05 if subtitle else 0.7
    height = header + row_height * (len(cells) + 1) + 0.15

    fig = plt.figure(figsize=(width, height))
    fig.text(0.5, 1 - 0.28 / height, title, ha="center", va="top", fontsize=15, fontweight="bold")
    if subtitle:
        fig.text(0.5, 1 - 0.72 / height, subtitle, ha="center", va="top", fontsize=10, color="#555555")
    ax = fig.add_axes([0.01, 0.1 / height, 0.98, 1 - (header + 0.15) / height])
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=list(columns),
        colWidths=list(col_widths),
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d5d8dc")
        cell.set_linewidth(0.6)
        text = cell.get_text()
        if row == 0:
            cell.set_facecolor("#2c3e50")
            text.set_color("white")
            text.set_fontweight("bold")
            continue
        if row % 2 == 0:
            cell.set_facecolor("#f4f6f7")
        if col in left_columns:
            cell._loc = "left"
            text.set_ha("left")
        if col in bold_columns:
            text.set_fontweight("bold")
        color = text_color(row - 1, col, str(rows[row - 1][col])) if text_color else None
        if color:
            text.set_color(color)
            text.set_fontweight("bold")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [图表] {path}")
    return Path(path).name


# =============================================================================
# 5. CLI 与统一执行入口
# =============================================================================

def build_parser(module) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=module.DESCRIPTION,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--structure", "--cif", dest="structure", default=None, help="输入 CIF（必填）")
    parser.add_argument("--output-dir", default=None, help=f"输出目录；默认 <CIF 所在目录>/{module.PROPERTY}")
    parser.add_argument("--formula", default=None, help="化学式标签；默认取结构的约化化学式")
    parser.add_argument(
        "--mlip",
        default=DEFAULT_MLIP,
        choices=[name for name in MLIP_CHOICES if name != "none"],
        help="弛豫/能量/力所用 MLIP",
    )
    parser.add_argument("--model", default=None, help="模型简称或权重路径")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda")
    parser.add_argument("--no-relax", action="store_true", help="跳过 MLIP 弛豫，直接用输入结构")
    parser.add_argument("--no-relax-cell", dest="relax_cell", action="store_false", help="只弛豫原子位置")
    parser.add_argument("--fmax", type=float, default=0.05, help="弛豫力收敛阈值 (eV/Å)")
    parser.add_argument("--relax-steps", type=int, default=200, help="弛豫最大步数")
    if module.NEEDS_MP:
        parser.add_argument("--api-key", default=None, help="MP API key；默认读 MP_API_KEY/.env")
    module.add_arguments(parser)
    return parser


def result_path(module, out_dir: Path) -> Path:
    return Path(out_dir) / f"{module.PROPERTY}.json"


def execute(
    module,
    structure_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    context: Context,
    formula: Optional[str] = None,
) -> Dict:
    """计算一个结构的一个性质，写出规范 JSON 并返回 result。"""
    structure_path = Path(structure_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 70}\n[{module.PROPERTY}] {formula or ''}  结构: {structure_path}")
    try:
        prepared = prepare(structure_path, out_dir, args, context, formula)
        data = module.compute(prepared, args, context)
    except Exception as exc:
        write_json(
            result_path(module, out_dir),
            {"status": "error", "property": module.PROPERTY, "error": f"{type(exc).__name__}: {exc}"},
        )
        raise
    result = {
        "property": module.PROPERTY,
        "formula": prepared.formula,
        "structure": {
            "input_file": str(structure_path),
            "relaxed_file": prepared.relaxed_file,
            "num_atoms": len(prepared.structure),
            "reduced_formula": prepared.composition.reduced_formula,
        },
        "calculator": {"mlip": context.mlip, "model": context.model or "default", "device": context.device},
        "relax": prepared.relax,
        "energy_per_atom_eV": prepared.energy_per_atom_eV,
        **data,
    }
    write_json(result_path(module, out_dir), {"status": "ok", "result": result})
    print(f"  [输出] {result_path(module, out_dir)}")
    return result


def cli_main(module) -> int:
    parser = build_parser(module)
    args = parser.parse_args()
    if not args.structure:
        parser.error("请用 --structure 提供 CIF")
    structure_path = Path(args.structure).expanduser().resolve()
    if not structure_path.is_file():
        parser.error(f"结构文件不存在: {structure_path}")
    ensure_mlip_env(args.mlip)
    out_dir = Path(args.output_dir) if args.output_dir else structure_path.parent / module.PROPERTY
    try:
        context = create_context(args, module.NEEDS_MP)
        execute(module, structure_path, out_dir, args, context, args.formula)
    except Exception as exc:
        print(f"[失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 generate_stru / batch_generate 的输出接续到电化学窗口计算。

读取结构生成流程的产物：
    <output-root>/<target-formula>/best_structure.cif
    <output-root>/<target-formula>/summary.json

对每个目标调用 ec_window_general_v10 的 GPD / Profile 逻辑，计算
V_red ~ V_ox (vs Li/Li+)，结果写回该目标目录：

    <target-dir>/ec_window.json
    <target-dir>/ec_window_<formula>_ec_window.png/.dat   (默认生成)

并在运行根目录汇总：

    <output-root>/ec_window_summary.csv

用法：
    python main/property_calculation/ec_window_from_output.py \
        --root main/output/LPSC-exp/mattersim-1M

    # 单个结构
    python main/property_calculation/ec_window_from_output.py \
        --structure output/LPSC-exp/mattersim-1M/Li5.7PS4.7Cl1.3/best_structure.cif

    # 生成结束后自动接续（batch_generate）
    python main/batch_generate.py --profile profiles/LPSC-exp.jsonc --ec-window
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pymatgen.core.periodic_table import Element
from pymatgen.core.structure import Structure
from pymatgen.entries.computed_entries import ComputedEntry
from pymatgen.io.cif import CifParser

import ec_window_general_v10 as ec

# MP GGA_GGA+U 下 Li 金属的最低能量；仅在 MP 竞相中找不到 Li 时使用。
DEFAULT_LI_REF = -1.9089


def load_env() -> None:
    """读取项目根目录 .env（不覆盖已有环境变量）。"""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except Exception:
        pass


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


def resolve_api_key(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    key = os.environ.get("MP_API_KEY")
    if key:
        return key
    return getattr(ec, "API_KEY", "")


def discover_targets(
    roots: Sequence[Path],
    include_stages: bool,
) -> List[Dict]:
    """扫描结构生成输出，返回 [{dir, formula, cif, summary}]。"""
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
                formula = summary.get("target_formula") or target_dir.name
                targets.append(
                    {
                        "dir": target_dir,
                        "formula": str(formula),
                        "cif": cif_path,
                        "summary": summary,
                    }
                )
    return targets


def build_target_entry(
    structure: Structure,
    summary: Dict,
    entries: Sequence[ComputedEntry],
    source: str,
    mace_box: List,
) -> Tuple[ComputedEntry, str]:
    # Use the same neutral composition as the MP phase-diagram entries.
    comp = structure.composition.element_composition
    natoms = comp.num_atoms

    if source == "generated":
        total = summary.get("best_energy_ev")
        e_per_atom = summary.get("best_energy_per_atom_ev")
        if total is None and e_per_atom is None:
            raise ValueError(
                "summary.json 中没有 best_energy_ev / best_energy_per_atom_ev，"
                "请改用 --energy-source mp / chgnet / mace"
            )
        if total is None:
            total = float(e_per_atom) * natoms
        total = float(total)
        note = f"generate_stru MLIP ({summary.get('mlip') or 'unknown'})"
    elif source == "mp":
        candidates = [
            e
            for e in entries
            if e.composition.reduced_formula == comp.reduced_formula
        ]
        if not candidates:
            raise ValueError(
                f"MP 中没有与 {comp.reduced_formula} 完全一致的相，无法使用 --energy-source mp"
            )
        match = min(candidates, key=lambda e: (e.energy_per_atom, str(e.entry_id)))
        total = float(match.energy_per_atom) * natoms
        note = f"Materials Project ({match.entry_id})"
    elif source == "mace":
        if not mace_box:
            mace_box.append(ec.MACEEnergy())
        energy, _ = mace_box[0].get_structure_energy(structure)
        total = float(energy)
        note = "MACE 0K single point"
    elif source == "chgnet":
        from gas_stability import _engine

        total = float(_engine.calculate_energy(structure)["energy"]) * natoms
        note = "CHGNet 0K single point"
    else:
        raise ValueError(f"未知 energy source: {source}")

    entry = ComputedEntry(
        composition=comp,
        energy=total,
        entry_id=f"ec_target_{safe_name(comp.reduced_formula)}",
        correction=0.0,
    )
    return entry, note


def resolve_li_ref(entries: Sequence[ComputedEntry], override: Optional[float]) -> float:
    if override is not None:
        return float(override)
    lithium = [
        entry
        for entry in entries
        if entry.composition.is_element
        and str(entry.composition.elements[0]) == "Li"
    ]
    if lithium:
        return float(min(entry.energy_per_atom for entry in lithium))
    print(f"  [Li 参考] MP 中未找到 Li 单质，使用默认值 {DEFAULT_LI_REF} eV/atom")
    return DEFAULT_LI_REF


def run_one(
    target: Dict,
    args: argparse.Namespace,
    api_key: str,
    entries_cache: Dict[Tuple[str, ...], List[ComputedEntry]],
    mace_box: List,
) -> Dict:
    cif_path: Path = target["cif"]
    out_dir: Path = target["dir"]
    formula = target["formula"]
    summary = target["summary"]

    print(f"\n{'=' * 70}")
    print(f"[目标] {formula}")
    print(f"  结构: {cif_path}")

    structure = parse_structure(cif_path)
    # Oxidized CIF species must be neutral Elements for MP queries and PhaseDiagram.
    comp = structure.composition.element_composition
    if Element("Li") not in comp.elements:
        raise ValueError(f"{comp.reduced_formula} 不含 Li，无法计算 vs Li/Li+ 窗口")

    elements = tuple(sorted(str(el) for el in comp.elements))
    if elements not in entries_cache:
        print(f"  [MP] 拉取竞争相: {'-'.join(elements)}")
        entries_cache[elements] = ec.load_entries_from_mp(api_key, list(elements))
    entries = list(entries_cache[elements])
    if not entries:
        raise ValueError(f"MP 竞争相为空 (chemsys {'-'.join(elements)})")

    source = args.energy_source
    if source == "auto":
        if summary.get("best_energy_ev") is not None or summary.get("best_energy_per_atom_ev") is not None:
            source = "generated"
        elif (
            not getattr(args, "explicit_structure", False)
            and not summary.get("explicit_structure")
            and any(
                entry.composition.reduced_formula == comp.reduced_formula
                for entry in entries
            )
        ):
            source = "mp"
        else:
            source = "chgnet"
        print(f"  [能量来源] auto -> {source}")

    target_entry, energy_note = build_target_entry(
        structure, summary, entries, source, mace_box
    )
    if not any(
        e.composition == target_entry.composition
        and abs(e.energy - target_entry.energy) < 1e-8
        for e in entries
    ):
        entries.append(target_entry)
    li_ref = resolve_li_ref(entries, args.li_ref)

    print(
        f"  能量基准: {target_entry.energy_per_atom:.4f} eV/atom ({energy_note})"
        f" | Li 参考: {li_ref:.4f} eV/atom"
    )
    if source in {"generated", "chgnet", "mace"}:
        print(
            "  [注意] 目标相能量来自 MLIP，竞争相来自 MP-DFT；"
            "两者理论水平不同，窗口仅供趋势/筛选参考"
        )

    v_red, v_ox, decomp_red, decomp_ox, detail, method = ec.compute_ec_window(
        entries, target_entry, li_ref, tolerance=args.tolerance
    )

    outputs: Dict[str, str] = {}
    if v_red is not None:
        print(
            f"  [结果] {v_red:.3f} ~ {v_ox:.3f} V vs Li/Li+ "
            f"(宽度 {v_ox - v_red:.3f} V, 方法 {method})"
        )
        prefix = out_dir / f"ec_window_{safe_name(formula)}"
        try:
            png_path, dat_path = ec.plot_ec_window(
                detail,
                v_red,
                v_ox,
                decomp_red,
                decomp_ox,
                formula,
                method,
                str(prefix),
            )
            if png_path:
                outputs["ec_window_png"] = png_path
            if dat_path:
                outputs["ec_window_dat"] = dat_path
            if getattr(args, "plots", False):
                ec.plot_phase_diagram(entries, formula, str(prefix))
                ec.plot_grand_potential(
                    entries, target_entry, li_ref, formula, str(prefix)
                )
                outputs["phase_diagram_png"] = f"{prefix}_phase_diagram.png"
                outputs["phase_diagram_dat"] = f"{prefix}_phase_diagram.dat"
                outputs["grand_potential_png"] = f"{prefix}_grand_potential.png"
                outputs["grand_potential_dat"] = f"{prefix}_grand_potential.dat"
        except Exception as exc:
            print(f"  [图表] 导出失败(不影响结果): {exc}")
    else:
        print("  [结果] 未找到电化学稳定窗口")

    payload = {
        "formula": formula,
        "structure_file": str(cif_path),
        "structure_source": "generate_stru/best_structure.cif",
        "energy_source": source,
        "energy_note": energy_note,
        "parameters": {
            "tolerance": args.tolerance,
            "li_ref": li_ref,
            "num_atoms": len(structure),
            "mlp": summary.get("mlip"),
            "model": summary.get("model"),
        },
        "dft_0k": {
            "voltage_window": [round(v_red, 3), round(v_ox, 3)]
            if v_red is not None
            else None,
            "window_width": round(v_ox - v_red, 3) if v_red is not None else None,
            "method": method,
            "decomp_red": decomp_red or {},
            "decomp_ox": decomp_ox or {},
        },
        "outputs": outputs,
    }
    write_json(out_dir / "ec_window.json", payload)
    print(f"  [输出] {out_dir / 'ec_window.json'}")

    return {
        "formula": formula,
        "status": "done" if v_red is not None else "no_window",
        "energy_source": source,
        "energy_per_atom_ev": round(target_entry.energy_per_atom, 6),
        "v_red": round(v_red, 3) if v_red is not None else None,
        "v_ox": round(v_ox, 3) if v_ox is not None else None,
        "window_width": round(v_ox - v_red, 3) if v_red is not None else None,
        "method": method,
        "output_dir": str(out_dir),
        "error": "",
    }


def write_summary(rows: Sequence[Dict], path: Path) -> None:
    fields = [
        "formula",
        "status",
        "energy_source",
        "energy_per_atom_ev",
        "v_red",
        "v_ox",
        "window_width",
        "method",
        "output_dir",
        "error",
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
        description="从 generate_stru/batch_generate 的 best_structure.cif 批量计算电化学窗口",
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
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="只计算这些目标化学式（按目录名或 summary target_formula 匹配）",
    )
    parser.add_argument(
        "--energy-source",
        default="auto",
        choices=["auto", "generated", "mp", "chgnet", "mace"],
        help=(
            "目标相能量来源: auto=有 summary 用 generated，否则 MP 有同化学式用 mp，"
            "再否则 chgnet; generated=summary.json 的 MLIP 能量; "
            "mp=MP 中同化学式条目; chgnet=CHGNet 0K 单点能; mace=MACE 0K 单点能"
        ),
    )
    parser.add_argument("--tolerance", type=float, default=0.05, help="稳定容差 eV/atom")
    parser.add_argument("--li-ref", type=float, default=None, help="覆盖 Li 参考能量 eV/atom")
    parser.add_argument("--api-key", default=None, help="MP API key；默认读 MP_API_KEY/.env")
    parser.add_argument("--plots", action="store_true", help="额外导出相图/巨势图 PNG+DAT（窗口图默认生成）")
    parser.add_argument(
        "--include-stages",
        action="store_true",
        help="同时扫描 _stages 下多阶段中间结构",
    )
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标")
    parser.add_argument("--skip-existing", action="store_true", help="已有 ec_window.json 的目标跳过")
    parser.add_argument(
        "--summary-out",
        default=None,
        help="汇总 CSV 路径；默认写到第一个 --root 下",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.explicit_structure = bool(args.structure)
    load_env()
    api_key = resolve_api_key(args.api_key)
    if not api_key:
        print("缺少 MP API key：请设置 MP_API_KEY 或传 --api-key", file=sys.stderr)
        return 2

    targets: List[Dict]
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
            targets = [
                t
                for t in targets
                if t["formula"] in wanted or t["dir"].name in wanted
            ]
        if args.skip_existing:
            targets = [t for t in targets if not (t["dir"] / "ec_window.json").is_file()]
        if args.limit:
            targets = targets[: args.limit]

    if not targets:
        if args.skip_existing:
            print("所有目标都已有 ec_window.json，跳过")
            return 0
        print("没有找到可处理的目标（需要 summary.json + best_structure.cif）", file=sys.stderr)
        return 2

    print(f"[规划] 共 {len(targets)} 个目标，能量来源={args.energy_source}")
    entries_cache: Dict[Tuple[str, ...], List[ComputedEntry]] = {}
    mace_box: List = []
    rows: List[Dict] = []

    for index, target in enumerate(targets, start=1):
        print(f"\n[{index}/{len(targets)}] {target['formula']}")
        try:
            rows.append(run_one(target, args, api_key, entries_cache, mace_box))
        except Exception as exc:
            print(f"  [失败] {type(exc).__name__}: {exc}", file=sys.stderr)
            rows.append(
                {
                    "formula": target["formula"],
                    "status": "failed",
                    "energy_source": args.energy_source,
                    "energy_per_atom_ev": None,
                    "v_red": None,
                    "v_ox": None,
                    "window_width": None,
                    "method": None,
                    "output_dir": str(target["dir"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if args.summary_out:
        summary_path = Path(args.summary_out).expanduser()
    else:
        summary_path = Path(roots[0]).expanduser().resolve() / "ec_window_summary.csv"
    write_summary(rows, summary_path)

    ok = sum(1 for row in rows if row["status"] in {"done", "no_window"})
    print(f"[完成] done={ok} 其他={len(rows) - ok} 总计={len(rows)}")
    return 0 if rows and ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

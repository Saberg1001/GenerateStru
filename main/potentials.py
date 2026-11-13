"""机器学习势函数（MLIP）后端。

结构生成流程只依赖很小的 ``BasePotential`` 接口，因此新增优化器后端
不需要修改 ``generate_stru.py``。MatterSim 保留原生批量弛豫器；其余后端
共用 :class:`AseCalculatorPotential`，在 ASE calculator 上实现筛选和弛豫。
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path


class PotentialUnavailable(RuntimeError):
    """当前环境无法使用请求的 MLIP 后端。"""


MattersimUnavailable = PotentialUnavailable


PRESET_MODELS = {
    "mattersim-v1.0.0-1m",
    "mattersim-v1.0.0-1m.pth",
    "mattersim-v1.0.0-5m",
    "mattersim-v1.0.0-5m.pth",
}

MLIP_CHOICES = (
    "mattersim", "mace", "chgnet", "sevenn", "grace", "orb", "none"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MACE_MODEL = PROJECT_ROOT / "models" / "mace-mpa-0-medium.model"
DEFAULT_ORB_MODEL = (
    PROJECT_ROOT / "models" / "orb-v3-direct-20-omat-20250404.ckpt"
)
DEFAULT_MATTERSIM_MODEL_1M = (
    PROJECT_ROOT / "models" / "mattersim-v1.0.0-1M.pth"
)
DEFAULT_MATTERSIM_MODEL_5M = (
    PROJECT_ROOT / "models" / "mattersim-v1.0.0-5M.pth"
)

# 通用模型简称 -> (后端, 预置模型名, 本地权重路径)
MODEL_ALIASES = {
    "mattersim-1m": (
        "mattersim", "mattersim-v1.0.0-1m", DEFAULT_MATTERSIM_MODEL_1M
    ),
    "mattersim-5m": (
        "mattersim", "mattersim-v1.0.0-5m", DEFAULT_MATTERSIM_MODEL_5M
    ),
    "mace-mpa-0": ("mace", "medium-mpa-0", DEFAULT_MACE_MODEL),
    "chgnet-0.3.0": ("chgnet", "0.3.0", None),
    "chgnet-0.2.0": ("chgnet", "0.2.0", None),
    "sevennet-0": ("sevenn", "7net-0", None),
    "grace-default": ("grace", None, None),
    "orb-v3": ("orb", "orb-v3-direct-20-omat", DEFAULT_ORB_MODEL),
}
MODEL_CHOICES = ("default", *MODEL_ALIASES)

MODEL_CHOICES_BY_MLIP = {
    "mattersim": ("default", "mattersim-1m", "mattersim-5m"),
    "mace": ("default", "mace-mpa-0"),
    "chgnet": ("default", "chgnet-0.3.0", "chgnet-0.2.0"),
    "sevenn": ("default", "sevennet-0"),
    "grace": ("default", "grace-default"),
    "orb": ("default", "orb-v3"),
    "none": ("default",),
}

# 各后端的默认模型（简称未指定或 default 时使用）。
DEFAULT_MODEL_BY_MLIP = {
    "mattersim": ("mattersim-v1.0.0-1m", DEFAULT_MATTERSIM_MODEL_1M),
    "mace": ("medium-mpa-0", DEFAULT_MACE_MODEL),
    "chgnet": ("0.3.0", None),
    "sevenn": ("7net-0", None),
    "grace": (None, None),
    "orb": ("orb-v3-direct-20-omat", DEFAULT_ORB_MODEL),
}


def model_help_text() -> str:
    parts = []
    for mlip, choices in MODEL_CHOICES_BY_MLIP.items():
        if mlip == "none":
            continue
        parts.append(f"{mlip}: {'/'.join(choices)}")
    return (
        "模型简称（需与 --mlip 匹配）："
        + "；".join(parts)
        + "；也可传存在的权重文件"
    )


def validate_model_choice(value):
    """校验用户输入的模型简称，也允许预置模型名或存在的权重文件。"""
    key = str(value).strip()
    if key.lower() in MODEL_CHOICES:
        return key.lower()
    if key.lower() in PRESET_MODELS:
        return key
    if Path(key).expanduser().is_file():
        return key
    raise ValueError(
        f"model 必须是 {', '.join(MODEL_CHOICES)} 之一，"
        f"或存在的权重文件: {value}"
    )


def expand_model_choice(mlip, model):
    """把通用模型简称展开为后端实际使用的模型名/路径。"""
    if str(mlip) == "none":
        return None

    key = str(model).strip().lower() if model else "default"
    if key in {"", "default"}:
        preset, local = DEFAULT_MODEL_BY_MLIP.get(str(mlip), (None, None))
        return str(local) if local is not None and Path(local).is_file() else preset

    alias = MODEL_ALIASES.get(key)
    if alias is None:
        return str(model)

    backend, preset, local = alias
    if backend != str(mlip):
        allowed = ", ".join(MODEL_CHOICES_BY_MLIP.get(str(mlip), ("default",)))
        raise ValueError(
            f"model={model!r} 属于 {backend}，与 --mlip {mlip} 不匹配；"
            f"{mlip} 可选：{allowed}"
        )
    return str(local) if local is not None and Path(local).is_file() else preset


def validate_model_for_mlip(mlip, model):
    """按所选 mlip 校验模型简称；路径/预置名无法判断后端，直接放行。"""
    if not model or str(model).strip().lower() == "default":
        return
    alias = MODEL_ALIASES.get(str(model).strip().lower())
    if alias is None:
        return
    backend = alias[0]
    if backend != str(mlip):
        allowed = ", ".join(MODEL_CHOICES_BY_MLIP.get(str(mlip), ("default",)))
        raise ValueError(
            f"model={model!r} 属于 {backend}，与 --mlip {mlip} 不匹配；"
            f"{mlip} 可选：{allowed}"
        )


def resolve_device(device="auto"):
    """把 ``auto`` 解析为实际可用的 torch 设备。"""
    if device and device != "auto":
        return device

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def resolve_model_path(load_path):
    """校验通过 pickle 加载权重的后端模型参数。

    只接受预置模型名或已存在的本地文件。加载本地 checkpoint 等价于执行
    其中的 pickle 内容，因此会提示调用方只使用可信来源的文件。
    """
    if not load_path:
        return None

    if Path(load_path).name.lower() in PRESET_MODELS:
        return load_path

    path = Path(load_path).expanduser()
    if not path.is_file():
        raise PotentialUnavailable(
            f"--model 指向的文件不存在或不是普通文件: {load_path}"
        )

    print(
        "[MLIP] 警告: --model 指向本地权重文件 "
        f"{path}；该文件通过 torch.load（pickle）加载，"
        "请确认来自可信来源。"
    )
    return str(path)


def model_identity(load_path):
    """用于 ML 结果指纹的稳定模型标识。"""
    if not load_path:
        return "default"
    if Path(load_path).name.lower() in PRESET_MODELS:
        return str(load_path)
    path = Path(load_path).expanduser()
    try:
        stat = path.stat()
    except OSError:
        return str(path)
    return f"{path}:{stat.st_size}:{stat.st_mtime_ns}"


class BasePotential:
    """每个 MLIP 后端必须实现的最小接口。"""

    name = "base"

    def screen(self, structures, batch_size=8):
        """返回每个结构的 ``(energy, energy_per_atom)``。"""
        raise NotImplementedError

    def relax(
        self,
        structures,
        fmax=0.1,
        steps=500,
        relax_cell=False,
        optimizer="FIRE",
        max_natoms_per_batch=128,
        timeout=0.0,
        label="",
    ):
        """为每个输入结构返回一个结果字典。"""
        raise NotImplementedError


class MatterSimPotential(BasePotential):
    """MatterSim MLP 后端（单点能筛选 + 批量弛豫）。"""

    name = "mattersim"

    def __init__(self, device="auto", model=None):
        try:
            from mattersim.forcefield.potential import Potential
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 mattersim 才能进行筛选/弛豫。请安装 mattersim，"
                "或使用 --mlip none 只生成结构。"
            ) from exc

        self.load_path = resolve_model_path(model)
        self.device = resolve_device(device)
        print(
            f"[MatterSim] device={self.device}, "
            f"load_path={self.load_path or '默认预训练模型'}"
        )

        kwargs = {
            "device": self.device,
            "load_training_state": False,
        }
        if self.load_path:
            kwargs["load_path"] = self.load_path

        self.potential = Potential.from_checkpoint(**kwargs)

    def screen(self, structures, batch_size=8):
        from mattersim.datasets.utils.build import build_dataloader
        from pymatgen.io.ase import AseAtomsAdaptor

        if batch_size <= 0:
            batch_size = len(structures) or 1

        results = []

        for start in range(0, len(structures), batch_size):
            chunk = structures[start:start + batch_size]
            atoms = [AseAtomsAdaptor.get_atoms(s) for s in chunk]

            loader = build_dataloader(
                atoms,
                batch_size=len(atoms),
                only_inference=True,
            )
            energies, _, _ = self.potential.predict_properties(loader)

            for structure, energy in zip(chunk, energies):
                energy = float(energy)
                results.append((energy, energy / len(structure)))

            del loader, atoms, energies
            gc.collect()

        return results

    def relax(
        self,
        structures,
        fmax=0.1,
        steps=500,
        relax_cell=False,
        optimizer="FIRE",
        max_natoms_per_batch=128,
        timeout=0.0,
        label="",
    ):
        from pymatgen.io.ase import AseAtomsAdaptor

        def failure(message):
            return {
                "structure": None,
                "relaxed": False,
                "converged": False,
                "energy": None,
                "energy_per_atom": None,
                "steps": None,
                "seconds": None,
                "error": message,
            }

        oversized = [
            i for i, structure in enumerate(structures)
            if len(structure) > max_natoms_per_batch
        ]
        if oversized:
            raise RuntimeError(
                f"以下结构的原子数超过 --relax-natoms-per-batch="
                f"{max_natoms_per_batch}: {oversized}，请调大该参数"
            )

        atoms_list = [AseAtomsAdaptor.get_atoms(s) for s in structures]
        try:
            relaxer = make_step_tracked_relaxer(
                potential=self.potential,
                fmax=fmax,
                steps=steps,
                relax_cell=relax_cell,
                optimizer=optimizer,
                max_natoms_per_batch=max_natoms_per_batch,
                timeout=timeout,
                label=label,
            )
            trajectories = relaxer.relax_atoms(atoms_list)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"[MatterSim] 批量弛豫失败: {message}")
            return [failure(message) for _ in structures]

        results = []
        for index, structure in enumerate(structures):
            try:
                final_atoms = trajectories[index][-1]
                relaxed_structure = AseAtomsAdaptor.get_structure(final_atoms)
                energy = float(final_atoms.info["total_energy"])

                if index in relaxer.timed_out_indices:
                    error = f"未在 {timeout:g} 秒内收敛"
                elif index in relaxer.capped_indices:
                    error = f"未在 {steps} 步内收敛"
                else:
                    error = ""

                results.append(
                    {
                        "structure": relaxed_structure,
                        "relaxed": True,
                        "converged": index in relaxer.converged_indices,
                        "energy": energy,
                        "energy_per_atom": energy / len(relaxed_structure),
                        "steps": relaxer.step_counts.get(index),
                        "seconds": relaxer.elapsed_seconds.get(index),
                        "error": error,
                    }
                )
            except Exception as exc:
                results.append(
                    failure(f"{type(exc).__name__}: {exc}")
                )

        return results


class _AseTimeout(RuntimeError):
    pass


class AseCalculatorPotential(BasePotential):
    """非 MatterSim MLIP 共用的 ASE calculator 后端。

    子类只需实现 ``build_calculator``；筛选和弛豫走同一套 ASE 代码，
    因此返回的结果字段完全一致。
    """

    name = "ase"

    def __init__(self, device="auto", model=None):
        self.device = resolve_device(device)
        self.model = model
        self.calculator = self.build_calculator()

    def build_calculator(self):
        raise NotImplementedError

    def _torch_device(self):
        return self.device if self.device in ("cpu", "cuda") else "cpu"

    def screen(self, structures, batch_size=8):
        from pymatgen.io.ase import AseAtomsAdaptor

        results = []
        for structure in structures:
            atoms = AseAtomsAdaptor.get_atoms(structure)
            atoms.calc = self.calculator
            self.calculator.reset()
            energy = float(atoms.get_potential_energy())
            results.append((energy, energy / len(structure)))
        return results

    def relax(
        self,
        structures,
        fmax=0.1,
        steps=500,
        relax_cell=False,
        optimizer="FIRE",
        max_natoms_per_batch=128,
        timeout=0.0,
        label="",
    ):
        from ase.optimize import BFGS, FIRE
        from pymatgen.io.ase import AseAtomsAdaptor

        def failure(message):
            return {
                "structure": None,
                "relaxed": False,
                "converged": False,
                "energy": None,
                "energy_per_atom": None,
                "steps": None,
                "seconds": None,
                "error": message,
            }

        oversized = [
            index for index, structure in enumerate(structures)
            if len(structure) > max_natoms_per_batch
        ]
        if oversized:
            raise RuntimeError(
                f"以下结构的原子数超过 --relax-natoms-per-batch="
                f"{max_natoms_per_batch}: {oversized}，请调大该参数"
            )

        optimizer_class = BFGS if str(optimizer).upper() == "BFGS" else FIRE
        results = []

        for structure in structures:
            started = time.monotonic()
            try:
                atoms = AseAtomsAdaptor.get_atoms(structure)
                atoms.calc = self.calculator
                self.calculator.reset()

                target = atoms
                if relax_cell:
                    try:
                        from ase.filters import FrechetCellFilter
                        target = FrechetCellFilter(atoms)
                    except ImportError:
                        from ase.filters import ExpCellFilter
                        target = ExpCellFilter(atoms)

                optimizer_instance = optimizer_class(target, logfile=None)
                timed_out = False

                if timeout and timeout > 0:
                    def check_timeout():
                        nonlocal timed_out
                        if time.monotonic() - started >= timeout:
                            timed_out = True
                            raise _AseTimeout(
                                f"未在 {timeout:g} 秒内收敛"
                            )

                    optimizer_instance.attach(check_timeout)

                try:
                    optimizer_instance.run(fmax=fmax, steps=steps)
                except _AseTimeout:
                    pass

                converged = (
                    bool(optimizer_instance.converged())
                    and not timed_out
                )
                if timed_out:
                    error = f"未在 {timeout:g} 秒内收敛"
                elif not converged:
                    error = f"未在 {steps} 步内收敛"
                else:
                    error = ""

                relaxed_structure = AseAtomsAdaptor.get_structure(atoms)
                energy = float(atoms.get_potential_energy())
                results.append(
                    {
                        "structure": relaxed_structure,
                        "relaxed": True,
                        "converged": converged,
                        "energy": energy,
                        "energy_per_atom": energy / len(relaxed_structure),
                        "steps": int(
                            optimizer_instance.get_number_of_steps()
                        ),
                        "seconds": time.monotonic() - started,
                        "error": error,
                    }
                )
            except Exception as exc:
                results.append(
                    failure(f"{type(exc).__name__}: {exc}")
                )

        return results


class ChgNetPotential(AseCalculatorPotential):
    name = "chgnet"

    def build_calculator(self):
        try:
            from chgnet.model import CHGNet
            from chgnet.model.dynamics import CHGNetCalculator
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 chgnet 才能使用 --mlip chgnet。"
                "请在项目 .venv 中安装 chgnet==0.3.8。"
            ) from exc

        if self.model:
            name = Path(str(self.model)).name
            if name in {"0.2.0", "0.3.0"}:
                net = CHGNet.load(model_name=name)
            else:
                path = Path(str(self.model)).expanduser()
                if not path.is_file():
                    raise PotentialUnavailable(
                        f"CHGNet 模型不存在: {self.model}"
                    )
                net = CHGNet.from_file(str(path))
        else:
            net = CHGNet.load()

        self.net = net
        print(
            f"[CHGNet] device={self._torch_device()}, "
            f"model={self.model or '0.3.0'}"
        )
        return CHGNetCalculator(
            model=net,
            use_device=self._torch_device(),
        )

    def screen(self, structures, batch_size=8):
        results = []
        for structure in structures:
            prediction = self.net.predict_structure(structure)
            # CHGNet 返回的是 eV/atom；流程同时保存总能量 eV 和
            # eV/atom，因此这里显式换算。
            energy_per_atom = float(prediction["e"])
            energy = energy_per_atom * len(structure)
            results.append((energy, energy_per_atom))
        return results


class SevenNetPotential(AseCalculatorPotential):
    name = "sevenn"

    def build_calculator(self):
        try:
            from sevenn.calculator import SevenNetCalculator
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 sevenn 才能使用 --mlip sevenn。"
                "请在项目 .venv 中安装 sevenn。"
            ) from exc

        spec = self.model or "7net-0"
        path = Path(str(spec)).expanduser()
        if path.is_file():
            spec = str(path)

        print(f"[SevenNet] device={self._torch_device()}, model={spec}")
        return SevenNetCalculator(
            model=spec,
            device=self._torch_device(),
        )


class MacePotential(AseCalculatorPotential):
    name = "mace"

    def build_calculator(self):
        try:
            import torch

            if not hasattr(torch.compiler, "is_compiling"):
                torch.compiler.is_compiling = lambda: False
        except Exception:
            pass

        try:
            from mace.calculators import MACECalculator, mace_mp
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 mace-torch 才能使用 --mlip mace。"
                "MACE 必须使用 .venv-mace 环境；请确认该环境已安装 "
                "mace-torch==0.3.16。"
            ) from exc

        device = self._torch_device()
        if self.model:
            path = Path(str(self.model)).expanduser()
            if path.is_file():
                print(
                    f"[MACE] device={device}, model={path}"
                )
                return MACECalculator(
                    model_paths=str(path),
                    device=device,
                    default_dtype="float32",
                )
            print(
                f"[MACE] device={device}, model={self.model} "
                "（首次使用会下载权重）"
            )
            return mace_mp(
                model=str(self.model),
                device=device,
                default_dtype="float32",
            )

        if DEFAULT_MACE_MODEL.is_file():
            print(
                f"[MACE] device={device}, model={DEFAULT_MACE_MODEL} "
                "（MACE-MPA-0 medium）"
            )
            return MACECalculator(
                model_paths=str(DEFAULT_MACE_MODEL),
                device=device,
                default_dtype="float32",
            )

        print(
            f"[MACE] device={device}, model=medium-mpa-0 "
            "（MACE-MPA-0 medium，首次使用会下载权重）"
        )
        return mace_mp(
            model="medium-mpa-0",
            device=device,
            default_dtype="float32",
        )


class OrbPotential(AseCalculatorPotential):
    name = "orb"

    def build_calculator(self):
        try:
            from orb_models.forcefield import pretrained
            from orb_models.forcefield.calculator import ORBCalculator
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 orb-models 才能使用 --mlip orb。"
                "请在项目 .venv 中安装 orb-models==0.5.5。"
            ) from exc

        device = self._torch_device()
        weights_path = None
        if self.model:
            path = Path(str(self.model)).expanduser()
            if path.is_file():
                weights_path = str(path)
            elif str(self.model) not in {
                "orb-v3-direct-20-omat",
                "orb_v3_direct_20_omat",
                "orb-v3-direct-20-omat-20250404",
            }:
                raise PotentialUnavailable(
                    f"无法识别 Orb 模型 {self.model!r}；当前支持 "
                    "orb-v3-direct-20-omat，或直接传 .ckpt 路径"
                )

        if weights_path is None and DEFAULT_ORB_MODEL.is_file():
            weights_path = str(DEFAULT_ORB_MODEL)

        if weights_path:
            print(
                f"[Orb] device={device}, model={weights_path}"
            )
            model = pretrained.orb_v3_direct_20_omat(
                weights_path=weights_path,
                device=device,
                precision="float32-high",
            )
        else:
            print(
                f"[Orb] device={device}, model=orb-v3-direct-20-omat "
                "（首次使用会下载权重）"
            )
            model = pretrained.orb_v3_direct_20_omat(
                device=device,
                precision="float32-high",
            )

        return ORBCalculator(model, device=device)


class GracePotential(AseCalculatorPotential):
    name = "grace"
    default_model = "GRACE-2L-OMAT-large-ft-AM"

    def __init__(self, device="auto", model=None):
        self.requested_device = device
        if device == "auto":
            device = "cpu"
        super().__init__(device=device, model=model)

    def build_calculator(self):
        if self.device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            if self.requested_device == "auto":
                print(
                    "[GRACE] auto -> cpu；如需 TensorFlow GPU，"
                    "请显式使用 --device cuda 并配置 TF CUDA 栈"
                )
            else:
                print("[GRACE] device=cpu")
        else:
            print(f"[GRACE] device={self.device}")

        try:
            from tensorpotential.calculator import TPCalculator, grace_fm
            from tensorpotential.calculator.foundation_models import (
                MODELS_NAME_LIST,
            )
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 tensorpotential 才能使用 --mlip grace。"
                "请在项目 .venv 中安装 tensorpotential。"
            ) from exc

        spec = self.model or self.default_model
        path = Path(str(spec)).expanduser()

        if path.is_dir():
            print(f"[GRACE] model={path}")
            return TPCalculator(model=str(path))

        if path.is_file():
            if path.name.endswith((".tar.gz", ".tgz")):
                model_path = _extract_grace_archive(path)
                print(f"[GRACE] model={model_path}")
                return TPCalculator(model=str(model_path))
            print(f"[GRACE] model={path}")
            return TPCalculator(model=str(path))

        if str(spec) in MODELS_NAME_LIST:
            print(
                f"[GRACE] model={spec} "
                "（首次使用会下载权重）"
            )
            return grace_fm(str(spec))

        raise PotentialUnavailable(
            f"无法识别 GRACE 模型 {spec!r}：请传模型名、"
            "SavedModel 目录，或 .tar.gz 文件"
        )

    def screen(self, structures, batch_size=8):
        from pymatgen.io.ase import AseAtomsAdaptor
        from tensorpotential.calculator import predict_structures

        atoms = [
            AseAtomsAdaptor.get_atoms(structure)
            for structure in structures
        ]
        output = predict_structures(
            atoms,
            self.calculator,
            properties=("energy",),
        )
        energies = output["energy"]
        return [
            (float(energy), float(energy) / len(structure))
            for structure, energy in zip(structures, energies)
        ]


def _extract_grace_archive(path):
    """把 GRACE ``.tar.gz`` 解压到缓存目录并返回模型目录。"""
    import tarfile

    target = Path.home() / ".cache" / "grace" / path.name
    if target.name.endswith(".tar.gz"):
        target = target.with_name(target.name[:-7])
    elif target.name.endswith(".tgz"):
        target = target.with_name(target.name[:-4])

    marker = target / "saved_model.pb"
    if marker.is_file():
        return target

    target.mkdir(parents=True, exist_ok=True)
    try:
        archive = tarfile.open(path, "r:gz")
    except tarfile.TarError as exc:
        raise PotentialUnavailable(
            f"GRACE 压缩包无法读取（可能被加密或已损坏）: {path}"
        ) from exc

    with archive:
        root = target.resolve()
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                raise PotentialUnavailable(
                    f"GRACE 压缩包包含链接成员，已拒绝: {member.name}"
                )
            member_path = (target / member.name).resolve()
            if not member_path.is_relative_to(root):
                raise PotentialUnavailable(
                    f"GRACE 压缩包包含非法路径: {member.name}"
                )
        archive.extractall(target)

    matches = list(target.rglob("saved_model.pb"))
    if not matches:
        raise PotentialUnavailable(
            f"GRACE 压缩包中没有 saved_model.pb: {path}"
        )
    return matches[0].parent


_BACKENDS = {
    "mattersim": MatterSimPotential,
    "mace": MacePotential,
    "chgnet": ChgNetPotential,
    "sevenn": SevenNetPotential,
    "grace": GracePotential,
    "orb": OrbPotential,
}


def create_potential(mlip="mattersim", device="auto", model=None):
    """构建所选后端；``mlip='none'`` 时返回 ``None``。"""
    if mlip in (None, "none"):
        return None
    try:
        backend = _BACKENDS[mlip]
    except KeyError as exc:
        raise ValueError(
            f"未知的 MLIP 后端 {mlip!r}，可选值：{', '.join(MLIP_CHOICES)}"
        ) from exc
    return backend(device=device, model=model)


def make_step_tracked_relaxer(
    potential,
    fmax,
    steps,
    relax_cell,
    optimizer,
    max_natoms_per_batch,
    timeout=0.0,
    progress_every=25,
    label="",
):
    """构建会记录每个结构步数和耗时的 BatchRelaxer。"""
    from mattersim.applications.batch_relax import BatchRelaxer

    class StepTrackedBatchRelaxer(BatchRelaxer):
        def __init__(self, *relaxer_args, **relaxer_kwargs):
            super().__init__(*relaxer_args, **relaxer_kwargs)
            self.max_steps = steps
            self.max_seconds = timeout
            self.progress_every = progress_every
            self.batch_steps = 0
            self.step_counts = {}
            self.start_times = {}
            self.elapsed_seconds = {}
            self.converged_indices = set()
            self.capped_indices = set()
            self.timed_out_indices = set()

        def insert(self, atoms):
            super().insert(atoms)
            index = int(atoms.info["structure_index"])
            self.step_counts.setdefault(index, 0)
            self.start_times.setdefault(index, time.monotonic())

        def step_batch(self):
            active_before = {
                int(opt.atoms.info["structure_index"])
                for opt in self.optimizer_instances
            }

            super().step_batch()
            self.batch_steps += 1

            now = time.monotonic()
            for index in active_before:
                self.step_counts[index] += 1

            remaining = []
            for optimizer_instance in self.optimizer_instances:
                index = int(optimizer_instance.atoms.info["structure_index"])

                timed_out = (
                    self.max_seconds > 0
                    and now - self.start_times[index] >= self.max_seconds
                )
                if timed_out:
                    self.timed_out_indices.add(index)

                if self.step_counts[index] >= self.max_steps or timed_out:
                    self.capped_indices.add(index)
                    self.elapsed_seconds[index] = now - self.start_times[index]
                else:
                    remaining.append(optimizer_instance)

            remaining_indices = {
                int(opt.atoms.info["structure_index"]) for opt in remaining
            }
            for index in active_before - remaining_indices:
                if index in self.capped_indices or index in self.timed_out_indices:
                    continue
                self.converged_indices.add(index)
                self.elapsed_seconds[index] = now - self.start_times[index]

            self.optimizer_instances = remaining
            self.is_active_instance = [True] * len(remaining)
            self.finished = not remaining

            if self.progress_every and self.step_counts:
                done = len(self.converged_indices) + len(self.capped_indices)
                if self.batch_steps % self.progress_every == 0:
                    print(
                        f"[MatterSim{' ' + label if label else ''}] "
                        f"batch={self.batch_steps} "
                        f"active={len(remaining)} done={done} "
                        f"max_steps={max(self.step_counts.values())}",
                        flush=True,
                    )

        def relax_atoms(self, atoms_list):
            self.step_counts = {}
            self.start_times = {}
            self.elapsed_seconds = {}
            self.converged_indices = set()
            self.capped_indices = set()
            self.timed_out_indices = set()
            self.total_converged = 0
            self.finished = False
            self.batch_steps = 0
            return super().relax(atoms_list)

    return StepTrackedBatchRelaxer(
        potential=potential,
        optimizer=optimizer,
        filter="EXPCELLFILTER" if relax_cell else None,
        fmax=fmax,
        max_natoms_per_batch=max_natoms_per_batch,
    )

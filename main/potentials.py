"""Machine-learning interatomic potential (MLIP) backends.

The structure-generation pipeline only depends on the small ``BasePotential``
interface, so adding a new optimizer backend does not require touching
``generate_stru.py``.  MatterSim keeps its native batch relaxer; the other
backends share :class:`AseCalculatorPotential`, which implements screening
and relaxation on top of an ASE calculator.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path


class PotentialUnavailable(RuntimeError):
    """The requested MLIP backend cannot be used in this environment."""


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


def resolve_device(device="auto"):
    """Resolve ``auto`` to an actually available torch device."""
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
    """Validate a model argument for backends that load pickle checkpoints.

    Only preset model names or existing local files are accepted.  Loading a
    local checkpoint is equivalent to executing its pickle payload, so the
    caller is warned to use trusted files only.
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
    """Stable model identity used by the ML-result fingerprint."""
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
    """Minimal interface every MLIP backend must implement."""

    name = "base"

    def screen(self, structures, batch_size=8):
        """Return ``(energy, energy_per_atom)`` for each structure."""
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
        """Return one result dict per input structure."""
        raise NotImplementedError


class MatterSimPotential(BasePotential):
    """MatterSim MLP backend (single-point screening + batch relaxation)."""

    name = "mattersim"

    def __init__(self, device="auto", model=None):
        try:
            from mattersim.forcefield.potential import Potential
        except ImportError as exc:
            raise PotentialUnavailable(
                "需要 mattersim 才能进行筛选/弛豫。请安装 mattersim，"
                "或使用 --mlip none / --no-relax 只生成结构。"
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
    """Shared ASE-calculator backend for non-MatterSim MLIPs.

    Subclasses only implement ``build_calculator``; screening and relaxation
    use the same ASE code path and therefore report identical result fields.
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
                net = CHGNet.load(name)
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
            # CHGNet returns energy in eV/atom; the pipeline stores total eV
            # plus eV/atom, so convert explicitly here.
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

    def build_calculator(self):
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
    """Extract a GRACE ``.tar.gz`` into the GRACE cache and return its dir."""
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
    """Build the selected backend, or return ``None`` for ``mlip='none'``."""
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
    """Build a BatchRelaxer that records per-structure step/time statistics."""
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

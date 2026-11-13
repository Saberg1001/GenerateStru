"""可选 MLIP 后端的解释器选择。

一次任务只使用一个 MLIP 后端。多数后端位于项目 ``.venv``；
MACE 需要独立环境，因为它固定 ``e3nn==0.4.4``，而 MatterSim 需要
``e3nn>=0.5.0``。Orb 现在与主环境共用（主环境 torch >=2.6）。
GRACE 可以使用可选的 ``.venv-grace``（TensorFlow CUDA 12 栈），
否则回退主环境并用 CPU 运行 TensorFlow。入口脚本会在加载模型前调用
``ensure_mlip_env``，确保整次运行都发生在能导入所选后端的解释器中。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
MACE_PYTHON = PROJECT_ROOT / ".venv-mace" / "bin" / "python"
GRACE_PYTHON = PROJECT_ROOT / ".venv-grace" / "bin" / "python"

try:
    from potentials import MLIP_CHOICES
except ImportError:  # imported as main.mlip_env
    try:
        from main.potentials import MLIP_CHOICES
    except ImportError:
        MLIP_CHOICES = (
            "mattersim", "mace", "chgnet", "sevenn", "grace", "orb", "none"
        )

MLIP_PYTHON = {
    name: DEFAULT_PYTHON for name in MLIP_CHOICES if name != "none"
}
MLIP_PYTHON.update({"mace": MACE_PYTHON, "grace": GRACE_PYTHON})


def resolve_mlip_python(mlip, default=None):
    """返回应该运行 ``mlip`` 的解释器。

    ``MLIP_PYTHON_<NAME>`` 可覆盖内置映射。若映射环境不存在，则回退到
    ``default``（或当前解释器），以便后端抛出更明确的缺少依赖错误。
    """
    fallback = str(default or sys.executable)
    if mlip in (None, "none"):
        return fallback

    override = os.environ.get(f"MLIP_PYTHON_{str(mlip).upper()}")
    if override:
        return override

    path = MLIP_PYTHON.get(str(mlip))
    if path is not None and path.is_file():
        return str(path)
    return fallback


def ensure_mlip_env(mlip) -> None:
    """在 ``mlip`` 对应的解释器下重新执行当前脚本。

    当前解释器已经正确，或 ``mlip='none'`` / ``None`` 时不做处理。
    """
    if mlip in (None, "none"):
        return

    target = resolve_mlip_python(mlip)
    # 这里不要用 Path.resolve()：virtualenv 的 ``bin/python`` 通常是指向
    # 同一个基础解释器的符号链接，解析后会让不同环境被误判为相同。
    if Path(target).absolute() == Path(sys.executable).absolute():
        return

    print(f"[MLIP] switching to {mlip} environment: {target}", flush=True)
    os.execv(target, [target, *sys.argv])

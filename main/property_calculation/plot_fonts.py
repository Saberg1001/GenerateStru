#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 matplotlib 图表定位并启用中文字体。"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional

FONT_URL = (
    "https://github.com/notofonts/noto-cjk/raw/main/"
    "Sans/SubsetOTF/SC/NotoSansSC-Regular.otf"
)
CACHE_DIR = Path.home() / ".cache" / "generate-stru" / "fonts"
FONT_NAME = "NotoSansSC-Regular.otf"


def _candidates() -> list[Path]:
    paths: list[Path] = []
    explicit = os.environ.get("CJK_FONT_PATH")
    if explicit:
        paths.append(Path(explicit).expanduser())
    paths.append(Path(__file__).resolve().parent / "assets" / "fonts" / FONT_NAME)
    paths.append(Path(__file__).resolve().parent.parent.parent / "assets" / "fonts" / FONT_NAME)
    paths.append(CACHE_DIR / FONT_NAME)
    return paths


def ensure_cjk_font(download: bool = True) -> Optional[Path]:
    for path in _candidates():
        if path.is_file() and path.stat().st_size > 0:
            return path
    if not download or os.environ.get("CJK_FONT_DISABLE_DOWNLOAD"):
        return None
    target = CACHE_DIR / FONT_NAME
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  [字体] 首次运行，下载中文字体到 {target}")
        urllib.request.urlretrieve(FONT_URL, target)
    except Exception as exc:
        print(f"  [字体] 下载失败: {exc}")
        return None
    return target if target.is_file() and target.stat().st_size > 0 else None


def use_cjk_font() -> bool:
    path = ensure_cjk_font()
    if path is None:
        return False
    try:
        import matplotlib
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(path))
        name = font_manager.FontProperties(fname=str(path)).get_name()
        matplotlib.rcParams["font.family"] = [name, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception as exc:
        print(f"  [字体] 启用失败: {exc}")
        return False
    return True

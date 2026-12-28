"""dataset.py — UIEB 配对数据集读取。

UIEB 下载解压后的常见结构：
    UIEB/
      raws/        或 raw-890/        原始水下图（890）
      references/  或 reference-890/  参考图（890）
      challenging/ 或 challenging-60/ 挑战集（60，无参考）

文件名可能带 _real / _ref 后缀，本模块用「主名」配对（去掉后缀后匹配）。
目录名已按实际下载（2026-12-27 实测）：raw-890 / reference-890 / challenging-60。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

ALIASES = {
    "raws": ["raws", "raw-890", "raw", "input", "inputs"],
    "references": ["references", "reference-890", "reference", "ref", "gt"],
    "challenging": ["challenging", "challenging-60", "challenge"],
}

_SUFFIX_RE = re.compile(r"(_real|_ref|_raw|_reference|_gt)$", flags=re.I)


def stem_key(p: Path) -> str:
    """把 a_real.png / a_ref.png / a.png 归一成同一个 key。"""
    return _SUFFIX_RE.sub("", p.stem)


def list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def find_dir(root: Path, kind: str) -> Path | None:
    """在 root 下找 raws / references / challenging 目录（兼容几种命名）。"""
    names = ALIASES[kind]
    for name in names:
        p = root / name
        if p.is_dir():
            return p
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() in names:
            return p
    return None


@dataclass(frozen=True)
class Pair:
    name: str
    raw: Path
    ref: Path


def paired_items(root: str | Path) -> list[Pair]:
    """返回 (raw, ref) 成对列表，按 name 排序。"""
    root = Path(root)
    raw_dir = find_dir(root, "raws")
    ref_dir = find_dir(root, "references")
    if raw_dir is None or ref_dir is None:
        children = [p.name for p in root.iterdir()] if root.exists() else "(root 不存在)"
        raise FileNotFoundError(f"在 {root} 下找不到 raws/references 目录；实际: {children}")
    refs = {stem_key(p): p for p in list_images(ref_dir)}
    out: list[Pair] = []
    for p in list_images(raw_dir):
        key = stem_key(p)
        if key in refs:
            out.append(Pair(key, p, refs[key]))
    return out


def challenging_items(root: str | Path) -> list[Path]:
    root = Path(root)
    d = find_dir(root, "challenging")
    if d is None:
        return []
    return list_images(d)
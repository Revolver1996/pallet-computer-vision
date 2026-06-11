#!/usr/bin/env python3
"""
FILE: src/tools/dirty_benchmark.py

Generatore di "dirty benchmark" a partire da immagini reali.
Crea varianti:
- motion blur (simula vibrazione/movimento)
- gaussian noise (sensore/ISO)
- low-light + gamma
- jpeg artifacts (compressione)
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
import random

import cv2
import numpy as np


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DirtyBenchmarkConfig:
    seed: int = 1

    # motion blur
    motion_lengths: Tuple[int, ...] = (7, 11, 15)
    motion_angles: Tuple[int, ...] = (0, 15, 30, 45, 60, 75, 90)

    # noise
    noise_sigmas: Tuple[float, ...] = (5.0, 10.0, 18.0)  # su [0..255]

    # low light
    lowlight_gain: Tuple[float, ...] = (0.6, 0.45, 0.35)
    gamma_values: Tuple[float, ...] = (1.2, 1.4, 1.6)

    # jpeg
    jpeg_qualities: Tuple[int, ...] = (70, 50, 35)


def list_images(in_dir: Path) -> List[Path]:
    files = []
    for p in in_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            files.append(p)
    return sorted(files)


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    # rotate
    center = (length / 2, length / 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k_sum = float(k.sum())
    if k_sum > 0:
        k /= k_sum
    return k


def apply_motion_blur(bgr: np.ndarray, length: int, angle: float) -> np.ndarray:
    k = _motion_kernel(length, angle)
    return cv2.filter2D(bgr, -1, k)


def apply_noise(bgr: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0.0, sigma, bgr.shape).astype(np.float32)
    out = bgr.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_lowlight(bgr: np.ndarray, gain: float, gamma: float) -> np.ndarray:
    x = bgr.astype(np.float32) / 255.0
    x = x * gain
    x = np.clip(x, 0.0, 1.0)
    # gamma correction
    x = np.power(x, gamma)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def apply_jpeg(bgr: np.ndarray, quality: int) -> np.ndarray:
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, buf = cv2.imencode(".jpg", bgr, encode_param)
    if not ok:
        return bgr
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else bgr


class DirtyBenchmarkMaker:
    def __init__(self, cfg: DirtyBenchmarkConfig = DirtyBenchmarkConfig()):
        self.cfg = cfg
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    def _save(self, out_path: Path, bgr: np.ndarray) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), bgr)

    def build(self, in_dir: Path, out_dir: Path) -> None:
        imgs = list_images(in_dir)
        if not imgs:
            raise FileNotFoundError(f"Nessuna immagine trovata in: {in_dir}")

        # Copia clean
        for src in imgs:
            rel = src.relative_to(in_dir)
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            self._save(out_dir / "__clean" / rel.with_suffix(".jpg"), bgr)

        # Motion blur
        for length in self.cfg.motion_lengths:
            for angle in self.cfg.motion_angles:
                for src in imgs:
                    rel = src.relative_to(in_dir)
                    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    out = apply_motion_blur(bgr, length=length, angle=angle)
                    self._save(out_dir / f"__motion_L{length}_A{angle}" / rel.with_suffix(".jpg"), out)

        # Noise
        for sigma in self.cfg.noise_sigmas:
            for src in imgs:
                rel = src.relative_to(in_dir)
                bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                out = apply_noise(bgr, sigma=float(sigma))
                self._save(out_dir / f"__noise_S{int(sigma)}" / rel.with_suffix(".jpg"), out)

        # Low light
        for gain in self.cfg.lowlight_gain:
            for gamma in self.cfg.gamma_values:
                for src in imgs:
                    rel = src.relative_to(in_dir)
                    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    out = apply_lowlight(bgr, gain=float(gain), gamma=float(gamma))
                    self._save(out_dir / f"__lowlight_G{gain}_Y{gamma}" / rel.with_suffix(".jpg"), out)

        # JPEG artifacts
        for q in self.cfg.jpeg_qualities:
            for src in imgs:
                rel = src.relative_to(in_dir)
                bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                out = apply_jpeg(bgr, quality=int(q))
                self._save(out_dir / f"__jpeg_Q{q}" / rel.with_suffix(".jpg"), out)

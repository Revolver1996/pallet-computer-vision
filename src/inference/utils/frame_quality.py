#!/usr/bin/env python3
"""
FILE: src/inference/utils/frame_quality.py

Misure di qualità frame e "gating" per vibrazioni:
- Varianza del Laplaciano (blur score)
- Opzionale: luminanza media (low-light)
- Regole per decidere se eseguire inferenza / loggare
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import cv2
import numpy as np


@dataclass
class QualityMetrics:
    blur_var: float
    mean_luma: float
    std_luma: float


class FrameQuality:
    """
    Calcola metriche cheap per capire se il frame è "mosso/sporco".

    blur_var: varianza del Laplaciano -> più alto = più nitido
    mean_luma/std_luma: per capire se scena è troppo buia o piatta
    """

    def __init__(self, resize_to: Tuple[int, int] = (320, 320)):
        self.resize_to = resize_to

    def compute(self, bgr: np.ndarray) -> QualityMetrics:
        small = cv2.resize(bgr, self.resize_to, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        blur_var = float(lap.var())

        mean_luma = float(gray.mean())
        std_luma = float(gray.std())

        return QualityMetrics(blur_var=blur_var, mean_luma=mean_luma, std_luma=std_luma)


@dataclass
class QualityGateConfig:
    """
    Regole pragmatiche
    - blur_min: sotto questa soglia è molto mosso/sfocato
    - luma_min: troppo buio
    - std_min: immagine "piatta" (nebbia/overexposed/low contrast)
    """
    blur_min: float = 60.0
    luma_min: float = 25.0
    std_min: float = 8.0


class QualityGate:
    """
    Decide se:
    - fare inferenza (o saltarla)
    - loggare (utile se vuoi evitare log "spazzatura")
    """

    def __init__(self, cfg: QualityGateConfig = QualityGateConfig()):
        self.cfg = cfg

    def allow_inference(self, qm: QualityMetrics) -> bool:
        if qm.blur_var < self.cfg.blur_min:
            return False
        if qm.mean_luma < self.cfg.luma_min:
            return False
        if qm.std_luma < self.cfg.std_min:
            return False
        return True

    def as_dict(self, qm: QualityMetrics) -> Dict[str, float]:
        return {"blur_var": qm.blur_var, "mean_luma": qm.mean_luma, "std_luma": qm.std_luma}

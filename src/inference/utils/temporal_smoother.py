#!/usr/bin/env python3
"""
FILE: src/inference/utils/temporal_smoother.py

Stabilizzazione "logica" delle detection tra frame (anti-vibrazione):
- Smoothing dei bbox con EMA (exponential moving average)
- Associamento semplice per IoU (non tracking pesante)

Funziona bene per:
- ridurre saltellamenti
- ridurre falsi positivi intermittenti (se aggiungi "min_hits")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np




def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = max(1, area_a + area_b - inter)
    return float(inter / union)


@dataclass
class Track:
    bbox: np.ndarray  # float xyxy
    conf: float
    hits: int
    age: int


@dataclass
class TemporalSmootherConfig:
    alpha: float = 0.6          # EMA: 0.6 = abbastanza stabile
    iou_match: float = 0.2      # matching tra frame
    max_age: int = 10           # dopo quanti frame senza match si elimina
    min_hits: int = 2           # appare solo dopo N hit consecutive (anti falsi positivi)


class TemporalSmoother:
    """
    Applica smoothing su una lista di detection YOLO-like:
      det = {"bbox": (x1,y1,x2,y2), "conf": float, ...}

    Ritorna una lista simile, ma con bbox stabilizzati e filtrati.
    """

    def __init__(self, cfg: TemporalSmootherConfig = TemporalSmootherConfig()):
        self.cfg = cfg
        self.tracks: List[Track] = []

    def reset(self) -> None:
        self.tracks = []

    def update(self, dets: List[Dict]) -> List[Dict]:
        # invecchia
        for t in self.tracks:
            t.age += 1

        used_det = set()

        # match tracks->dets (greedy)
        for ti, t in enumerate(self.tracks):
            best_j = None
            best_iou = 0.0
            for j, d in enumerate(dets):
                if j in used_det:
                    continue
                tb = t.bbox
                tb_int: Tuple[int, int, int, int] = (
                    int(tb[0]),
                    int(tb[1]),
                    int(tb[2]),
                    int(tb[3]),
                )
                biou = iou_xyxy(tb_int, d["bbox"])
                if biou > best_iou:
                    best_iou = biou
                    best_j = j

            if best_j is not None and best_iou >= self.cfg.iou_match:
                d = dets[best_j]
                used_det.add(best_j)

                new_bbox = np.array(d["bbox"], dtype=np.float32)
                t.bbox = self.cfg.alpha * t.bbox + (1.0 - self.cfg.alpha) * new_bbox
                t.conf = float(d.get("conf", t.conf))
                t.hits += 1
                t.age = 0

        # crea nuovi track per det rimaste
        for j, d in enumerate(dets):
            if j in used_det:
                continue
            self.tracks.append(
                Track(
                    bbox=np.array(d["bbox"], dtype=np.float32),
                    conf=float(d.get("conf", 0.0)),
                    hits=1,
                    age=0,
                )
            )

        # rimuovi vecchi
        self.tracks = [t for t in self.tracks if t.age <= self.cfg.max_age]

        # output: solo track "stabili"
        out = []
        for t in self.tracks:
            if t.hits < self.cfg.min_hits:
                continue
            x1, y1, x2, y2 = t.bbox
            out.append({
                "bbox": (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                "conf": float(t.conf),
            })
        return out

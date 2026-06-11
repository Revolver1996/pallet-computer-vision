# ======================================
# FILE: src/inference/video_stabilizer.py
# ======================================
from __future__ import annotations

import cv2
import numpy as np
from collections import deque
from typing import Deque, Optional


class VideoStabilizer:
    """
    Stabilizzatore "light" per Raspberry:
    - calcola trasformazione affine tra frame consecutivi usando optical flow
    - media le ultime trasformazioni per ridurre jitter

    Ottimizzazioni incluse:
    - tracking su immagine ridotta (downscale) per ridurre costo CPU
    - aggiornamento trasformazione ogni N frame (frame_skip)
    """

    def __init__(self,
                 smoothing_radius: int = 30,
                 max_corners: int = 120,
                 downscale: float = 0.5,
                 frame_skip: int = 1):
        self.smoothing_radius = int(smoothing_radius)
        self.max_corners = int(max_corners)
        self.downscale = float(downscale)
        self.frame_skip = int(frame_skip)

        self.transforms: Deque[np.ndarray] = deque(maxlen=self.smoothing_radius)
        self.prev_gray: Optional[np.ndarray] = None
        self._counter = 0

        # ultima trasformazione valida (fallback quando saltiamo frame o tracking fallisce)
        self._last_m = np.eye(2, 3, dtype=np.float32)

    def stabilize(self, frame: np.ndarray) -> np.ndarray:
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        if self.prev_gray is None:
            self.prev_gray = gray_full
            return frame

        # [OPT] aggiorna stima solo ogni N frame
        self._counter += 1
        if self.frame_skip > 1 and (self._counter % self.frame_skip != 0):
            return cv2.warpAffine(frame, self._last_m, (w, h))

        # [OPT] downscale per optical flow
        if 0 < self.downscale < 1.0:
            gray = cv2.resize(gray_full, (0, 0), fx=self.downscale, fy=self.downscale,
                              interpolation=cv2.INTER_LINEAR)
            prev = cv2.resize(self.prev_gray, (0, 0), fx=self.downscale, fy=self.downscale,
                              interpolation=cv2.INTER_LINEAR)
        else:
            gray = gray_full
            prev = self.prev_gray

        pts_prev = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=30
        )
        if pts_prev is None:
            self.prev_gray = gray_full
            return cv2.warpAffine(frame, self._last_m, (w, h))

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            prev, gray, pts_prev, None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        idx = status.flatten() == 1
        pts_prev = pts_prev[idx]
        pts_curr = pts_curr[idx]

        if len(pts_prev) < 10:
            self.prev_gray = gray_full
            return cv2.warpAffine(frame, self._last_m, (w, h))

        # [OPT] estimateAffinePartial2D è spesso più stabile (rot+trans+scale, no shear)
        m, _ = cv2.estimateAffinePartial2D(pts_prev, pts_curr)
        if m is None:
            m = self._last_m

        # se abbiamo lavorato in downscale, la trasformazione resta valida (affine) anche a full-res
        self.transforms.append(m.astype(np.float32))
        avg_m = np.mean(np.stack(list(self.transforms), axis=0), axis=0).astype(np.float32)

        stabilized = cv2.warpAffine(frame, avg_m, (w, h))
        self.prev_gray = gray_full
        self._last_m = avg_m
        return stabilized

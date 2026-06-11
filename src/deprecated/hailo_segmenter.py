# ==============================
# FILE: src/inference/hailo_segmenter.py
# YOLOv8-seg con Picamera2 Hailo
# ==============================

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from src.inference.hailo_picamera_runner import HailoPicameraConfig, HailoPicameraRunner
from src.inference.yolov8_postprocess import postprocess_yolov8_seg


class HailoSegmenter:
    """YOLOv8-seg con Picamera2 Hailo wrapper."""

    def __init__(
            self,
            hef_path: str,
            conf_thresh: float = 0.25,
            device_id: Optional[str] = None,  # non usato, per compatibilità
            input_size: Optional[Tuple[int, int]] = (960, 960),
            pull_timeout_ms: int = 2000,  # non usato, per compatibilità
    ):
        self.conf_thresh = conf_thresh
        self.input_size = input_size
        self.runner = HailoPicameraRunner(
            HailoPicameraConfig(
                hef_path=hef_path,
                input_size=input_size,
            )
        )

    def infer(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        tensors = self.runner.infer_raw(frame_bgr)
        if not tensors:
            return []

        dets = postprocess_yolov8_seg(
            tensors,
            input_hw=self.input_size,
            conf_thresh=self.conf_thresh
        )
        return dets

    def close(self) -> None:
        close()

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .gst_hailo_backend import GstHailoConfig, GstHailoRunner, default_yolo_postprocess_so


@dataclass
class HailoDetectorConfig:
    hef_path: str
    # TAPPAS postprocess shared-object that decodes YOLO outputs into detections metadata.
    postprocess_so: Optional[str] = None
    # Function name inside the .so (depends on installed TAPPAS build).
    postprocess_function: str = "yolov5"

    device_id: Optional[str] = None
    input_size: Optional[Tuple[int, int]] = (960, 960)
    pull_timeout_ms: int = 2000


class HailoDetector:
    """
    Wrapper used by the rest of the project.
    Returns detections in dict format:
        {"bbox": (x1,y1,x2,y2), "conf": float, "class_id": int, "label": str}
    """

    def __init__(self, cfg: HailoDetectorConfig):
        so = cfg.postprocess_so or default_yolo_postprocess_so()
        if not so:
            raise FileNotFoundError(
                "Could not locate a YOLO postprocess .so.\n"
                "Expected something like: /usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_post.so\n"
                "Install TAPPAS (e.g. hailo-tappas-core) or provide --postprocess-so in code/CLI."
            )

        self._runner = GstHailoRunner(
            GstHailoConfig(
                hef_path=cfg.hef_path,
                postprocess_so=so,
                postprocess_function=cfg.postprocess_function,
                device_id=cfg.device_id,
                input_size=cfg.input_size,
                pull_timeout_ms=cfg.pull_timeout_ms,
                model_expects_rgb=True,
            )
        )

    def infer(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        return self._runner.infer(frame_bgr)

    def close(self) -> None:
        self._runner.close()

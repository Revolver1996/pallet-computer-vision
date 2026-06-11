# ==============================
# FILE: src/inference/hailort_runner.py
# Inferenza con HailoRT API basso livello (v4.x compatible)
# ==============================

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    from hailo_platform import (
        HEF,
        VDevice,
        ConfigureParams,
    )
except Exception as e:
    raise ImportError(
        "Missing hailo_platform. Ensure hailort Python package is installed."
    ) from e

import cv2


@dataclass
class HailoRTConfig:
    hef_path: str
    device_id: Optional[str] = None
    input_size: Tuple[int, int] = (960, 960)


class HailoRTRunner:
    """Inferenza diretta con HailoRT low-level API"""

    def __init__(self, cfg: HailoRTConfig):
        self.cfg = cfg
        if not Path(cfg.hef_path).exists():
            raise FileNotFoundError(f"HEF not found: {cfg.hef_path}")

        print(f"[HailoRT] Loading HEF: {cfg.hef_path}")

        # Carica HEF
        self.hef = HEF(cfg.hef_path)

        # Crea VDevice
        params = VDevice.create_params()
        if cfg.device_id:
            params.device_ids = [cfg.device_id]

        self.vdevice = VDevice(params)

        # Configura network group
        network_groups = self.vdevice.configure(self.hef)
        self.network_group = network_groups[0]

        # Get input/output info
        self.input_vstream_infos = self.hef.get_input_vstream_infos()
        self.output_vstream_infos = self.hef.get_output_vstream_infos()

        print(f"[HailoRT] Input vstreams: {[info.name for info in self.input_vstream_infos]}")
        print(f"[HailoRT] Output vstreams: {[info.name for info in self.output_vstream_infos]}")

        # Store per riuso
        self.input_name = self.input_vstream_infos[0].name
        self.output_names = [info.name for info in self.output_vstream_infos]

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Preprocess: letterbox + BGR->RGB"""
        h, w = frame_bgr.shape[:2]
        target_h, target_w = self.cfg.input_size

        # Letterbox resize
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            borderType=cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        # BGR -> RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        return rgb.astype(np.uint8)

    def infer_raw(self, frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """Inferenza con vstreams diretti"""
        # Preprocess
        input_data = self.preprocess(frame_bgr)

        print(f"[HailoRT] Input data shape: {input_data.shape}, dtype: {input_data.dtype}")

        # Crea vstreams
        input_vstreams_params = self.network_group.make_input_vstream_params(
            quantized=True, format_type=1  # 1 = HAILO_FORMAT_TYPE_AUTO
        )
        output_vstreams_params = self.network_group.make_output_vstream_params(
            quantized=True, format_type=1
        )

        # Inferenza con context manager
        with self.network_group.activate():
            with self.network_group.create_input_vstreams(input_vstreams_params) as input_vstreams, \
                    self.network_group.create_output_vstreams(output_vstreams_params) as output_vstreams:
                # Write input
                input_vstreams[0].send(input_data)

                # Read outputs
                output_dict = {}
                for out_vstream in output_vstreams:
                    output_data = out_vstream.recv()
                    output_dict[out_vstream.name] = np.array(output_data)

        print(f"[HailoRT] Output keys: {list(output_dict.keys())}")
        for k, v in output_dict.items():
            print(f"[HailoRT] {k}: shape={v.shape}, dtype={v.dtype}")

        return output_dict

    def close(self) -> None:
        print("[HailoRT] Closing...")

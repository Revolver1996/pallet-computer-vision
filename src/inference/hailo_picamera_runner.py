#!/usr/bin/env python3
"""
FILE: src/inference/hailo_picamera_runner.py
Inferenza con HailoRT nativo (controllo completo sui layer names)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import cv2

try:
    from hailo_platform import (
        HEF,
        FormatType,
        VDevice,
        InferVStreams,
        InputVStreamParams,
        OutputVStreamParams,
    )
except ImportError as e:
    raise ImportError(
        "Missing hailo_platform. Install HailoRT Python bindings:\n"
        "  pip install hailort\n"
    ) from e


@dataclass
class HailoPicameraConfig:
    hef_path: str
    input_size: Tuple[int, int] = (640, 640)


class HailoPicameraRunner:
    """
    Inferenza con HailoRT nativo
    Gestisce correttamente i nomi dei layer output
    """

    def __init__(
        self,
        cfg: HailoPicameraConfig,
        vdevice: Optional[VDevice] = None,
        network_group = None,  # ✅ NUOVO
        hef = None  # ✅ NUOVO
    ):
        self.cfg = cfg
        hef_path = Path(cfg.hef_path)

        if not hef_path.exists():
            raise FileNotFoundError(f"HEF not found: {hef_path}")

        print(f"[HailoRT] Loading HEF: {hef_path}")

        # ✅ Usa HEF passato O caricalo
        if hef is not None:
            print(f"[HailoRT] Using pre-loaded HEF")
            self.hef = hef
            self.owns_hef = False
        else:
            print(f"[HailoRT] Loading HEF...")
            self.hef = HEF(str(hef_path))
            self.owns_hef = True

        # ✅ Usa VDevice passato O creane uno
        if vdevice is not None:
            print(f"[HailoRT] Using shared VDevice")
            self.device = vdevice
            self.owns_device = False
        else:
            print(f"[HailoRT] Creating new VDevice")
            self.device = VDevice()
            self.owns_device = True

        # ✅ Usa network_group passato O configuralo
        if network_group is not None:
            print(f"[HailoRT] Using pre-configured network group")
            self.network_group = network_group
            self.owns_network_group = False
        else:
            print(f"[HailoRT] Configuring network group...")
            network_groups = self.device.configure(self.hef)
            self.network_group = network_groups[0]
            self.owns_network_group = True

        print(f"[HailoRT] Network group configured")

        # Get input/output vstream params
        self.input_vstreams_params = InputVStreamParams.make_from_network_group(
            self.network_group,
            quantized=False,
            format_type=FormatType.UINT8
        )
        self.output_vstreams_params = OutputVStreamParams.make_from_network_group(
            self.network_group,
            quantized=False,
            format_type=FormatType.FLOAT32
        )

        # Get input shape from HEF vstream infos
        input_vstream_infos = self.hef.get_input_vstream_infos()
        if not input_vstream_infos:
            raise RuntimeError("No input vstream infos found in HEF")

        input_info = input_vstream_infos[0]
        input_shape = input_info.shape

        self.model_h = input_shape[0]
        self.model_w = input_shape[1]
        self.model_c = input_shape[2]

        print(f"[HailoRT] Input shape: {self.model_h}x{self.model_w}x{self.model_c}")

        # Print output layer names
        output_vstream_infos = self.hef.get_output_vstream_infos()
        print(f"[HailoRT] Output layers:")
        for info in output_vstream_infos:
            print(f"  - {info.name}: shape={info.shape}")

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Preprocess: letterbox resize + BGR->RGB
        """
        h, w = frame_bgr.shape[:2]

        # Letterbox resize (maintain aspect ratio)
        scale = min(self.model_w / w, self.model_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to model size
        pad_w = self.model_w - new_w
        pad_h = self.model_h - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            borderType=cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        # BGR -> RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        return rgb.astype(np.uint8)

    def infer_raw(self, frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Inferenza e ritorna tensori raw con nomi originali HEF
        """
        # Preprocess
        input_data = self.preprocess(frame_bgr)

        # Aggiungi dimensione batch (1, H, W, C)
        input_data = np.expand_dims(input_data, axis=0)

        # Prepare input dict
        input_name = list(self.input_vstreams_params.keys())[0]
        input_dict = {input_name: input_data}

        # ✅ ATTIVA IL NETWORK GROUP PRIMA DELL'INFERENZA
        with self.network_group.activate():
            # Run inference with vstreams
            with InferVStreams(
                    self.network_group,
                    self.input_vstreams_params,
                    self.output_vstreams_params
            ) as infer_pipeline:
                output_dict = infer_pipeline.infer(input_dict)

        # Rimuovi dimensione batch dagli output (1, H, W, C) → (H, W, C)
        for k, v in output_dict.items():
            if isinstance(v, np.ndarray) and v.ndim == 4:
                output_dict[k] = v[0]

        # Debug output
        print(f"[HailoRT] Inference complete. Output keys: {list(output_dict.keys())}")
        for k, v in output_dict.items():
            if isinstance(v, np.ndarray):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}, range=[{v.min()}, {v.max()}]")

        return output_dict

    def close(self) -> None:
        """Cleanup resources"""
        print("[HailoRT] Releasing resources...")
        try:
            if hasattr(self, 'network_group') and self.network_group is not None:
                pass

            if hasattr(self, 'device') and self.device is not None and self.owns_device:
                pass
        except Exception as e:
            print(f"[HailoRT] Warning during cleanup: {e}")

        print("[HailoRT] Closed")

    def __del__(self):
        """Destructor"""
        try:
            self.close()
        except:
            pass

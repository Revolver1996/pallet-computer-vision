# ==============================
# FILE: src/inference/gst_hailo_raw_backend.py
# Backend con tensori raw (senza hailopython/hailofilter)
# ==============================

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import gi

    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
except Exception as e:
    raise ImportError("Missing GStreamer") from e

try:
    import hailo
except Exception as e:
    raise ImportError("Missing hailo Python module") from e

Gst.init(None)


@dataclass
class GstHailoRawConfig:
    hef_path: str
    device_id: Optional[str] = None
    input_size: Optional[Tuple[int, int]] = (960, 960)
    pull_timeout_ms: int = 2000
    fps: int = 30


class GstHailoRawRunner:
    """
    Pipeline semplificata: appsrc -> hailonet -> appsink
    Legge tensori raw e fa postprocess in Python.
    """

    def __init__(self, cfg: GstHailoRawConfig):
        self.cfg = cfg
        if not Path(cfg.hef_path).exists():
            raise FileNotFoundError(f"HEF not found: {cfg.hef_path}")

        self.pipeline: Optional[Gst.Pipeline] = None
        self.appsrc: Optional[Gst.Element] = None
        self.appsink: Optional[Gst.Element] = None
        self.frame_idx = 0
        self.started_playing = False
        self._build_pipeline()

    def _build_pipeline(self) -> None:
        hef = str(Path(self.cfg.hef_path).resolve())
        device_prop = f" device-id={self.cfg.device_id}" if self.cfg.device_id else ""

        pipeline_str = (
            f"appsrc name=src is-live=true block=true do-timestamp=true format=time ! "
            f"queue max-size-buffers=2 ! "
            f"videoconvert ! videoscale ! videorate ! "
            f"video/x-raw,framerate={self.cfg.fps}/1 ! "
            f"hailonet hef-path={hef}{device_prop} batch-size=1 is-active=true ! "
            f"queue max-size-buffers=2 ! "
            f"appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true"
        )

        pipeline = Gst.parse_launch(pipeline_str)
        if not isinstance(pipeline, Gst.Pipeline):
            raise RuntimeError("Failed to build Gst.Pipeline")

        self.pipeline = pipeline
        self.appsrc = pipeline.get_by_name("src")
        self.appsink = pipeline.get_by_name("sink")

        if self.appsrc is None or self.appsink is None:
            raise RuntimeError("Failed to get appsrc/appsink")

        ret = self.pipeline.set_state(Gst.State.PAUSED)
        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Failed to set pipeline to PAUSED")

        if self.cfg.input_size is not None:
            w, h = self.cfg.input_size
            self._set_appsrc_caps(w, h)

    def _set_appsrc_caps(self, w: int, h: int) -> None:
        assert self.appsrc is not None
        caps = Gst.Caps.from_string(
            f"video/x-raw,format=RGB,width={w},height={h},framerate={self.cfg.fps}/1"
        )
        self.appsrc.set_property("caps", caps)

    def _ensure_ready_and_playing(self, frame: np.ndarray) -> None:
        assert self.pipeline is not None
        if self.cfg.input_size is None:
            h, w = frame.shape[:2]
            self._set_appsrc_caps(w, h)

        if not self.started_playing:
            ret = self.pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError("Failed to set pipeline to PLAYING")
            self.started_playing = True

    @staticmethod
    def _np_to_gst_buffer(frame: np.ndarray) -> Gst.Buffer:
        if frame.dtype != np.uint8:
            raise ValueError("Expected uint8 frame")
        data = frame.tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        return buf

    def close(self) -> None:
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None
            self.appsrc = None
            self.appsink = None

    def infer_raw(self, frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """Restituisce i tensori raw come dict {nome: array}"""
        if self.pipeline is None or self.appsrc is None or self.appsink is None:
            raise RuntimeError("Pipeline not initialized")

        frame = frame_bgr[..., ::-1].copy()
        self._ensure_ready_and_playing(frame)

        buf = self._np_to_gst_buffer(frame)
        fps = int(self.cfg.fps)
        buf.pts = Gst.util_uint64_scale(self.frame_idx, Gst.SECOND, fps)
        buf.dts = buf.pts
        buf.duration = Gst.util_uint64_scale(1, Gst.SECOND, fps)
        self.frame_idx += 1

        flow_ret = self.appsrc.emit("push-buffer", buf)
        if flow_ret != Gst.FlowReturn.OK:
            raise RuntimeError(f"Failed to push buffer: {flow_ret}")

        timeout_ns = int(self.cfg.pull_timeout_ms * 1e6)
        sample = self.appsink.emit("try-pull-sample", timeout_ns)
        if sample is None:
            return {}

        gst_buf = sample.get_buffer()
        if gst_buf is None:
            return {}

        # Leggi i tensori raw
        try:
            roi = hailo.get_roi_from_buffer(gst_buf)
            tensors = roi.get_tensors()
            tensor_dict = {}
            for t in tensors:
                name = t.name()
                arr = np.array(t, copy=False)
                tensor_dict[name] = arr
            return tensor_dict
        except Exception as e:
            print(f"[ERROR] Failed to get tensors: {e}")
            return {}

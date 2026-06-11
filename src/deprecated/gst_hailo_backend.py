# ==============================
# FILE: src/inference/gst_hailo_backend.py
# Backend GStreamer con hailofilter + postprocess .so (per YOLOv5/YOLOv8 detection)
# ==============================

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import gi  # type: ignore
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Missing GStreamer Python bindings (gi). Install:\n"
        "  sudo apt install -y python3-gi python3-gst-1.0 gir1.2-gstreamer-1.0\n"
        "If you use a venv, create it with --system-site-packages."
    ) from e

try:
    import hailo  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Missing hailo Python module. Verify with:\n"
        "  python3 -c 'import hailo; print(hailo)'"
    ) from e

Gst.init(None)


def _first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and Path(p).exists():
            return str(Path(p).resolve())
    return None


def default_yolo_postprocess_so() -> Optional[str]:
    """
    Return a default YOLO postprocess .so path if found on the system.
    We prefer the generic libyolo_post.so shipped with TAPPAS.
    """
    candidates = [
        "/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_post.so",
        "/usr/lib/hailo/tappas/post_processes/libyolo_post.so",
        "/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so",
        "/usr/lib/hailo/tappas/post_processes/libyolo_hailortpp_post.so",
    ]
    return _first_existing(candidates)


@dataclass
class GstHailoConfig:
    hef_path: str
    postprocess_so: str
    postprocess_function: str = "yolov5"
    device_id: Optional[str] = None
    input_size: Optional[Tuple[int, int]] = (960, 960)
    pull_timeout_ms: int = 2000
    model_expects_rgb: bool = True
    fps: int = 30


class GstHailoRunner:
    """
    Push BGR frames into a GStreamer pipeline:
      appsrc -> ... -> hailonet -> hailofilter -> appsink
    and read Hailo detections attached by hailofilter.
    """

    def __init__(self, cfg: GstHailoConfig):
        self.cfg = cfg
        if not Path(cfg.hef_path).exists():
            raise FileNotFoundError(f"HEF not found: {cfg.hef_path}")
        if not cfg.postprocess_so or not Path(cfg.postprocess_so).exists():
            raise FileNotFoundError(
                f"Postprocess SO not found: {cfg.postprocess_so}\n"
                "Tip: ensure TAPPAS is installed, e.g. package hailo-tappas-core."
            )

        self.pipeline: Optional[Gst.Pipeline] = None
        self.appsrc: Optional[Gst.Element] = None
        self.appsink: Optional[Gst.Element] = None
        self.frame_idx = 0
        self.started_playing = False
        self._build_pipeline()

    def _build_pipeline(self) -> None:
        hef = str(Path(self.cfg.hef_path).resolve())
        so = str(Path(self.cfg.postprocess_so).resolve())
        device_prop = f" device-id={self.cfg.device_id}" if self.cfg.device_id else ""

        # Common values: yolov5, yolov8, yolox (varies by installed TAPPAS build)
        pipeline_str = (
            f"appsrc name=src is-live=true block=true do-timestamp=true format=time ! "
            f"queue max-size-buffers=2 ! "
            f"videoconvert ! videoscale ! videorate ! "
            f"video/x-raw,framerate={self.cfg.fps}/1 ! "
            f"hailonet hef-path={hef}{device_prop} batch-size=1 is-active=true ! "
            f"queue max-size-buffers=2 ! "
            f"hailofilter so-path={so} function-name={self.cfg.postprocess_function} ! "
            f"queue max-size-buffers=2 ! "
            f"appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true"
        )

        pipeline = Gst.parse_launch(pipeline_str)
        if not isinstance(pipeline, Gst.Pipeline):
            raise RuntimeError("Failed to build Gst.Pipeline from pipeline string")

        self.pipeline = pipeline
        self.appsrc = pipeline.get_by_name("src")
        self.appsink = pipeline.get_by_name("sink")

        if self.appsrc is None or self.appsink is None:
            raise RuntimeError("Failed to get appsrc/appsink from pipeline")

        ret = self.pipeline.set_state(Gst.State.PAUSED)
        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Failed to set pipeline to PAUSED")

        if self.cfg.input_size is not None:
            w, h = self.cfg.input_size
            self._set_appsrc_caps(w, h)

    def _set_appsrc_caps(self, w: int, h: int) -> None:
        assert self.appsrc is not None
        infmt = "RGB" if self.cfg.model_expects_rgb else "BGR"
        caps = Gst.Caps.from_string(
            f"video/x-raw,format={infmt},width={w},height={h},framerate={self.cfg.fps}/1"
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

    def infer(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if self.pipeline is None or self.appsrc is None or self.appsink is None:
            raise RuntimeError("Pipeline is not initialized")

        frame = frame_bgr[..., ::-1].copy() if self.cfg.model_expects_rgb else frame_bgr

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
            return []

        gst_buf = sample.get_buffer()
        if gst_buf is None:
            return []

        try:
            roi = hailo.get_roi_from_buffer(gst_buf)
            dets = roi.get_objects_typed(hailo.HAILO_DETECTION)
        except Exception:
            return []

        H, W = frame_bgr.shape[:2]
        results: List[Dict[str, Any]] = []
        for det in dets:
            try:
                bbox = det.get_bbox()
                xmin = float(getattr(bbox, "xmin", 0.0))
                ymin = float(getattr(bbox, "ymin", 0.0))
                xmax = float(getattr(bbox, "xmax", 0.0))
                ymax = float(getattr(bbox, "ymax", 0.0))
            except Exception:
                xmin = ymin = xmax = ymax = 0.0

            # bbox may be normalized in [0,1]
            if 0.0 <= xmin <= 1.0 and 0.0 <= xmax <= 1.0 and 0.0 <= ymin <= 1.0 and 0.0 <= ymax <= 1.0:
                x1 = int(xmin * W)
                y1 = int(ymin * H)
                x2 = int(xmax * W)
                y2 = int(ymax * H)
            else:
                x1, y1, x2, y2 = int(xmin), int(ymin), int(xmax), int(ymax)

            x1 = max(0, min(W - 1, x1))
            x2 = max(0, min(W - 1, x2))
            y1 = max(0, min(H - 1, y1))
            y2 = max(0, min(H - 1, y2))

            try:
                conf = float(det.get_confidence())
            except Exception:
                conf = float(getattr(det, "confidence", 0.0))

            try:
                class_id = int(det.get_class_id())
            except Exception:
                class_id = int(getattr(det, "class_id", -1))

            try:
                label = str(det.get_label())
            except Exception:
                label = str(getattr(det, "label", str(class_id)))

            results.append({
                "bbox": (x1, y1, x2, y2),
                "conf": conf,
                "classid": class_id,
                "label": label
            })

        return results

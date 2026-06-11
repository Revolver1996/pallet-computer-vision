"""
hailopython post-process module: YOLOv8-seg -> bbox-only detections.

This module runs inside the `hailopython` GStreamer element.

We:
- access raw output tensors from `video_frame.roi.get_tensors()`
- decode YOLOv8 DFL bbox for 3 scales (120/60/30 for input 960)
- use the confidence map tensors (1 class) as objectness
- ignore mask coefficients and prototypes
- attach detections back to ROI as `hailo.HailoDetection` so downstream (appsink / overlay) can consume them.

Tensor access pattern is based on Hailo's hailopython examples:
`roi = video_frame.roi; tensors = roi.get_tensors(); np.array(tensor, copy=False)` citeturn3view0
"""
from __future__ import annotations

from typing import List, Tuple
import math
import numpy as np

import hailo  # provided by Hailo packages
from gsthailo import VideoFrame  # provided by hailopython plugin
from gi.repository import Gst  # type: ignore


# ---- Tuning knobs ----
CONF_THRESH = 0.35
NMS_IOU_THRESH = 0.55
TOPK_PER_LEVEL = 300  # keep decode light
MAX_DETECTIONS = 50

# YOLOv8 DFL bins (common is 16 => 4*16=64 channels for reg)
DFL_BINS = 16

# Names expected from your HEF (from hailortcli parse-hef):
#   yolov8n_seg/conv44  (120x120x64)  reg (DFL)
#   yolov8n_seg/conv45  (120x120x1)   conf
#   yolov8n_seg/conv46  (120x120x32)  mask coeff  (ignored)
#   yolov8n_seg/conv60  (60x60x64)
#   yolov8n_seg/conv61  (60x60x1)
#   yolov8n_seg/conv62  (60x60x32)    (ignored)
#   yolov8n_seg/conv73  (30x30x64)
#   yolov8n_seg/conv74  (30x30x1)
#   yolov8n_seg/conv75  (30x30x32)    (ignored)
#   yolov8n_seg/conv48  prototypes    (ignored)
REG_TENSORS = ["yolov8n_seg/conv44", "yolov8n_seg/conv60", "yolov8n_seg/conv73"]
CONF_TENSORS = ["yolov8n_seg/conv45", "yolov8n_seg/conv61", "yolov8n_seg/conv74"]
STRIDES = [8, 16, 32]  # for input 960 -> 120/60/30


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-9)


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: (4,) xyxy in pixels
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_th: float, max_det: int) -> List[int]:
    idxs = scores.argsort()[::-1].tolist()
    keep: List[int] = []
    while idxs and len(keep) < max_det:
        i = idxs.pop(0)
        keep.append(i)
        idxs = [j for j in idxs if _iou_xyxy(boxes[i], boxes[j]) < iou_th]
    return keep


def _to_float01_u8(t: np.ndarray) -> np.ndarray:
    # Outputs are UINT8 in your HEF. We approximate to [0,1] float.
    # For demos, this is usually "good enough" to get detections; if you want
    # fully correct scores/boxes, we'd need quant params (scale/zero-point).
    return t.astype(np.float32) / 255.0


def _decode_level(reg_u8: np.ndarray, conf_u8: np.ndarray, stride: int, input_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    reg_u8: (H,W,64)  -> DFL (4*16)
    conf_u8: (H,W,1)  -> objectness for 1 class
    returns boxes_xyxy_px (N,4), scores (N,)
    """
    H, W = reg_u8.shape[:2]
    in_h, in_w = input_hw

    # approximate dequant
    reg = _to_float01_u8(reg_u8)
    conf = _to_float01_u8(conf_u8[..., 0])

    # convert conf to a sharper probability. We don't know quant params,
    # so we treat value in [0,1] as "logit-ish" and apply sigmoid after scaling.
    conf_prob = _sigmoid((conf - 0.5) * 10.0)

    # pick top-k cells by confidence
    flat = conf_prob.reshape(-1)
    if flat.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    k = min(TOPK_PER_LEVEL, flat.size)
    top_idx = np.argpartition(-flat, k - 1)[:k]
    top_scores = flat[top_idx]
    keep_mask = top_scores >= CONF_THRESH
    top_idx = top_idx[keep_mask]
    top_scores = top_scores[keep_mask]
    if top_idx.size == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)

    ys = (top_idx // W).astype(np.int32)
    xs = (top_idx % W).astype(np.int32)

    # gather reg for those cells: (N,64)
    reg_sel = reg[ys, xs, :]  # float in [0,1]
    reg_sel = reg_sel.reshape(-1, 4, DFL_BINS)

    # DFL decode: softmax over bins, expected value
    prob = _softmax(reg_sel * 10.0, axis=-1)  # sharpen
    bins = np.arange(DFL_BINS, dtype=np.float32)
    dist = (prob * bins).sum(axis=-1)  # (N,4) in "bin units"
    dist = dist * float(stride)  # pixels

    # centers in pixels (grid cell centers)
    cx = (xs.astype(np.float32) + 0.5) * stride
    cy = (ys.astype(np.float32) + 0.5) * stride

    l = dist[:, 0]
    t = dist[:, 1]
    r = dist[:, 2]
    b = dist[:, 3]

    x1 = cx - l
    y1 = cy - t
    x2 = cx + r
    y2 = cy + b

    # clip
    x1 = np.clip(x1, 0, in_w - 1)
    y1 = np.clip(y1, 0, in_h - 1)
    x2 = np.clip(x2, 0, in_w - 1)
    y2 = np.clip(y2, 0, in_h - 1)

    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    scores = top_scores.astype(np.float32)
    return boxes, scores


def run(video_frame: VideoFrame):
    """Called by hailopython for each frame."""
    print("[POSTPROCESS] run() called!")  # <- AGGIUNGI QUESTA RIGA
    try:
        roi = video_frame.roi
        print(f"[POSTPROCESS] ROI obtained: {roi}")  # <- AGGIUNGI QUESTA RIGA
        tensors = roi.get_tensors()
        print(f"[POSTPROCESS] Tensors count: {len(tensors)}")

        # build a dict name->tensor
        tmap = {t.name(): t for t in tensors}

        # infer input size from video frame
        # video_frame.video_info contains width/height in many examples, but not guaranteed.
        # We'll fallback to roi image size if needed.
        try:
            in_w = int(video_frame.video_info.width)
            in_h = int(video_frame.video_info.height)
        except Exception:
            # Most models are compiled with fixed size; your HEF is 960x960.
            in_w = 960
            in_h = 960

        all_boxes = []
        all_scores = []

        for reg_name, conf_name, stride in zip(REG_TENSORS, CONF_TENSORS, STRIDES):
            if reg_name not in tmap or conf_name not in tmap:
                # If names differ (e.g., prefixed), try suffix match.
                reg_key = next((k for k in tmap.keys() if k.endswith(reg_name.split('/')[-1])), None)
                conf_key = next((k for k in tmap.keys() if k.endswith(conf_name.split('/')[-1])), None)
                if reg_key is None or conf_key is None:
                    continue
                reg_name_use, conf_name_use = reg_key, conf_key
            else:
                reg_name_use, conf_name_use = reg_name, conf_name

            reg = np.array(tmap[reg_name_use], copy=False)  # expected (H,W,C)
            conf = np.array(tmap[conf_name_use], copy=False)

            # Ensure HWC
            if reg.ndim == 3:
                pass
            elif reg.ndim == 4 and reg.shape[0] == 1:
                reg = reg[0]
            if conf.ndim == 3:
                pass
            elif conf.ndim == 4 and conf.shape[0] == 1:
                conf = conf[0]

            boxes, scores = _decode_level(reg, conf, stride, (in_h, in_w))
            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return Gst.FlowReturn.OK

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)

        keep = _nms(boxes, scores, NMS_IOU_THRESH, MAX_DETECTIONS)
        boxes = boxes[keep]
        scores = scores[keep]

        # Attach detections to ROI (normalized coords expected by many overlays)
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            xmin = float(x1 / in_w)
            ymin = float(y1 / in_h)
            xmax = float(x2 / in_w)
            ymax = float(y2 / in_h)

            bbox = hailo.HailoBBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
            det = hailo.HailoDetection(bbox=bbox, label="pallet", confidence=float(s), class_id=0)
            roi.add_object(det)

    except Exception as e:
        # Keep pipeline running; print once per frame is noisy, but ok for initial bring-up.
        print(f"[hailopython] postprocess error: {e}")

    return Gst.FlowReturn.OK

# ============================
# FILE: src/inference/hailo_utils.py
# ============================
from __future__ import annotations

from typing import Tuple, List, Dict
import numpy as np
import cv2


def letterbox(image: np.ndarray,
              new_shape: Tuple[int, int] = (640, 640),
              color=(114, 114, 114)) -> Tuple[np.ndarray, float, int, int]:
    """
    Ridimensiona + padding mantenendo aspect ratio.
    Ritorna: (img_padded, scale, pad_left, pad_top)
    """
    if image is None:
        raise ValueError("letterbox: image is None")

    h, w = image.shape[:2]
    new_w, new_h = int(new_shape[0]), int(new_shape[1])

    # scale che preserva ratio
    scale = min(new_w / w, new_h / h)
    resized_w = int(round(w * scale))
    resized_h = int(round(h * scale))

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    pad_w = new_w - resized_w
    pad_h = new_h - resized_h

    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=color
    )
    return padded, float(scale), int(pad_left), int(pad_top)


def preprocess_yolo(image: np.ndarray,
                    input_shape: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[float, int, int, int, int]]:
    """
    Preprocess YOLO-like:
    - letterbox verso (W,H) input_shape
    - BGR -> RGB
    - normalize [0,1]
    - HWC -> NCHW float32
    Ritorna (tensor, meta) con meta=(scale,pad_left,pad_top,orig_w,orig_h)
    """
    if image is None:
        raise ValueError("preprocess_yolo: image is None")

    orig_h, orig_w = image.shape[:2]
    in_w, in_h = int(input_shape[0]), int(input_shape[1])

    boxed, scale, pad_left, pad_top = letterbox(image, (in_w, in_h))
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))  # CHW
    tensor = np.expand_dims(chw, axis=0).astype(np.float32)  # NCHW

    meta = (scale, pad_left, pad_top, orig_w, orig_h)
    return tensor, meta


def postprocess_yolo(raw: np.ndarray,
                     meta: Tuple[float, int, int, int, int],
                     conf_thresh: float) -> List[Dict]:
    """
    Postprocess robusto (bbox):
    - accetta raw come (1,N) oppure (1,num_det,D) o (num_det,D)
    - NON assume D=6 fisso: tenta inferenza su un set di candidati plausibili
    Layout atteso minimo: [cx,cy,w,h,conf,...]
    """
    conf_thresh = float(conf_thresh)
    raw = np.asarray(raw)

    # normalizza a (num_det, D) oppure (N,) flat
    if raw.ndim == 3:
        det = raw[0]
    elif raw.ndim == 2 and raw.shape[0] == 1:
        det = raw[0]
    else:
        det = raw

    if det.ndim == 1:
        flat = det
        # candidati comuni (YOLOv8 single-class spesso 6; YOLO classico 85)
        candidates = [6, 7, 8, 10, 12, 85]
        D = None
        for c in candidates:
            if flat.size % c == 0:
                D = c
                break
        if D is None:
            raise ValueError(
                f"postprocess_yolo: output incompatibile (size={flat.size}). "
                f"Non divisibile per {candidates}. Possibile mismatch HEF/postprocess."
            )
        det = flat.reshape(-1, D)

    if det.ndim != 2 or det.shape[1] < 5:
        raise ValueError(f"postprocess_yolo: output shape inatteso {det.shape}, atteso (num_det, D>=5).")

    cx, cy, w, h = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    conf = det[:, 4]

    keep = conf >= conf_thresh
    cx, cy, w, h, conf = cx[keep], cy[keep], w[keep], h[keep], conf[keep]

    scale, pad_left, pad_top, orig_w, orig_h = meta

    results: List[Dict] = []
    for i in range(conf.shape[0]):
        # xyxy nello spazio letterbox, poi de-letterbox
        x1 = (cx[i] - w[i] / 2.0 - pad_left) / scale
        y1 = (cy[i] - h[i] / 2.0 - pad_top) / scale
        x2 = (cx[i] + w[i] / 2.0 - pad_left) / scale
        y2 = (cy[i] + h[i] / 2.0 - pad_top) / scale

        # clamp
        x1 = int(max(0, min(orig_w - 1, x1)))
        y1 = int(max(0, min(orig_h - 1, y1)))
        x2 = int(max(0, min(orig_w - 1, x2)))
        y2 = int(max(0, min(orig_h - 1, y2)))

        results.append({
            "bbox": [x1, y1, x2, y2],
            "conf": float(conf[i]),
            "cls": 0,
            "label": "obj",
        })
    return results


def draw_bbox(
        frame: np.ndarray,
        bbox: tuple,  # (x1, y1, x2, y2)
        label: str,
        color: tuple = (0, 255, 0),
        thickness: int = 2
) -> None:
    """Disegna bounding box con label su frame"""
    x1, y1, x2, y2 = bbox

    # Converti coordinate a int
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    # Disegna rettangolo
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label background
    (label_w, label_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )

    # Posiziona label sopra bbox
    label_y = max(y1 - 10, label_h + 10)
    cv2.rectangle(
        frame,
        (x1, label_y - label_h - baseline - 5),
        (x1 + label_w + 5, label_y + baseline),
        color,
        -1  # Filled
    )

    # Testo label
    cv2.putText(
        frame, label, (x1 + 2, label_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA
    )

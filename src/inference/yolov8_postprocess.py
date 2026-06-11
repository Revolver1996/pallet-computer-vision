import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def decode_yolov8_detection_level(
    reg_tensor: np.ndarray,
    conf_tensor: np.ndarray,
    stride: int,
    input_size=(640, 640),
    conf_thresh: float = 0.25,
    reg_max: int = 16,
):
    """
    Decode YOLOv8 DETECTION head con DFL (Distribution Focal Loss) - corretto.

    Atteso:
      reg_tensor: (H, W, 4*reg_max)  -> tipicamente 64 (reg_max=16)
      conf_tensor: (H, W, 1) o (H, W, nc) (nel tuo caso 1)
    Output:
      boxes: (N,4) in coordinate 0..640 (spazio modello)
      scores: (N,)
    """
    reg_tensor = reg_tensor.astype(np.float32)
    conf_tensor = conf_tensor.astype(np.float32)

    H, W, C = reg_tensor.shape
    expected = 4 * reg_max
    if C != expected:
        raise ValueError(f"reg_tensor channels mismatch: expected {expected}, got {C}")

    # conf: (H,W)
    if conf_tensor.ndim == 3:
        conf = conf_tensor[..., 0]
    else:
        conf = conf_tensor

    # I tuoi log mostrano logits (range negativo grande): quindi sigmoid è necessaria.
    conf = _sigmoid(conf)

    mask = conf > conf_thresh
    if not np.any(mask):
        return np.empty((0, 4), np.float32), np.empty((0,), np.float32)

    ys, xs = np.where(mask)
    scores = conf[ys, xs].astype(np.float32)

    # DFL: (H,W,4*reg_max)->(H,W,4,reg_max) + softmax sui bin + expectation
    reg = reg_tensor.reshape(H, W, 4, reg_max)
    prob = _softmax(reg, axis=3)

    bins = np.arange(reg_max, dtype=np.float32)
    dist = (prob * bins).sum(axis=3)  # (H,W,4) => l,t,r,b

    l = dist[ys, xs, 0]
    t = dist[ys, xs, 1]
    r = dist[ys, xs, 2]
    b = dist[ys, xs, 3]

    cx = (xs.astype(np.float32) + 0.5) * stride
    cy = (ys.astype(np.float32) + 0.5) * stride

    x1 = cx - l * stride
    y1 = cy - t * stride
    x2 = cx + r * stride
    y2 = cy + b * stride

    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    in_w, in_h = input_size
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, in_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, in_h)

    return boxes, scores


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    IoU tra un box (4,) e molti boxes (N,4), formato xyxy.
    """
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_box = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])

    union = area_box + area_boxes - inter + 1e-9
    return inter / union


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    max_det: int = 30
) -> np.ndarray:
    """
    Non-Maximum Suppression class-agnostic.
    Ritorna gli indici da tenere.
    """
    if boxes.size == 0:
        return np.array([], dtype=np.int64)

    boxes = boxes.astype(np.float32)
    scores = scores.astype(np.float32)

    order = np.argsort(scores)[::-1]
    keep = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou_one_to_many(boxes[i], boxes[rest])
        rest = rest[ious <= iou_thresh]
        order = rest

    return np.array(keep, dtype=np.int64)

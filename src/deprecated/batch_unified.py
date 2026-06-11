#!/usr/bin/env python3
"""Batch inference unificato - rileva automaticamente single/multi class"""

import argparse
from pathlib import Path
import cv2
from tqdm import tqdm
import json
import numpy as np

from src.inference.hailo_picamera_runner import HailoPicameraConfig, HailoPicameraRunner
from src.deprecated.hailo_utils import draw_bbox


def detect_model_type(tensors: dict) -> tuple:
    """
    Rileva automaticamente tipo modello e numero classi.

    Returns:
        (model_type, num_classes, tensor_info)
        model_type: 'segmentation' o 'detection'
        num_classes: int
    """
    # Analizza shape tensori
    tensor_info = {}
    for name, arr in tensors.items():
        if arr.ndim >= 2:
            tensor_info[name] = arr.shape

    # Cerca pattern confidence: ultima dimensione piccola = num_classes
    conf_tensors = [
        (name, shape) for name, shape in tensor_info.items()
        if len(shape) >= 3 and shape[-1] <= 10  # Conf ha pochi canali
    ]

    if not conf_tensors:
        print("[Detect] Pattern non riconosciuto, assumo single-class detection")
        return 'detection', 1, tensor_info

    # Prendi il tensore conf più grande (stride 8)
    largest_conf = max(conf_tensors, key=lambda x: x[1][0] * x[1][1])
    num_classes = largest_conf[1][-1]

    # Segmentation ha 32 canali per mask proto
    has_proto = any(shape[-1] == 32 for shape in tensor_info.values())
    model_type = 'segmentation' if has_proto else 'detection'

    print(f"[Detect] Tipo: {model_type}, Classi: {num_classes}")

    return model_type, num_classes, tensor_info


def postprocess_adaptive(
        tensors: dict,
        num_classes: int,
        input_hw: tuple = (960, 960),
        conf_thresh: float = 0.25,
        class_names: dict = None
):
    """Postprocess adattivo per single/multi class"""
    from src.inference.yolov8_postprocess import (
        decode_yolov8_seg_level, nms_boxes
    )

    if class_names is None:
        class_names = {i: f"class_{i}" for i in range(num_classes)}

    # Identifica tensori reg/conf per stride
    tensor_list = sorted(
        [(k, v) for k, v in tensors.items() if v.ndim >= 2],
        key=lambda x: -x[1].shape[0]  # Ordine: 120, 60, 30
    )

    # Estrai reg e conf
    reg_tensors = []
    conf_tensors = []

    for i, (name, arr) in enumerate(tensor_list):
        if arr.shape[-1] == 64:  # Reg
            reg_tensors.append((name, arr))
        elif arr.shape[-1] <= 10:  # Conf
            conf_tensors.append((name, arr))

    strides = [8, 16, 32]

    all_boxes = []
    all_scores = []
    all_classes = []

    for i, stride in enumerate(strides):
        if i >= len(reg_tensors) or i >= len(conf_tensors):
            continue

        reg_name, reg = reg_tensors[i]
        conf_name, conf = conf_tensors[i]

        # Gestisci batch
        if reg.ndim == 4:
            reg = reg[0]
        if conf.ndim == 4:
            conf = conf[0]

        print(f"[Postprocess] Stride {stride}: {reg_name} {reg.shape}, {conf_name} {conf.shape}")

        # Per ogni classe
        for class_id in range(num_classes):
            if conf.shape[-1] == 1:
                # Single class
                conf_class = conf
            else:
                # Multi class
                conf_class = conf[..., class_id:class_id + 1]

            boxes, scores = decode_yolov8_seg_level(
                reg, conf_class, stride, input_hw, conf_thresh
            )

            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_classes.extend([class_id] * boxes.shape[0])

    if not all_boxes:
        return []

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.array(all_classes)

    # NMS per classe
    results = []
    for class_id in range(num_classes):
        mask = classes == class_id
        if not mask.any():
            continue

        class_boxes = boxes[mask]
        class_scores = scores[mask]

        keep = nms_boxes(class_boxes, class_scores, iou_thresh=0.45, max_det=100)

        for idx in keep:
            x1, y1, x2, y2 = class_boxes[idx]
            results.append({
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "conf": float(class_scores[idx]),
                "classid": int(class_id),
                "label": class_names.get(class_id, f"class_{class_id}")
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Batch inference unificato")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--model-dir", type=str, default="src/model")
    parser.add_argument("--hef-name", type=str, required=True, help="Nome file HEF")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--out-dir", type=str, default="src/outputs")
    parser.add_argument("--class-names", type=str, nargs='+',
                        help="Nomi classi (opzionale, auto-detect altrimenti)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_dir = out_dir / "frames_annotated"
    frames_dir.mkdir(exist_ok=True)
    json_path = out_dir / "detections_batch.json"

    # Find images
    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    image_paths = []
    for ext in extensions:
        image_paths.extend(data_dir.glob(f"*{ext}"))
        image_paths.extend(data_dir.glob(f"*{ext.upper()}"))
    image_paths = sorted(set(image_paths))

    print(f"\n[Batch] Immagini trovate: {len(image_paths)}")

    # Load model
    hef_path = Path(args.model_dir) / args.hef_name
    print(f"[Batch] HEF: {hef_path}\n")

    runner = HailoPicameraRunner(
        HailoPicameraConfig(hef_path=str(hef_path), input_size=(960, 960))
    )

    # Detect model type con prima immagine
    first_frame = cv2.imread(str(image_paths[0]))
    tensors_sample = runner.infer_raw(first_frame)
    model_type, num_classes, _ = detect_model_type(tensors_sample)

    # Class names
    if args.class_names:
        class_names = {i: name for i, name in enumerate(args.class_names)}
    else:
        class_names = {i: f"class_{i}" for i in range(num_classes)}

    print(f"[Batch] Classi: {class_names}\n")

    # Colors per classe
    colors = [
        (0, 255, 0),  # Verde
        (0, 255, 255),  # Giallo
        (255, 0, 255),  # Magenta
        (255, 128, 0),  # Arancione
    ]

    # Inference
    all_results = {}
    stats_per_class = {name: 0 for name in class_names.values()}

    for img_path in tqdm(image_paths, desc="Inferenza"):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"\n[WARN] Skip: {img_path.name}")
            continue

        tensors = runner.infer_raw(frame)
        dets = postprocess_adaptive(tensors, num_classes, (960, 960), args.conf, class_names)

        # Stats
        for det in dets:
            stats_per_class[det["label"]] += 1

        # Save
        all_results[img_path.name] = {
            "path": str(img_path),
            "detections": dets,
            "num_total": len(dets),
            "by_class": {
                name: len([d for d in dets if d["label"] == name])
                for name in class_names.values()
            }
        }

        # Draw
        frame_draw = frame.copy()
        for det in dets:
            color = colors[det["classid"] % len(colors)]
            label = f"{det['label']} {det['conf']:.2f}"
            draw_bbox(frame_draw, det["bbox"], label, color)

        cv2.imwrite(str(frames_dir / img_path.name), frame_draw)

    # Save JSON
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Statistics
    total_images = len(all_results)
    images_with_det = sum(1 for r in all_results.values() if r["num_total"] > 0)

    print(f"\n{'=' * 70}")
    print(f"RISULTATI BATCH - {args.hef_name}")
    print(f"{'=' * 70}")
    print(f"Immagini: {total_images} | Con detection: {images_with_det} ({images_with_det / total_images * 100:.1f}%)")
    print(f"\nPer classe:")
    for name, count in stats_per_class.items():
        print(f"  {name:20s}: {count:3d} detection")

    print(f"\nDettaglio:")
    for name, result in sorted(all_results.items()):
        by_class = " | ".join([f"{k}:{v}" for k, v in result["by_class"].items() if v > 0])
        if by_class:
            print(f"  {name:45s} → {by_class}")

    print(f"\nOutput:")
    print(f"  JSON: {json_path}")
    print(f"  Img:  {frames_dir}/")
    print(f"{'=' * 70}\n")

    close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
FILE: src/cli/batch_detection.py
Batch detection pallet + barcode - SEQUENTIAL INFERENCE
Un solo VDevice alla volta - FUNZIONA!
"""

import cv2
import argparse
from pathlib import Path
from tqdm import tqdm
import sys
import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.hailort_runner import HailoRTRunner, HailoRTConfig
from inference.yolov8_postprocess import decode_yolov8_seg_level, nms_boxes


class BatchDetector:
    """Detector batch - SEQUENTIAL inference (no VDevice sharing)"""

    def __init__(self, pallet_hef, barcode_hef, conf_pallet=0.25, conf_barcode=0.15):
        self.conf_pallet = conf_pallet
        self.conf_barcode = conf_barcode

        print(f"\n🚀 Batch Detection - Sequential Mode")
        print(f"   Pallet HEF:  {pallet_hef}")
        print(f"   Barcode HEF: {barcode_hef}")

        # Store paths ONLY
        self.pallet_hef = pallet_hef
        self.barcode_hef = barcode_hef

        print(f"✅ Ready!\n")

    def postprocess_pallet(self, tensors, img_shape):
        """Postprocess pallet detection"""
        reg_names = ['yolov8n_seg/conv44', 'yolov8n_seg/conv60', 'yolov8n_seg/conv73']
        conf_names = ['yolov8n_seg/conv45', 'yolov8n_seg/conv61', 'yolov8n_seg/conv74']
        strides = [8, 16, 32]

        all_boxes = []
        all_scores = []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue

            reg = tensors[reg_name]
            conf = tensors[conf_name]

            if reg.ndim == 4:
                reg = reg[0]
            if conf.ndim == 4:
                conf = conf[0]

            boxes, scores = decode_yolov8_seg_level(
                reg, conf, stride, (960, 960), self.conf_pallet
            )

            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        keep = nms_boxes(boxes, scores, iou_thresh=0.45, max_det=100)

        H, W = img_shape
        results = []
        for idx in keep:
            x1, y1, x2, y2 = boxes[idx]
            x1 = max(0, min(W, int(x1)))
            y1 = max(0, min(H, int(y1)))
            x2 = max(0, min(W, int(x2)))
            y2 = max(0, min(H, int(y2)))

            results.append({
                'bbox': (x1, y1, x2, y2),
                'conf': float(scores[idx]),
                'label': 'pallet'
            })

        return results

    def postprocess_barcode(self, tensors, img_shape):
        """Postprocess barcode detection"""
        reg_names = ["yolov8n/conv41", "yolov8n/conv52", "yolov8n/conv62"]
        conf_names = ["yolov8n/conv42", "yolov8n/conv53", "yolov8n/conv63"]
        strides = [8, 16, 32]

        all_boxes = []
        all_scores = []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue

            reg = tensors[reg_name]
            conf = tensors[conf_name]

            if reg.ndim == 4:
                reg = reg[0]
            if conf.ndim == 4:
                conf = conf[0]

            boxes, scores = decode_yolov8_seg_level(
                reg, conf, stride, (960, 960), self.conf_barcode
            )

            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        keep = nms_boxes(boxes, scores, iou_thresh=0.45, max_det=50)

        H, W = img_shape
        results = []
        for idx in keep:
            x1, y1, x2, y2 = boxes[idx]
            x1 = max(0, min(W, int(x1)))
            y1 = max(0, min(H, int(y1)))
            x2 = max(0, min(W, int(x2)))
            y2 = max(0, min(H, int(y2)))

            results.append({
                'bbox': (x1, y1, x2, y2),
                'conf': float(scores[idx]),
                'label': 'barcode'
            })

        return results

    def detect(self, image):
        """Run detection - SEQUENTIAL inference"""
        # === PALLET INFERENCE ===
        print("[1/2] Pallet inference...", end=' ')
        pallet_runner = HailoRTRunner(
            HailoRTConfig(hef_path=self.pallet_hef, input_size=(960, 960))
        )
        tensors_pallet = pallet_runner.infer_raw(image)
        close()
        del pallet_runner
        print("✓")

        # === BARCODE INFERENCE ===
        print("[2/2] Barcode inference...", end=' ')
        barcode_runner = HailoRTRunner(
            HailoRTConfig(hef_path=self.barcode_hef, input_size=(960, 960))
        )
        tensors_barcode = barcode_runner.infer_raw(image)
        close()
        del barcode_runner
        print("✓")

        # === POSTPROCESS ===
        pallets = self.postprocess_pallet(tensors_pallet, image.shape[:2])
        barcodes = self.postprocess_barcode(tensors_barcode, image.shape[:2])

        return {
            'pallets': pallets,
            'barcodes': barcodes
        }

    def draw_results(self, image, results):
        """Draw detection results"""
        output = image.copy()

        # Draw pallets (green)
        for det in results['pallets']:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = f"PALLET {det['conf']:.2f}"
            cv2.putText(output, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw barcodes (red)
        for det in results['barcodes']:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"BARCODE {det['conf']:.2f}"
            cv2.putText(output, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Stats overlay
        stats = f"P:{len(results['pallets'])} B:{len(results['barcodes'])}"
        cv2.putText(output, stats, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        return output


def find_images(data_dir: Path):
    """Find all images in directory"""
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
    images = []
    for ext in extensions:
        images.extend(data_dir.glob(f"*{ext}"))
    return sorted(images)


def main():
    parser = argparse.ArgumentParser(
        description="Batch detection pallet + barcode"
    )
    parser.add_argument("--data-dir", default="src/data",
                        help="Input images directory")
    parser.add_argument("--output-dir", default="src/outputs/batch_detection",
                        help="Output directory")
    parser.add_argument("--model-dir", default="src/model",
                        help="Models directory")
    parser.add_argument("--hef-pallet", default="pallet_seg.hef",
                        help="Pallet HEF filename")
    parser.add_argument("--hef-barcode", default="barcode_det.hef",
                        help="Barcode HEF filename")
    parser.add_argument("--conf-pallet", type=float, default=0.25,
                        help="Pallet confidence threshold")
    parser.add_argument("--conf-barcode", type=float, default=0.15,
                        help="Barcode confidence threshold")
    parser.add_argument("--save-crops", action="store_true",
                        help="Save barcode crops")

    args = parser.parse_args()

    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)

    if not data_dir.exists():
        print(f"❌ Directory not found: {data_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find images
    images = find_images(data_dir)

    if len(images) == 0:
        print(f"❌ No images found in {data_dir}/")
        sys.exit(1)

    print(f"\n{'=' * 70}")
    print(f"📂 BATCH DETECTION - Pallet + Barcode")
    print(f"{'=' * 70}")
    print(f"Input dir:     {data_dir}/")
    print(f"Output dir:    {output_dir}/")
    print(f"Images found:  {len(images)}")
    print(f"Conf pallet:   {args.conf_pallet}")
    print(f"Conf barcode:  {args.conf_barcode}")
    print(f"{'=' * 70}\n")

    # Initialize detector
    detector = BatchDetector(
        pallet_hef=str(model_dir / args.hef_pallet),
        barcode_hef=str(model_dir / args.hef_barcode),
        conf_pallet=args.conf_pallet,
        conf_barcode=args.conf_barcode
    )

    # Setup crops directory
    if args.save_crops:
        crops_dir = output_dir / "crops"
        crops_dir.mkdir(exist_ok=True)

    # Process images
    total_pallets = 0
    total_barcodes = 0

    print("🔄 Processing images...\n")

    for i, img_path in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] {img_path.name}")

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ⚠️  Failed to load!")
            continue

        h, w = image.shape[:2]
        print(f"  Size: {w}x{h}")

        # Detection
        results = detector.detect(image)

        n_pallets = len(results['pallets'])
        n_barcodes = len(results['barcodes'])

        total_pallets += n_pallets
        total_barcodes += n_barcodes

        print(f"  Results: Pallets={n_pallets}, Barcodes={n_barcodes}")

        # Draw results
        annotated = detector.draw_results(image, results)

        # Save annotated image
        output_path = output_dir / f"detected_{img_path.stem}.jpg"
        cv2.imwrite(str(output_path), annotated)

        # Save crops
        if args.save_crops:
            for j, bc in enumerate(results['barcodes']):
                x1, y1, x2, y2 = bc['bbox']
                if x2 > x1 and y2 > y1:
                    crop = image[y1:y2, x1:x2]
                    crop_path = crops_dir / f"{img_path.stem}_bc{j}.jpg"
                    cv2.imwrite(str(crop_path), crop)

    # Final statistics
    print(f"\n\n{'=' * 70}")
    print(f"🎉 BATCH DETECTION COMPLETED!")
    print(f"{'=' * 70}")
    print(f"Images processed:    {len(images)}")
    print(f"Total pallets:       {total_pallets}")
    print(f"Total barcodes:      {total_barcodes}")
    if len(images) > 0:
        print(f"Avg pallets/image:   {total_pallets / len(images):.2f}")
        print(f"Avg barcodes/image:  {total_barcodes / len(images):.2f}")
    print(f"Output saved in:     {output_dir}/")
    if args.save_crops:
        print(f"Crops saved in:      {output_dir}/crops/")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()

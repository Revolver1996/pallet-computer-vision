# ==============================
# FILE: src/cli/main_pipeline.py
# INFERENZA HAILO - PALLET + BARCODE + DUAL-MODEL CON MASK
# ==============================
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2

from src.deprecated import HailoSegmenter
from src.deprecated import HailoDetector
from src.deprecated.hailo_utils import draw_bbox
from src.inference.barcode_reader import read_barcodes_from_detection_results
from src.inference.video_stabilizer import VideoStabilizer


def _resolve_source(arg: str) -> int | str:
    """
    Se arg è un intero -> webcam index.
    Altrimenti viene usato come path video.
    """
    if arg is None:
        return 0
    try:
        return int(arg)
    except ValueError:
        return arg


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_outputs(frame_id: int,
                  frame_bgr,
                  pallet_dets,
                  barcode_dets,
                  barcode_reads,
                  out_dir: str) -> None:
    """
    Salva:
    - frame annotato
    - crop barcode (via barcode_reader)
    - log CSV append-only
    """
    frames_dir = os.path.join(out_dir, "frames_annotated")
    crops_dir = os.path.join(out_dir, "crops_barcode")
    _ensure_dir(frames_dir)
    _ensure_dir(crops_dir)

    annotated = frame_bgr.copy()
    annotated = draw_bbox(annotated, pallet_dets, prefix="PALLET: ")
    annotated = draw_bbox(annotated, barcode_dets, color=(255, 0, 0), prefix="BAR: ")
    cv2.imwrite(os.path.join(frames_dir, f"frame_{frame_id:06d}.jpg"), annotated)

    # crops + decode info
    for j, d in enumerate(barcode_dets):
        x1, y1, x2, y2 = d["bbox"]
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        cv2.imwrite(os.path.join(crops_dir, f"frame_{frame_id:06d}_bar_{j}.png"), crop)

    # log CSV
    log_path = os.path.join(out_dir, "log.csv")
    header = "frame_id,type,conf,x1,y1,x2,y2,barcode\n"
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(header)

    with open(log_path, "a", encoding="utf-8") as f:
        for d in pallet_dets:
            x1, y1, x2, y2 = d["bbox"]
            f.write(f"{frame_id},pallet,{d.get('conf', 0):.4f},{x1},{y1},{x2},{y2},\n")
        for i, d in enumerate(barcode_dets):
            x1, y1, x2, y2 = d["bbox"]
            code = barcode_reads[i]["data"] if i < len(barcode_reads) else ""
            f.write(f"{frame_id},barcode,{d.get('conf', 0):.4f},{x1},{y1},{x2},{y2},{code}\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pipeline Hailo: pallet segmentation + barcode detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--source", default="0", help="Sorgente: indice webcam (es. 0) oppure path video")
        sp.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
        sp.add_argument("--model-dir", default="model", help="Directory contenente i .hef")
        sp.add_argument("--display", action="store_true", help="Mostra finestra OpenCV")
        sp.add_argument("--stabilize", action="store_true", help="Applica stabilizzazione video (costo CPU)")
        sp.add_argument("--stabilize-radius", type=int, default=30, help="Raggio smoothing stabilizzatore")
        sp.add_argument("--stabilize-downscale", type=float, default=0.5, help="Downscale per optical flow (0<x<=1)")
        sp.add_argument("--stabilize-skip", type=int, default=0, help="Skip frame per flow (0=mai)")
        sp.add_argument("--save-detections", action="store_true", help="Salva frame + log CSV")
        sp.add_argument("--save-every", type=int, default=1, help="Salva ogni N frame (default=1)")
        sp.add_argument("--out-dir", default="src/outputs", help="Directory output")

    # Comando: infer-pallets-seg
    sp_seg = sub.add_parser("infer-pallets-seg", help="Solo pallet segmentation (bbox)")
    add_common(sp_seg)
    sp_seg.add_argument("--hef", default="pallet_seg.hef", help="Nome file HEF per pallet")
    sp_seg.set_defaults(func=infer_pallets_seg)

    # Comando: infer-barcodes-det
    sp_det = sub.add_parser("infer-barcodes-det", help="Solo barcode detection + decode")
    add_common(sp_det)
    sp_det.add_argument("--hef", default="barcode_det.hef", help="Nome file HEF per barcode")
    sp_det.set_defaults(func=infer_barcodes_det)

    # Comando: infer-all
    sp_all = sub.add_parser("infer-all", help="Pallet + barcode insieme (senza mask rendering)")
    add_common(sp_all)
    sp_all.add_argument("--hef-pallet", default="pallet_seg.hef")
    sp_all.add_argument("--hef-barcode", default="barcode_det.hef")
    sp_all.set_defaults(func=infer_all)

    # NUOVO: infer-all-masks
    sp_masks = sub.add_parser("infer-all-masks",
                              help="Pallet+barcode con MASK rendering + matching intelligente")
    add_common(sp_masks)
    sp_masks.add_argument("--hef-pallet", default="pallet_seg.hef")
    sp_masks.add_argument("--hef-barcode", default="barcode_det.hef")
    sp_masks.add_argument("--mask-alpha", type=float, default=0.4,
                          help="Trasparenza mask (0-1, default=0.4)")
    sp_masks.add_argument("--read-text", action="store_true",
                          help="Leggi testo barcode con pyzbar OCR")
    sp_masks.set_defaults(func=infer_all_masks)

    return p


def infer_pallets_seg(args) -> None:
    model_dir = Path(args.model_dir)
    hef_path = model_dir / args.hef
    print(f"[pallets-seg] Uso HEF: {hef_path}")

    stabilizer = None
    if args.stabilize:
        stabilizer = VideoStabilizer(
            smoothing_radius=args.stabilize_radius,
            downscale=args.stabilize_downscale,
            frame_skip=max(1, args.stabilize_skip),
        )

    seg = HailoSegmenter(str(hef_path), conf_thresh=args.conf)
    cap = cv2.VideoCapture(_resolve_source(args.source))

    if not cap.isOpened():
        print(f"[pallets-seg] Impossibile aprire sorgente: {args.source}")
        sys.exit(4)

    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if stabilizer is not None:
                frame = stabilizer.stabilize(frame)

            dets = seg.infer(frame)
            overlay = draw_bbox(frame, dets, prefix="PALLET: ")

            if args.save_detections and (frame_id % max(1, args.save_every) == 0) and len(dets) > 0:
                _save_outputs(frame_id, frame, dets, [], [], args.out_dir)

            if args.display:
                cv2.imshow("pallets-seg", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

    finally:
        cap.release()
        seg.close()
        if args.display:
            cv2.destroyAllWindows()


def infer_barcodes_det(args) -> None:
    model_dir = Path(args.model_dir)
    hef_path = model_dir / args.hef
    print(f"[barcodes-det] Uso HEF: {hef_path}")

    stabilizer = None
    if args.stabilize:
        stabilizer = VideoStabilizer(
            smoothing_radius=args.stabilize_radius,
            downscale=args.stabilize_downscale,
            frame_skip=max(1, args.stabilize_skip),
        )

    det = HailoDetector(str(hef_path), conf_thresh=args.conf)
    cap = cv2.VideoCapture(_resolve_source(args.source))

    if not cap.isOpened():
        print(f"[barcodes-det] Impossibile aprire sorgente: {args.source}")
        sys.exit(4)

    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if stabilizer is not None:
                frame = stabilizer.stabilize(frame)

            dets = det.infer(frame)
            reads = read_barcodes_from_detection_results(frame, dets)

            overlay = draw_bbox(frame, dets, prefix="BAR: ", color=(255, 0, 0))

            if args.display:
                if reads:
                    cv2.putText(overlay, f"DECODE: {reads[0].get('data', '')}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.imshow("barcodes-det", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.save_detections and (frame_id % max(1, args.save_every) == 0) and len(dets) > 0:
                _save_outputs(frame_id, frame, [], dets, reads, args.out_dir)

            frame_id += 1

    finally:
        cap.release()
        det.close()
        if args.display:
            cv2.destroyAllWindows()


def infer_all(args) -> None:
    model_dir = Path(args.model_dir)
    hef_pallet = model_dir / args.hef_pallet
    hef_barcode = model_dir / args.hef_barcode

    print(f"[infer-all] HEF pallet: {hef_pallet}")
    print(f"[infer-all] HEF barcode: {hef_barcode}")

    stabilizer = None
    if args.stabilize:
        stabilizer = VideoStabilizer(
            smoothing_radius=args.stabilize_radius,
            downscale=args.stabilize_downscale,
            frame_skip=max(1, args.stabilize_skip),
        )

    seg = HailoSegmenter(str(hef_pallet), conf_thresh=args.conf)
    det = HailoDetector(str(hef_barcode), conf_thresh=args.conf)
    cap = cv2.VideoCapture(_resolve_source(args.source))

    if not cap.isOpened():
        print(f"[infer-all] Impossibile aprire sorgente: {args.source}")
        sys.exit(4)

    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if stabilizer is not None:
                frame = stabilizer.stabilize(frame)

            pallet_dets = seg.infer(frame)
            barcode_dets = det.infer(frame)
            reads = read_barcodes_from_detection_results(frame, barcode_dets)

            overlay = frame.copy()
            overlay = draw_bbox(overlay, pallet_dets, prefix="PALLET: ")
            overlay = draw_bbox(overlay, barcode_dets, color=(255, 0, 0), prefix="BAR: ")

            if reads:
                cv2.putText(overlay, f"DECODE: {reads[0].get('data', '')}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)

            if args.save_detections and (frame_id % max(1, args.save_every) == 0) and (pallet_dets or barcode_dets):
                _save_outputs(frame_id, frame, pallet_dets, barcode_dets, reads, args.out_dir)

            if args.display:
                cv2.imshow("infer-all", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

    finally:
        cap.release()
        seg.close()
        det.close()
        if args.display:
            cv2.destroyAllWindows()


def infer_all_masks(args) -> None:
    """
    Pipeline avanzata con MASK rendering + matching barcode→pallet
    """
    from src.inference.dual_model_detector import DualModelDetector

    model_dir = Path(args.model_dir)
    hef_pallet = model_dir / args.hef_pallet
    hef_barcode = model_dir / args.hef_barcode

    print(f"[infer-all-masks] Pallet: {hef_pallet}")
    print(f"[infer-all-masks] Barcode: {hef_barcode}")
    print(f"[infer-all-masks] Mask alpha: {args.mask_alpha}")
    print(f"[infer-all-masks] OCR barcode: {args.read_text}")

    # Setup stabilizer
    stabilizer = None
    if args.stabilize:
        stabilizer = VideoStabilizer(
            smoothing_radius=args.stabilize_radius,
            downscale=args.stabilize_downscale,
            frame_skip=max(1, args.stabilize_skip),
        )

    # Setup dual detector
    detector = DualModelDetector(
        pallet_hef=str(hef_pallet),
        barcode_hef=str(hef_barcode),
        conf_pallet=args.conf,
        conf_barcode=args.conf,
        mask_alpha=args.mask_alpha
    )

    # Open source
    cap = cv2.VideoCapture(_resolve_source(args.source))
    if not cap.isOpened():
        print(f"[infer-all-masks] Impossibile aprire: {args.source}")
        sys.exit(4)

    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Stabilize
            if stabilizer is not None:
                frame = stabilizer.stabilize(frame)

            # Detect
            results = detector.detect(frame, read_barcode_text=args.read_text)

            # Draw
            overlay = detector.draw_results(frame, results)

            # Stats overlay
            n_pallets = len(results['pallets'])
            n_barcodes = len(results['barcodes'])
            n_matched = sum(1 for m in results['matches'] if m['pallet'] is not None)

            stats_text = f"P:{n_pallets} B:{n_barcodes} Match:{n_matched}"
            cv2.putText(overlay, stats_text,
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

            # Save
            if args.save_detections and (frame_id % max(1, args.save_every) == 0):
                if n_pallets > 0 or n_barcodes > 0:
                    barcode_reads = [{'data': m.get('text', '')} for m in results['matches']]
                    _save_outputs(frame_id, frame,
                                  results['pallets'],
                                  results['barcodes'],
                                  barcode_reads,
                                  args.out_dir)

            # Display
            if args.display:
                cv2.imshow("infer-all-masks", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

            # Print stats ogni 30 frame
            if frame_id % 30 == 0:
                print(f"[Frame {frame_id}] {stats_text}")

    finally:
        cap.release()
        detector.close()
        if args.display:
            cv2.destroyAllWindows()
        print(f"\n[infer-all-masks] Elaborati {frame_id} frame")


def main() -> None:
    args = build_parser().parse_args()

    if args.cmd == "infer-pallets-seg":
        infer_pallets_seg(args)
    elif args.cmd == "infer-barcodes-det":
        infer_barcodes_det(args)
    elif args.cmd == "infer-all":
        infer_all(args)
    elif args.cmd == "infer-all-masks":
        infer_all_masks(args)
    else:
        print(f"[ERROR] Comando sconosciuto: {args.cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()

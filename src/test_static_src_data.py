#!/usr/bin/env python3
"""
FILE: src/cli/test_static_src_data.py

Batch test su immagini statiche in src/data:
- DualModelDetector (pallet+barcode)
- Salva immagini annotate
- Log CSV (frames + rilevamenti) e export Excel (2 fogli)
- Opzionale: quality gate (salta inferenza su frame scadenti)
- Opzionale: temporal smoother (se vuoi “simulare” una sequenza di frame)
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.inference.dual_model_detector import DualModelDetector

from src.inference.csv_logger import (
    ensure_log_files,
    append_frame_row,
    append_detections_rows,
)

from src.inference.excel_exporter import export_csvs_to_excel

from src.inference.utils.frame_quality import FrameQuality, QualityGate, QualityGateConfig
from src.inference.utils.temporal_smoother import TemporalSmoother, TemporalSmootherConfig


def list_images(data_dir: Path):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    return sorted([p for p in data_dir.rglob("*") if p.suffix.lower() in exts])


def main():
    parser = argparse.ArgumentParser(description="Batch test immagini statiche in src/data")
    parser.add_argument("--data-dir", default="src/data", help="Cartella immagini (default: src/data)")
    parser.add_argument("--model-dir", default="src/model", help="Directory modelli")
    parser.add_argument("--hef-pallet", default="best_pallet.hef")
    parser.add_argument("--hef-barcode", default="best_barcode.hef")

    parser.add_argument("--conf-pallet", type=float, default=0.60)
    parser.add_argument("--conf-barcode", type=float, default=0.80)
    parser.add_argument("--iou-pallet", type=float, default=0.55)
    parser.add_argument("--iou-barcode", type=float, default=0.45)

    parser.add_argument("--read-text", action="store_true", help="OCR barcode (se abilitato nel detector)")

    # Output run
    parser.add_argument("--runs-dir", default="runs_static", help="Root output run")
    parser.add_argument("--save-annotated", action="store_true", help="Salva immagini annotate (consigliato)")
    parser.add_argument("--img-out-format", default="jpg", choices=["jpg", "png"])

    # Quality gate
    parser.add_argument("--quality-gate", action="store_true", help="Salta inferenza/log se frame scadente")
    parser.add_argument("--blur-min", type=float, default=60.0)
    parser.add_argument("--luma-min", type=float, default=25.0)
    parser.add_argument("--std-min", type=float, default=8.0)
    parser.add_argument("--quality-resize", type=int, default=320)

    # Temporal smoothing (opzionale su sequenza immagini)
    parser.add_argument("--temporal-smooth", action="store_true",
                        help="Applica temporal smoothing tra immagini (utile se la cartella contiene frame di una sequenza)")
    parser.add_argument("--ts-alpha", type=float, default=0.6)
    parser.add_argument("--ts-iou", type=float, default=0.2)
    parser.add_argument("--ts-max-age", type=int, default=10)
    parser.add_argument("--ts-min-hits", type=int, default=2)

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"❌ data-dir non esiste: {data_dir}")

    images = list_images(data_dir)
    print(f"[Data] Trovate {len(images)} immagini in: {data_dir}")
    if not images:
        raise SystemExit("❌ Nessuna immagine trovata.")

    # Run folder
    run_dir = Path(args.runs_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_img_dir = run_dir / "images"
    out_log_dir = run_dir / "logs"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_log_dir.mkdir(parents=True, exist_ok=True)

    frames_csv = out_log_dir / "frames.csv"
    detections_csv = out_log_dir / "rilevamenti.csv"
    ensure_log_files(frames_csv, detections_csv)

    # Detector
    model_dir = Path(args.model_dir)
    detector = DualModelDetector(
        pallet_hef=str(model_dir / args.hef_pallet),
        barcode_hef=str(model_dir / args.hef_barcode),
        conf_pallet=args.conf_pallet,
        conf_barcode=args.conf_barcode,
        iou_pallet=args.iou_pallet,
        iou_barcode=args.iou_barcode,
    )

    # Quality
    fq = FrameQuality(resize_to=(args.quality_resize, args.quality_resize))
    qgate = None
    if args.quality_gate:
        qgate = QualityGate(QualityGateConfig(
            blur_min=args.blur_min,
            luma_min=args.luma_min,
            std_min=args.std_min,
        ))

    # Temporal smoothing (se vuoi)
    sp = sb = None
    if args.temporal_smooth:
        tcfg = TemporalSmootherConfig(
            alpha=args.ts_alpha,
            iou_match=args.ts_iou,
            max_age=args.ts_max_age,
            min_hits=args.ts_min_hits,
        )
        sp = TemporalSmoother(tcfg)
        sb = TemporalSmoother(tcfg)

    try:
        for idx, img_path in enumerate(images):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[{img_path.name}] ❌ Immagine non leggibile")
                continue

            # Quality metrics + gating
            qm = fq.compute(img)
            allow = True
            if qgate is not None:
                allow = qgate.allow_inference(qm)

            t0 = time.perf_counter()
            if allow:
                results = detector.detect(img, read_barcode_text=args.read_text)
            else:
                results = {"pallets": [], "barcodes": [], "matches": [], "timing_ms": {"total": 0.0}}
            t1 = time.perf_counter()
            inference_ms = (t1 - t0) * 1000.0 if allow else 0.0

            # Temporal smoothing (solo bbox/conf)
            if allow and args.temporal_smooth:
                det_p = [{"bbox": tuple(p["bbox"]), "conf": float(p.get("conf", 0.0))}
                         for p in results.get("pallets", []) if "bbox" in p]
                det_b = [{"bbox": tuple(b["bbox"]), "conf": float(b.get("conf", 0.0))}
                         for b in results.get("barcodes", []) if "bbox" in b]

                sp_out = sp.update(det_p) if sp else det_p
                sb_out = sb.update(det_b) if sb else det_b

                results["pallets"] = [{"bbox": d["bbox"], "conf": d["conf"]} for d in sp_out]
                results["barcodes"] = [{"bbox": d["bbox"], "conf": d["conf"]} for d in sb_out]
                # matches: lasciati come prodotti dal detector (evitiamo regressioni)

            # Annotated image
            if args.save_annotated:
                annot = detector.draw_results(img, results, show_stats=True)

                # overlay qualità (utile in tesi)
                qtxt = f"Q blur={qm.blur_var:.1f} luma={qm.mean_luma:.1f} std={qm.std_luma:.1f} allow={allow}"
                cv2.putText(annot, qtxt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if allow else (0, 0, 255), 2)

                out_path = out_img_dir / f"{img_path.stem}_annot.{args.img_out_format}"
                cv2.imwrite(str(out_path), annot)

            # CSV logging: se quality-gate, logga solo se allow (evita “spazzatura”)
            if (allow or not args.quality_gate):
                n_pallets = len(results.get("pallets", []))
                n_barcodes = len(results.get("barcodes", []))
                n_matched = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)

                append_frame_row(
                    frames_csv,
                    frame_id=idx,
                    fps_target=0.0,           # batch -> no FPS target
                    inference_ms=inference_ms,
                    num_pallets=n_pallets,
                    num_barcodes=n_barcodes,
                    num_matches=n_matched,
                    video_file=str(img_path.name),
                )

                append_detections_rows(
                    detections_csv,
                    frame_id=idx,
                    pallets=results.get("pallets", []),
                    barcodes=results.get("barcodes", []),
                    matches=results.get("matches", []),
                )

            P = len(results.get("pallets", []))
            B = len(results.get("barcodes", []))
            M = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)
            print(f"[{img_path.name}] allow={allow} P={P} B={B} M={M} infer={inference_ms:.1f}ms")

    finally:
        try:
            detector.close()
        except Exception:
            pass

        # Export Excel
        try:
            xlsx_path = export_csvs_to_excel(run_dir, frames_csv, detections_csv, "report.xlsx")
            print(f"[Excel] ✅ Report salvato: {xlsx_path}")
        except Exception as e:
            print(f"[Excel] ❌ Export fallito: {e}")

        print(f"✅ Run salvata in: {run_dir}")


if __name__ == "__main__":
    main()

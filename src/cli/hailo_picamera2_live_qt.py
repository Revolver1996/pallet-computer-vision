#!/usr/bin/env python3
"""
FILE: src/cli/hailo_picamera2_live_qt.py

LIVE DETECTION (Picamera2 + Hailo) - variante TEST:
- DualModelDetector invariato
- Quality gating (FrameQuality + QualityGate) => skip inferenza su frame scadenti
- Temporal smoothing (TemporalSmoother) => bbox più stabili (anti vibrazione)
- Preview/headless, video AVI MJPG, CSV+Excel come nel live originale (ma separato)

Note:
- Per non creare regressioni: questo CLI è separato dal tuo hailo_picamera2_live.py
- Il matching "matches" rimane quello prodotto da DualModelDetector (se interno).
  Se skip frame: matches vuoto.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2

from src.inference.dual_model_detector import DualModelDetector
from src.inference.video_stabilizer import VideoStabilizer
from src.inference.csv_logger import append_frame_row, append_detections_rows
from src.inference.excel_exporter import export_csvs_to_excel


from src.inference.utils.frame_quality import FrameQuality, QualityGate, QualityGateConfig
from src.inference.utils.temporal_smoother import TemporalSmoother, TemporalSmootherConfig


def crop_to_square(image: np.ndarray) -> np.ndarray:
    """Crop immagine a quadrato mantenendo il centro (BGR)."""
    h, w, _ = image.shape
    if w > h:
        w_split = (w - h) // 2
        return np.ascontiguousarray(image[:, w_split:w_split + h])
    if h > w:
        h_split = (h - w) // 2
        return np.ascontiguousarray(image[h_split:h_split + w, :])
    return image


def overlay_quality(annotated: np.ndarray, qm_dict: dict, allow: bool) -> np.ndarray:
    """Overlay compatto delle metriche qualità."""
    txt1 = (
        f"Q blur={qm_dict.get('blur_var', 0):.1f} "
        f"luma={qm_dict.get('mean_luma', 0):.1f} "
        f"std={qm_dict.get('std_luma', 0):.1f}"
    )
    txt2 = "INFER: ON" if allow else "INFER: OFF (LOW QUALITY)"
    color = (0, 255, 0) if allow else (0, 0, 255)

    cv2.putText(annotated, txt1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(annotated, txt2, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return annotated


def main():
    parser = argparse.ArgumentParser(description="Live Hailo detection con Picamera2 (QT test CLI)")

    # Modelli
    parser.add_argument("--model-dir", default="src/model", help="Directory modelli")
    parser.add_argument("--hef-pallet", default="best_pallet.hef", help="File HEF pallet")
    parser.add_argument("--hef-barcode", default="best_barcode.hef", help="File HEF barcode")

    parser.add_argument("--conf-pallet", type=float, default=0.30, help="Soglia confidenza pallet")
    parser.add_argument("--conf-barcode", type=float, default=0.70, help="Soglia confidenza barcode")
    parser.add_argument("--iou-pallet", type=float, default=0.50, help="IoU NMS pallet")
    parser.add_argument("--iou-barcode", type=float, default=0.45, help="IoU NMS barcode")

    parser.add_argument("--read-text", action="store_true", help="Leggi testo barcode (OCR)")
    parser.add_argument("--save-video", action="store_true", help="Registra video")
    parser.add_argument("--out-dir", default="src/outputs/live_qt", help="Output (video + csv)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS")

    # Headless (SSH)
    parser.add_argument("--no-preview", action="store_true",
                        help="Esecuzione headless: niente finestre, stop con Ctrl+C")

    # Fix colore
    parser.add_argument("--swap-rb", action="store_true",
                        help="Swap canali R<->B (usa se vedi dominante blu)")

    # Stabilizzazione SOLO output (come nel tuo live)
    parser.add_argument("--stabilize", action="store_true",
                        help="Stabilizza SOLO preview/video (non inferenza)")
    parser.add_argument("--stabilize-radius", type=int, default=30)
    parser.add_argument("--stabilize-downscale", type=float, default=0.5)
    parser.add_argument("--stabilize-skip", type=int, default=1)

    # Logging
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--print-every", type=int, default=30)

    # Quality gate
    parser.add_argument("--quality-gate", action="store_true",
                        help="Salta inferenza/log se frame è mosso/buio/piatto")
    parser.add_argument("--blur-min", type=float, default=60.0)
    parser.add_argument("--luma-min", type=float, default=25.0)
    parser.add_argument("--std-min", type=float, default=8.0)
    parser.add_argument("--quality-resize", type=int, default=320,
                        help="Downscale NxN per metriche qualità")

    # Temporal smoother
    parser.add_argument("--temporal-smooth", action="store_true",
                        help="Stabilizza detection tra frame (EMA + IoU)")
    parser.add_argument("--ts-alpha", type=float, default=0.6)
    parser.add_argument("--ts-iou", type=float, default=0.2)
    parser.add_argument("--ts-max-age", type=int, default=10)
    parser.add_argument("--ts-min-hits", type=int, default=2)

    # Camera
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--square", action="store_true",
                        help="Forza output quadrato acquisendo width=height (override)")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_csv = out_dir / "frames.csv"
    detections_csv = out_dir / "rilevamenti.csv"

    if args.square:
        side = min(args.width, args.height)
        args.width = side
        args.height = side

    # Setup detector
    model_dir = Path(args.model_dir)
    print("\n[Setup] Caricamento modelli...")
    detector = DualModelDetector(
        pallet_hef=str(model_dir / args.hef_pallet),
        barcode_hef=str(model_dir / args.hef_barcode),
        conf_pallet=args.conf_pallet,
        conf_barcode=args.conf_barcode,
        iou_pallet=args.iou_pallet,
        iou_barcode=args.iou_barcode,
    )

    # Quality gate
    fq = FrameQuality(resize_to=(args.quality_resize, args.quality_resize))
    qgate = None
    if args.quality_gate:
        qgate = QualityGate(QualityGateConfig(
            blur_min=args.blur_min,
            luma_min=args.luma_min,
            std_min=args.std_min,
        ))

    # Temporal smoothing
    smooth_pallet = None
    smooth_barcode = None
    if args.temporal_smooth:
        tcfg = TemporalSmootherConfig(
            alpha=args.ts_alpha,
            iou_match=args.ts_iou,
            max_age=args.ts_max_age,
            min_hits=args.ts_min_hits,
        )
        smooth_pallet = TemporalSmoother(tcfg)
        smooth_barcode = TemporalSmoother(tcfg)

    # Stabilizer (solo output)
    stabilizer = None
    if args.stabilize:
        stabilizer = VideoStabilizer(
            smoothing_radius=args.stabilize_radius,
            downscale=args.stabilize_downscale,
            frame_skip=max(1, args.stabilize_skip),
        )

    # Setup Picamera2
    print("[Setup] Configurazione Picamera2...")
    picam2 = Picamera2()

    video_w, video_h = args.width, args.height

    # ✅ Torniamo a XRGB8888 (come il live che ti funzionava)
    # Su molti setup RPi/libcamera, XRGB arriva in memoria come BGRA/XBGR -> conversione BGRA2BGR.
    main_config = {"size": (video_w, video_h), "format": "XRGB8888"}

    config = picam2.create_preview_configuration(
        main=main_config,
        controls={"FrameRate": args.fps}
    )
    picam2.configure(config)

    # Video writer
    video_writer = None
    video_path = ""
    if args.save_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = str(out_dir / f"detection_qt_{timestamp}.avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out_side = min(video_w, video_h)
        out_size = (out_side, out_side)
        video_writer = cv2.VideoWriter(video_path, fourcc, args.fps, out_size)
        print(f"[Video] Registrazione in: {video_path}")

    print("\n" + "=" * 60)
    print("🎥 PICAMERA2 + HAILO LIVE (QT TEST CLI)")
    print("=" * 60)
    print(f"Resolution (main): {video_w}x{video_h}")
    print(f"Output (cropped square): {min(video_w, video_h)}x{min(video_w, video_h)}")
    print(f"FPS target: {args.fps}")
    print(f"OCR barcode: {args.read_text}")
    print(f"Quality gate: {args.quality_gate}")
    print(f"Temporal smooth: {args.temporal_smooth}")
    print(f"Stabilize output: {bool(stabilizer)}")
    print(f"Swap R<->B: {args.swap_rb}")
    print(f"Preview: {'OFF (headless)' if args.no_preview else 'ON'}")
    print(f"CSV: {frames_csv} | {detections_csv}")
    print(f"Excel: {out_dir / 'report.xlsx'} (a fine run)")
    if not args.no_preview:
        print("\nControlli:")
        print("  [q] - Esci")
        print("  [s] - Screenshot")
        print("  [SPACE] - Pausa/Resume")
    else:
        print("\nHeadless: stop con Ctrl+C")
    print("=" * 60 + "\n")

    picam2.start()

    frame_id = 0
    paused = False

    try:
        while True:
            # XRGB8888 => array a 4 canali; su RPi spesso mappato come BGRA in memoria
            frame_main = picam2.capture_array("main")

            # ✅ Conversione robusta: BGRA -> BGR
            frame_bgr = cv2.cvtColor(frame_main, cv2.COLOR_BGRA2BGR)

            # Fallback manuale (se resta blu): swap R<->B
            if args.swap_rb:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Crop a quadrato (coerenza inferenza/draw/video)
            frame_square = crop_to_square(frame_bgr)

            if not paused:
                # Quality metrics + gate
                qm = fq.compute(frame_square)
                qm_dict = {"blur_var": qm.blur_var, "mean_luma": qm.mean_luma, "std_luma": qm.std_luma}
                allow = True
                if qgate is not None:
                    allow = qgate.allow_inference(qm)

                if allow:
                    t0 = time.perf_counter()
                    results = detector.detect(frame_square, read_barcode_text=args.read_text)
                    t1 = time.perf_counter()
                    inference_ms = (t1 - t0) * 1000.0

                    # Temporal smoothing (solo bbox+conf)
                    if smooth_pallet is not None:
                        det_p = [{"bbox": tuple(p["bbox"]), "conf": float(p.get("conf", 0.0))}
                                 for p in results.get("pallets", []) if "bbox" in p]
                        sp = smooth_pallet.update(det_p)
                        results["pallets"] = [{"bbox": d["bbox"], "conf": d["conf"]} for d in sp]

                    if smooth_barcode is not None:
                        det_b = [{"bbox": tuple(b["bbox"]), "conf": float(b.get("conf", 0.0))}
                                 for b in results.get("barcodes", []) if "bbox" in b]
                        sb = smooth_barcode.update(det_b)
                        results["barcodes"] = [{"bbox": d["bbox"], "conf": d["conf"]} for d in sb]

                    annotated = detector.draw_results(frame_square, results, show_stats=True)

                else:
                    results = {"pallets": [], "barcodes": [], "matches": []}
                    inference_ms = 0.0
                    annotated = frame_square.copy()
                    cv2.putText(annotated, "SKIP: LOW QUALITY", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                # overlay qualità sempre
                annotated = overlay_quality(annotated, qm_dict, allow)

                # stabilizza SOLO output (dopo draw)
                if stabilizer is not None:
                    annotated = stabilizer.stabilize(annotated)

                # video
                if video_writer:
                    video_writer.write(annotated)

                # logging
                do_log = (frame_id % max(1, args.log_every)) == 0
                if do_log and (allow or not args.quality_gate):
                    n_pallets = len(results.get("pallets", []))
                    n_barcodes = len(results.get("barcodes", []))
                    n_matched = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)

                    append_frame_row(
                        frames_csv,
                        frame_id=frame_id,
                        fps_target=float(args.fps),
                        inference_ms=inference_ms,
                        num_pallets=n_pallets,
                        num_barcodes=n_barcodes,
                        num_matches=n_matched,
                        video_file=Path(video_path).name if video_path else "",
                    )

                    append_detections_rows(
                        detections_csv,
                        frame_id=frame_id,
                        pallets=results.get("pallets", []),
                        barcodes=results.get("barcodes", []),
                        matches=results.get("matches", []),
                    )

                # status console
                if (frame_id % max(1, args.print_every)) == 0:
                    n_pallets = len(results.get("pallets", []))
                    n_barcodes = len(results.get("barcodes", []))
                    n_matched = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)
                    print(f"[LiveQT] frame={frame_id} inferenza={inference_ms:.1f}ms "
                          f"P={n_pallets} B={n_barcodes} Match={n_matched} "
                          f"blur={qm_dict['blur_var']:.1f} luma={qm_dict['mean_luma']:.1f} std={qm_dict['std_luma']:.1f} "
                          f"allow={allow}")

            else:
                annotated = frame_square.copy()
                cv2.putText(annotated, "PAUSED", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

            # preview
            if not args.no_preview:
                cv2.imshow("Hailo Dual Detection - Picamera2 (QT TEST)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\n[Exit] Chiusura.")
                    break
                elif key == ord("s"):
                    screenshot_path = str(out_dir / f"screenshot_{frame_id:06d}.jpg")
                    cv2.imwrite(screenshot_path, annotated)
                    print(f"[Screenshot] Salvato: {screenshot_path}")
                elif key == ord(" "):
                    paused = not paused
                    if paused and args.temporal_smooth:
                        smooth_pallet.reset()
                        smooth_barcode.reset()
                    print(f"[Pausa] {'ON' if paused else 'OFF'}")

            frame_id += 1

    except KeyboardInterrupt:
        print("\n[Exit] Interrotto da utente (Ctrl+C)")

    finally:
        print(f"\n[Stats] Frame processati: {frame_id}")
        try:
            picam2.stop()
            picam2.close()
        except Exception:
            pass

        try:
            detector.close()
        except Exception:
            pass

        if video_writer:
            try:
                video_writer.release()
                print(f"[Video] Salvato: {video_path}")
            except Exception:
                pass

        if not args.no_preview:
            cv2.destroyAllWindows()

        try:
            xlsx_path = export_csvs_to_excel(out_dir, frames_csv, detections_csv, "report.xlsx")
            print(f"[Excel] Report salvato: {xlsx_path}")
        except Exception as e:
            print(f"[Excel] Export fallito: {e}")

        print("[Exit] ✅ Chiuso correttamente\n")


if __name__ == "__main__":
    main()

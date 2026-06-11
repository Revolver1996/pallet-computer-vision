#!/usr/bin/env python3
"""
FILE: src/cli/hailo_picamera2_live.py

LIVE DETECTION con Raspberry Pi Camera Module + Hailo
- Pallet + Barcode dual model
- Video AVI MJPG (semplice)
- Stabilizzazione opzionale SOLO per output video/preview (NON per inferenza)
- Logging CSV tabellare
- Modalità headless (--no-preview) per esecuzione via SSH senza display (Qt/X11)
- Export report Excel .xlsx (2 fogli) a fine run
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


def crop_to_square(image: np.ndarray) -> np.ndarray:
    """Crop immagine a quadrato mantenendo il centro (BGR/RGB uguale)."""
    h, w, _ = image.shape
    if w > h:
        w_split = (w - h) // 2
        return np.ascontiguousarray(image[:, w_split:w_split + h])
    if h > w:
        h_split = (h - w) // 2
        return np.ascontiguousarray(image[h_split:h_split + w, :])
    return image


def blur_score_laplacian(frame_bgr: np.ndarray) -> float:
    """
    Metrica semplice di sfocatura:
    più è ALTA, più l’immagine è nitida; se è bassa, c’è blur (motion/focus).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    parser = argparse.ArgumentParser(description="Live Hailo detection con Picamera2")
    parser.add_argument("--model-dir", default="src/model", help="Directory modelli")
    parser.add_argument("--hef-pallet", default="best_pallet.hef", help="File HEF pallet")
    parser.add_argument("--hef-barcode", default="best_barcode.hef", help="File HEF barcode")

    parser.add_argument("--conf-pallet", type=float, default=0.30, help="Soglia confidenza pallet")
    parser.add_argument("--conf-barcode", type=float, default=0.70, help="Soglia confidenza barcode")
    parser.add_argument("--iou-pallet", type=float, default=0.50, help="IoU NMS pallet")
    parser.add_argument("--iou-barcode", type=float, default=0.45, help="IoU NMS barcode")

    parser.add_argument("--read-text", action="store_true", help="Leggi testo barcode (OCR)")
    parser.add_argument("--save-video", action="store_true", help="Registra video")
    parser.add_argument("--out-dir", default="src/outputs/live", help="Output (video + csv)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS")

    # Headless (SSH)
    parser.add_argument("--no-preview", action="store_true",
                        help="Esecuzione headless: niente finestre, stop con Ctrl+C")

    # Stabilizzazione (solo output)
    parser.add_argument("--stabilize", action="store_true",
                        help="Stabilizza SOLO preview/video (non inferenza)")
    parser.add_argument("--stabilize-radius", type=int, default=30)
    parser.add_argument("--stabilize-downscale", type=float, default=0.5)
    parser.add_argument("--stabilize-skip", type=int, default=1)

    # Logging
    parser.add_argument("--log-every", type=int, default=1,
                        help="Scrivi CSV ogni N frame (default 1)")
    parser.add_argument("--print-every", type=int, default=30,
                        help="Stampa stato console ogni N frame (default 30)")

    # Blur monitor (opzionale)
    parser.add_argument("--print-blur", action="store_true",
                        help="Stampa metrica sfocatura (debug)")
    parser.add_argument("--blur-warn", type=float, default=50.0,
                        help="Soglia sotto cui considerare 'sfocato' (solo warning)")

    # Risoluzione camera
    parser.add_argument("--width", type=int, default=1280, help="Larghezza stream main")
    parser.add_argument("--height", type=int, default=960, help="Altezza stream main")
    parser.add_argument("--square", action="store_true",
                        help="Forza output quadrato acquisendo direttamente width=height (override)")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_csv = out_dir / "frames.csv"
    detections_csv = out_dir / "rilevamenti.csv"

    # Override per output quadrato se richiesto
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
    main_config = {"size": (video_w, video_h), "format": "XRGB8888"}

    config = picam2.create_preview_configuration(
        main=main_config,
        controls={"FrameRate": args.fps}
    )
    picam2.configure(config)

    # Video writer (AVI MJPG semplice)
    video_writer = None
    video_path = ""
    if args.save_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = str(out_dir / f"detection_{timestamp}.avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")

        # Salviamo frame quadrato: se input è rettangolare, croppiamo a quadrato
        out_side = min(video_w, video_h)
        out_size = (out_side, out_side)  # (W,H)

        video_writer = cv2.VideoWriter(video_path, fourcc, args.fps, out_size)
        print(f"[Video] Registrazione in: {video_path}")

    print("\n" + "=" * 60)
    print("🎥 PICAMERA2 + HAILO LIVE DETECTION")
    print("=" * 60)
    print(f"Resolution (main): {video_w}x{video_h}")
    print(f"Output (cropped square): {min(video_w, video_h)}x{min(video_w, video_h)}")
    print(f"FPS target: {args.fps}")
    print(f"OCR barcode: {args.read_text}")
    print(f"Stabilize output: {bool(stabilizer)}")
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
            frame_main = picam2.capture_array("main")  # XRGB8888 (RGBA-like)

            # Converti a BGR
            frame_bgr = cv2.cvtColor(frame_main, cv2.COLOR_RGBA2BGR)

            # Crop a quadrato (per coerenza inferenza/draw/video)
            frame_square = crop_to_square(frame_bgr)

            if not paused:
                t0 = time.perf_counter()
                results = detector.detect(frame_square, read_barcode_text=args.read_text)
                t1 = time.perf_counter()

                inference_ms = (t1 - t0) * 1000.0

                annotated = detector.draw_results(frame_square, results, show_stats=True)

                # Stabilizza SOLO output (dopo draw)
                if stabilizer is not None:
                    annotated = stabilizer.stabilize(annotated)

                # Video
                if video_writer:
                    video_writer.write(annotated)

                # CSV logging
                if (frame_id % max(1, args.log_every)) == 0:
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

                # Console status (utile in headless)
                if (frame_id % max(1, args.print_every)) == 0:
                    n_pallets = len(results.get("pallets", []))
                    n_barcodes = len(results.get("barcodes", []))
                    n_matched = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)

                    extra = ""
                    if args.print_blur:
                        b = blur_score_laplacian(frame_square)
                        extra = f" blur={b:.1f}"
                        if b < args.blur_warn:
                            extra += " (SF0CATO?)"

                    print(f"[Live] frame={frame_id} inferenza={inference_ms:.1f}ms P={n_pallets} B={n_barcodes} Match={n_matched}{extra}")

            else:
                annotated = frame_square.copy()
                cv2.putText(annotated, "PAUSED", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

            # Preview solo se non headless
            if not args.no_preview:
                cv2.imshow("Hailo Dual Detection - Picamera2", annotated)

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

        # ✅ EXPORT EXCEL (QUI ERA MANCANTE)
        try:
            xlsx_path = export_csvs_to_excel(out_dir, frames_csv, detections_csv, "report.xlsx")
            print(f"[Excel] Report salvato: {xlsx_path}")
        except Exception as e:
            print(f"[Excel] Export fallito: {e}")

        print("[Exit] ✅ Chiuso correttamente\n")


if __name__ == "__main__":
    main()

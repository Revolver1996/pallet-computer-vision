#!/usr/bin/env python3
"""
FILE: src/cli/hailo_picamera2_live_qt.py

LIVE DETECTION (Picamera2 + Hailo):
- DualModelDetector (pallet + barcode, pyzbar → OCR cascade)
- Quality gate globale (frame) + quality gate LOCALE sul crop barcode
- Temporal smoothing (bbox più stabili)
- Preview/headless, video AVI MJPG, CSV + Excel
- BarcodeLogFilter: logga solo barcode abbinati a pallet
- FpsRateController: rate limiting fps fisso AVI/MJPG
- --no-read-text per disabilitare lettura (default: ON, pyzbar ~1ms)
"""

import argparse
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2

from src.inference.dual_model_detector import DualModelDetector
from src.inference.video_stabilizer import VideoStabilizer
from src.inference.csv_logger import append_frame_row, append_detections_rows
from src.inference.excel_exporter import export_csvs_to_excel

from src.inference.utils.barcode_log_filter import BarcodeLogFilter, BarcodeLogFilterConfig
from src.inference.utils.fps_rate_controller import FpsRateController, FpsRateControllerConfig
from src.inference.utils.frame_quality import FrameQuality, QualityGate, QualityGateConfig
from src.inference.utils.temporal_smoother import TemporalSmoother, TemporalSmootherConfig, iou_xyxy
from src.inference.utils.metric_scale import MetricScaleConfig, MetricScale


# =============================================================================
# Pipeline Profiler
# =============================================================================

class PipelineProfiler:
    """
    Profiler leggero per loop real-time.
    Stampa medie (ms) ogni `print_every` frame dopo warmup.
    """

    def __init__(self, print_every: int = 30, warmup_frames: int = 30, fps_window: int = 120):
        self.print_every = max(1, int(print_every))
        self.warmup_frames = max(0, int(warmup_frames))
        self.fps_window = max(10, int(fps_window))

        self._frame_idx = 0
        self._frame_t0 = None
        self._stage_t0 = {}
        self._acc = defaultdict(float)
        self._acc_frames = 0
        self._dt_window = deque(maxlen=self.fps_window)

    def frame_start(self):
        self._frame_t0 = time.perf_counter()

    def frame_end(self):
        if self._frame_t0 is None:
            return
        t1 = time.perf_counter()
        dt = t1 - self._frame_t0
        self._frame_idx += 1
        self._dt_window.append(dt)

        if self._frame_idx <= self.warmup_frames:
            self._stage_t0.clear()
            return

        self._acc["TOTAL"] += dt
        self._acc_frames += 1

        if self._acc_frames % self.print_every == 0:
            self._print_report()
            self._reset_accumulators()

    def tick(self, stage: str):
        self._stage_t0[stage] = time.perf_counter()

    def tock(self, stage: str):
        t1 = time.perf_counter()
        t0 = self._stage_t0.pop(stage, None)
        if t0 is not None:
            self._acc[stage] += (t1 - t0)

    def _print_report(self):
        n = max(1, self._acc_frames)
        fps = (1.0 / (sum(self._dt_window) / len(self._dt_window))) if self._dt_window else 0.0

        preferred = [
            "A_capture", "Q_quality", "B_infer_total",
            "C_smooth", "D_draw", "E_overlay_stab",
            "F_log", "G_preview", "H_rate_sleep", "TOTAL",
        ]
        keys = list(self._acc.keys())
        ordered = [k for k in preferred if k in self._acc]
        ordered += [k for k in sorted(keys) if k not in ordered]
        parts = [f"{k}={1000.0 * self._acc[k] / n:.1f}ms" for k in ordered]
        print(f"[PROF] frame={self._frame_idx} | FPS~{fps:.2f} | " + " ".join(parts))

    def _reset_accumulators(self):
        self._acc.clear()
        self._acc_frames = 0
        self._stage_t0.clear()


# =============================================================================
# Helpers
# =============================================================================

def crop_to_square(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w > h:
        s = (w - h) // 2
        return np.ascontiguousarray(image[:, s:s + h])
    if h > w:
        s = (h - w) // 2
        return np.ascontiguousarray(image[s:s + w, :])
    return image


def overlay_quality(annotated: np.ndarray, qm_dict: dict, allow: bool) -> np.ndarray:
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


def barcode_crop_blur(image: np.ndarray, bbox: tuple) -> float:
    """
    Calcola la nitidezza (varianza Laplaciano) SUL CROP del barcode.
    Usata per decidere se vale la pena tentare la lettura su questo specifico crop.
    Ritorna 0.0 se il crop è vuoto o troppo piccolo.
    """
    H, W = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(W - 1, int(x1)))
    x2 = max(0, min(W - 1, int(x2)))
    y1 = max(0, min(H - 1, int(y1)))
    y2 = max(0, min(H - 1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Live Hailo detection con Picamera2")

    # Modelli
    parser.add_argument("--model-dir",    default="src/model")
    parser.add_argument("--hef-pallet",   default="best_pallet.hef")
    parser.add_argument("--hef-barcode",  default="best_barcode.hef")
    parser.add_argument("--conf-pallet",  type=float, default=0.30)
    parser.add_argument("--conf-barcode", type=float, default=0.70)
    parser.add_argument("--iou-pallet",   type=float, default=0.50)
    parser.add_argument("--iou-barcode",  type=float, default=0.45)

    # ← CHANGED: default ON, si disabilita con --no-read-text
    parser.add_argument("--no-read-text", action="store_true",
                        help="Disabilita lettura testo barcode (default: attiva)")

    # ← NUOVO: soglia blur locale sul crop barcode
    # Se il crop è più sfocato di questa soglia, skip lettura (evita OCR su blur)
    parser.add_argument("--barcode-blur-min", type=float, default=30.0,
                        help="Varianza Laplaciano minima sul crop barcode per tentare la lettura (0=disabilitato)")
    # ← NUOVO: inference ogni N frame, capture sempre a 30fps
    parser.add_argument("--infer-every", type=int, default=1,
                        help="Esegui inferenza 1 frame ogni N (1=tutti, 2=metà, 3=un terzo...)")

    parser.add_argument("--save-video",  action="store_true")
    parser.add_argument("--out-dir",     default="src/outputs/live_qt")
    parser.add_argument("--fps",         type=int, default=30)
    parser.add_argument("--cm-per-px",   type=float, default=0.0)
    parser.add_argument("--no-preview",  action="store_true")
    parser.add_argument("--swap-rb",     action="store_true")
    parser.add_argument("--stabilize",   action="store_true")
    parser.add_argument("--stabilize-radius",    type=int,   default=30)
    parser.add_argument("--stabilize-downscale", type=float, default=0.5)
    parser.add_argument("--stabilize-skip",      type=int,   default=1)
    parser.add_argument("--log-every",   type=int, default=1)
    parser.add_argument("--print-every", type=int, default=30)

    # Quality gate globale
    parser.add_argument("--quality-gate",    action="store_true")
    parser.add_argument("--blur-min",        type=float, default=60.0)
    parser.add_argument("--luma-min",        type=float, default=25.0)
    parser.add_argument("--std-min",         type=float, default=8.0)
    parser.add_argument("--quality-resize",  type=int,   default=320)

    # Temporal smoother
    parser.add_argument("--temporal-smooth", action="store_true")
    parser.add_argument("--ts-alpha",    type=float, default=0.6)
    parser.add_argument("--ts-iou",      type=float, default=0.2)
    parser.add_argument("--ts-max-age",  type=int,   default=10)
    parser.add_argument("--ts-min-hits", type=int,   default=2)

    # Camera
    parser.add_argument("--width",  type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--square", action="store_true")

    args = parser.parse_args()

    read_barcode_text = not args.no_read_text

    metric = MetricScale(MetricScaleConfig(cm_per_px=args.cm_per_px))
    barcode_filter = BarcodeLogFilter(BarcodeLogFilterConfig(keep_only_matched=True))
    rate = FpsRateController(FpsRateControllerConfig(fps_target=float(args.fps), enabled=True))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_csv = out_dir / "frames.csv"
    detections_csv = out_dir / "rilevamenti.csv"

    if args.square:
        side = min(args.width, args.height)
        args.width = args.height = side

    # --- Detector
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

    # --- Quality gate globale
    fq = FrameQuality(resize_to=(args.quality_resize, args.quality_resize))
    qgate = QualityGate(QualityGateConfig(
        blur_min=args.blur_min,
        luma_min=args.luma_min,
        std_min=args.std_min,
    )) if args.quality_gate else None

    # --- Temporal smoothing
    smooth_pallet = smooth_barcode = None
    if args.temporal_smooth:
        tcfg = TemporalSmootherConfig(
            alpha=args.ts_alpha,
            iou_match=args.ts_iou,
            max_age=args.ts_max_age,
            min_hits=args.ts_min_hits,
        )
        smooth_pallet = TemporalSmoother(tcfg)
        smooth_barcode = TemporalSmoother(tcfg)

    # --- Stabilizer
    stabilizer = VideoStabilizer(
        smoothing_radius=args.stabilize_radius,
        downscale=args.stabilize_downscale,
        frame_skip=max(1, args.stabilize_skip),
    ) if args.stabilize else None

    # --- Picamera2
    print("[Setup] Configurazione Picamera2...")
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "XRGB8888"},
        controls={"FrameRate": args.fps}
    )
    picam2.configure(config)

    # --- Video writer
    video_writer = None
    video_path = ""
    if args.save_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = str(out_dir / f"detection_qt_{timestamp}.avi")
        out_side = min(args.width, args.height)
        video_writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*"MJPG"),
            args.fps, (out_side, out_side)
        )
        print(f"[Video] Registrazione in: {video_path}")

    print("\n" + "=" * 60)
    print("🎥 PICAMERA2 + HAILO LIVE")
    print("=" * 60)
    print(f"Resolution:       {args.width}x{args.height}  →  square {min(args.width, args.height)}px")
    print(f"FPS target:       {args.fps}")
    print(f"Lettura barcode:  {'ON (pyzbar→OCR)' if read_barcode_text else 'OFF'}")
    print(f"Blur crop min:    {args.barcode_blur_min} (0=disabilitato)")
    print(f"Quality gate:     {args.quality_gate}")
    print(f"Temporal smooth:  {args.temporal_smooth}")
    print(f"Stabilize output: {bool(stabilizer)}")
    print(f"Preview:          {'OFF (headless)' if args.no_preview else 'ON'}")
    print(f"Output dir:       {out_dir}")
    if not args.no_preview:
        print("\n[q] Esci  [s] Screenshot  [SPACE] Pausa")
    else:
        print("\nHeadless: stop con Ctrl+C")
    print("=" * 60 + "\n")

    picam2.start()

    frame_id = 0
    paused = False
    prof = PipelineProfiler(print_every=args.print_every, warmup_frames=30)

    # ID "sticky" pallet
    pallet_assoc_id_by_bbox = {}
    PALLET_ASSOC_IOU_MIN = 0.70
    # subito prima di: while True:
    last_results = {"pallets": [], "barcodes": [], "matches": []}  # ← cache iniziale

    def _sticky_pallet_id(pallet_bbox):
        best_key, best_iou = None, 0.0
        for k in pallet_assoc_id_by_bbox:
            i = iou_xyxy(tuple(pallet_bbox), tuple(k))
            if i > best_iou:
                best_iou, best_key = i, k
        if best_key is not None and best_iou >= PALLET_ASSOC_IOU_MIN:
            return pallet_assoc_id_by_bbox[best_key], best_key
        new_key = tuple(pallet_bbox)
        pallet_assoc_id_by_bbox[new_key] = int(frame_id)
        return int(frame_id), new_key


    try:
        while True:
            prof.frame_start()
            rate.start_frame()

            # ----------------------------------------------------------------
            # A: capture
            # ----------------------------------------------------------------
            prof.tick("A_capture")
            frame_main = picam2.capture_array("main")
            frame_bgr = cv2.cvtColor(frame_main, cv2.COLOR_BGRA2BGR)
            if args.swap_rb:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_square = crop_to_square(frame_bgr)
            prof.tock("A_capture")

            if not paused:

                # ------------------------------------------------------------
                # Q: quality gate globale sul frame
                # ------------------------------------------------------------
                prof.tick("Q_quality")
                qm = fq.compute(frame_square)
                qm_dict = {
                    "blur_var":   qm.blur_var,
                    "mean_luma":  qm.mean_luma,
                    "std_luma":   qm.std_luma,
                }
                allow = qgate.allow_inference(qm) if qgate else True
                prof.tock("Q_quality")

                if allow:

                    # --------------------------------------------------------
                    # B: inferenza Hailo (senza lettura testo: fatta dopo)
                    # --------------------------------------------------------
                    prof.tick("B_infer_total")
                    t0 = time.perf_counter()

                    # ← CHANGED: read_barcode_text=False qui, lettura fatta
                    # DOPO il quality gate locale sul crop (vedi blocco sotto)
                    do_infer = (frame_id % max(1, args.infer_every)) == 0

                    if do_infer:
                        results = detector.detect(frame_square, read_barcode_text=read_barcode_text)
                        last_results = results  # cache per i frame saltati
                    else:
                        results = last_results  # riusa ultimi risultati
                        inference_ms = 0.0

                    inference_ms = (time.perf_counter() - t0) * 1000.0
                    prof.tock("B_infer_total")



                    # --------------------------------------------------------
                    # DEBUG (ogni 30 frame)
                    # --------------------------------------------------------
                    if frame_id % 30 == 0:
                        pallets  = results.get("pallets", [])
                        barcodes = results.get("barcodes", [])
                        matches  = results.get("matches", [])
                        print(f"[DBG] frame={frame_id} P={len(pallets)} B={len(barcodes)} M={len(matches)}")

                        if barcodes:
                            b0 = barcodes[0]
                            decoded0 = b0.get("decoded", [])
                            print("[DBG] bc[0] text:", repr(b0.get("text", "")))
                            print("[DBG] bc[0] testo_barcode:", repr(b0.get("testo_barcode", "")))
                            print("[DBG] bc[0] crop_blur:", b0.get("crop_blur", "n/a"))
                            if decoded0:
                                print("[DBG] bc[0] pyzbar payload:", repr(decoded0[0].get("data", "")),
                                      "| type:", decoded0[0].get("type", ""))
                            else:
                                print("[DBG] bc[0] pyzbar: [] (non decodificato)")

                        if matches:
                            m0 = matches[0]
                            print("[DBG] match[0] text:", repr(m0.get("text", "")))
                            dec = m0.get("decoded", [])
                            print("[DBG] match[0] pyzbar:", repr(dec[0].get("data", "")) if dec else "[]")

                    # --------------------------------------------------------
                    # C: temporal smoothing
                    # --------------------------------------------------------
                    prof.tick("C_smooth")

                    if smooth_pallet is not None:
                        orig_pallets = [p for p in results.get("pallets", []) if "bbox" in p]
                        sp = smooth_pallet.update(
                            [{"bbox": tuple(p["bbox"]), "conf": float(p.get("conf", 0.0))} for p in orig_pallets]
                        )
                        new_pallets = []
                        for s in sp:
                            best = max(orig_pallets, key=lambda o: iou_xyxy(s["bbox"], tuple(o["bbox"])), default=None)
                            out = dict(best) if best else {}
                            out["bbox"] = s["bbox"]
                            out["conf"] = float(s.get("conf", out.get("conf", 0.0)))
                            new_pallets.append(out)
                        results["pallets"] = new_pallets

                    if smooth_barcode is not None:
                        orig_barcodes = [b for b in results.get("barcodes", []) if "bbox" in b]
                        sb = smooth_barcode.update(
                            [{"bbox": tuple(b["bbox"]), "conf": float(b.get("conf", 0.0))} for b in orig_barcodes]
                        )
                        new_barcodes = []
                        for s in sb:
                            best = max(orig_barcodes, key=lambda o: iou_xyxy(s["bbox"], tuple(o["bbox"])), default=None)
                            out = dict(best) if best else {}
                            out["bbox"] = s["bbox"]
                            out["conf"] = float(s.get("conf", out.get("conf", 0.0)))
                            new_barcodes.append(out)
                        results["barcodes"] = new_barcodes

                        # ← CHANGED: riallinea testo nei matches dopo smoothing
                        for match in results.get("matches", []):
                            bc_in_match = match.get("barcode")
                            if bc_in_match is None:
                                continue
                            best_smooth = max(
                                new_barcodes,
                                key=lambda nb: iou_xyxy(tuple(bc_in_match.get("bbox", (0,0,0,0))), tuple(nb["bbox"])),
                                default=None,
                            )
                            if best_smooth and iou_xyxy(
                                tuple(bc_in_match.get("bbox", (0,0,0,0))), tuple(best_smooth["bbox"])
                            ) > 0.1:
                                match["barcode"] = best_smooth
                                match["text"]          = best_smooth.get("text", "")
                                match["testo_barcode"] = best_smooth.get("testo_barcode", "")
                                match["decoded"]       = best_smooth.get("decoded", [])

                    prof.tock("C_smooth")

                    # --------------------------------------------------------
                    # D: draw
                    # --------------------------------------------------------
                    prof.tick("D_draw")
                    annotated = detector.draw_results(frame_square, results, show_stats=True)
                    prof.tock("D_draw")

                else:
                    # frame scartato dal quality gate globale
                    results = {"pallets": [], "barcodes": [], "matches": []}
                    inference_ms = 0.0
                    annotated = frame_square.copy()
                    cv2.putText(annotated, "SKIP: LOW QUALITY", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                # ------------------------------------------------------------
                # E: overlay qualità + stabilizer
                # ------------------------------------------------------------
                prof.tick("E_overlay_stab")
                annotated = overlay_quality(annotated, qm_dict, allow)
                if stabilizer:
                    annotated = stabilizer.stabilize(annotated)
                prof.tock("E_overlay_stab")

                # ------------------------------------------------------------
                # F: logging CSV + video
                # ------------------------------------------------------------
                prof.tick("F_log")

                if video_writer:
                    video_writer.write(annotated)

                do_log = (frame_id % max(1, args.log_every)) == 0
                if do_log and (allow or not args.quality_gate):
                    n_pallets = len(results.get("pallets", []))
                    n_matched = barcode_filter.count_matches(results)

                    append_frame_row(
                        frames_csv,
                        frame_id=frame_id,
                        fps_target=float(args.fps),
                        inference_ms=inference_ms,
                        num_pallets=n_pallets,
                        num_barcodes=len(results.get("barcodes", [])),
                        num_matches=n_matched,
                        video_file=Path(video_path).name if video_path else "",
                    )

                    if metric.enabled():
                        for p in results.get("pallets", []):
                            dims = metric.pallet_dims_cm(p)
                            if dims:
                                p["w_cm"], p["h_cm"], p["area_cm2"] = dims

                    for m in results.get("matches", []):
                        if m.get("pallet") is None:
                            continue
                        pb = m["pallet"].get("bbox")
                        if not pb:
                            continue
                        pid, _ = _sticky_pallet_id(pb)
                        m["pallet_id"] = m["id_pallet_associato"] = pid
                        bc = m.get("barcode", {})
                        if isinstance(bc, dict):
                            bc["pallet_id"] = bc["id_pallet_associato"] = pid

                    append_detections_rows(
                        detections_csv,
                        frame_id=frame_id,
                        pallets=results.get("pallets", []),
                        barcodes=results.get("barcodes", []),
                        matches=results.get("matches", []),
                    )

                prof.tock("F_log")

                # status console
                if (frame_id % max(1, args.print_every)) == 0:
                    n_barcodes_logged = len(barcode_filter.filter_barcodes_for_log(results))
                    n_matched = barcode_filter.count_matches(results)
                    print(
                        f"[Live] frame={frame_id} inf={inference_ms:.1f}ms "
                        f"P={len(results.get('pallets', []))} "
                        f"B={n_barcodes_logged} Match={n_matched} "
                        f"blur={qm_dict['blur_var']:.1f} luma={qm_dict['mean_luma']:.1f} "
                        f"allow={allow}"
                    )

            else:
                # pausa
                annotated = frame_square.copy()
                cv2.putText(annotated, "PAUSED", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

            # ----------------------------------------------------------------
            # G: preview
            # ----------------------------------------------------------------
            if not args.no_preview:
                prof.tick("G_preview")
                cv2.imshow("Hailo Dual Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                prof.tock("G_preview")

                if key == ord("q"):
                    print("\n[Exit] Chiusura.")
                    break
                elif key == ord("s"):
                    shot = str(out_dir / f"screenshot_{frame_id:06d}.jpg")
                    cv2.imwrite(shot, annotated)
                    print(f"[Screenshot] {shot}")
                elif key == ord(" "):
                    paused = not paused
                    if paused and args.temporal_smooth:
                        smooth_pallet.reset()
                        smooth_barcode.reset()
                    print(f"[Pausa] {'ON' if paused else 'OFF'}")

            # ----------------------------------------------------------------
            # H: rate sleep
            # ----------------------------------------------------------------
            prof.tick("H_rate_sleep")
            rate.end_frame_and_sleep()
            prof.tock("H_rate_sleep")

            frame_id += 1
            prof.frame_end()

    except KeyboardInterrupt:
        print("\n[Exit] Ctrl+C")

    finally:
        print(f"\n[Stats] Frame processati: {frame_id}")
        try:
            picam2.stop(); picam2.close()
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
            xlsx = export_csvs_to_excel(out_dir, frames_csv, detections_csv, "report.xlsx")
            print(f"[Excel] {xlsx}")
        except Exception as e:
            print(f"[Excel] Export fallito: {e}")
        print("[Exit] ✅\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
FILE: src/inference/dual_model_detector.py
Dual-model detector con VDevice condiviso e 2 network groups (pallet + barcode)

Base: versione "vecchia" con inverse-letterbox (FUNZIONA con il tuo runner)
Fix/upgrade:
- Filtri barcode (anti box giganti / falsi positivi)
- Matching robusto (prima containment, poi nearest con gating)
- OCR barcode opzionale (default True) + salva testo dentro detection e match
- Struttura pronta per logging CSV (pallet_id nei match)
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from hailo_platform import VDevice, HEF

from .hailo_picamera_runner import HailoPicameraRunner, HailoPicameraConfig
from .barcode_reader import read_barcode_from_crop


class DualModelDetector:
    """
    Detector combinato:
    - Pallet detection
    - Barcode detection
    - Matching barcode -> pallet (robusto)
    - OCR opzionale sul crop del barcode (e salva testo)
    """

    def __init__(
        self,
        pallet_hef: str,
        barcode_hef: str,
        conf_pallet: float = 0.6,
        conf_barcode: float = 0.75,
        iou_pallet: float = 0.45,
        iou_barcode: float = 0.45,
        model_input_size: Tuple[int, int] = (640, 640),
    ):
        self.conf_pallet = conf_pallet
        self.conf_barcode = conf_barcode
        self.iou_pallet = iou_pallet
        self.iou_barcode = iou_barcode
        self.model_input_size = model_input_size  # (W,H) input del modello, es. (640,640)

        # Colori (BGR)
        self.color_pallet = (0, 255, 0)
        self.color_barcode = (255, 0, 0)
        self.color_line = (0, 255, 255)

        # ---------------------------------------------------------------------
        # Barcode guard-rails (anti falsi positivi / box giganti)
        # ---------------------------------------------------------------------
        # Se fai SOLO barcode 1D, questi valori sono buoni.
        # Se vuoi includere QR/Datamatrix (più quadrati), vedi NOTE in basso.
        self.barcode_max_area_ratio = 0.10    # scarta barcode troppo grandi (10% dell'immagine)
        self.barcode_min_area_ratio = 0.0002  # scarta barcode troppo piccoli (0.02% dell'immagine)
        self.barcode_min_aspect = 1.2         # 1D spesso larghi (w/h)
        self.barcode_max_aspect = 15.0        # evita box strisciati assurdi

        # OCR settings
        self.ocr_min_side = 80  # se crop troppo piccolo, upscalo fino a min_side
        self.ocr_try_rotations = True

        # ---------------------------------------------------------------------
        # VDevice + network groups condivisi
        # ---------------------------------------------------------------------
        print(f"[DualModel] Creating VDevice")
        self.vdevice = VDevice()

        # PALLET
        print(f"[DualModel] Loading pallet HEF...")
        pallet_hef_obj = HEF(pallet_hef)
        print(f"[DualModel] Configuring pallet network group...")
        pallet_network_groups = self.vdevice.configure(pallet_hef_obj)
        self.pallet_network_group = pallet_network_groups[0]

        # BARCODE
        print(f"[DualModel] Loading barcode HEF...")
        barcode_hef_obj = HEF(barcode_hef)
        print(f"[DualModel] Configuring barcode network group...")
        barcode_network_groups = self.vdevice.configure(barcode_hef_obj)
        self.barcode_network_group = barcode_network_groups[0]

        # Runner pallet
        print(f"[DualModel] Creating pallet runner...")
        self.pallet_runner = HailoPicameraRunner(
            HailoPicameraConfig(hef_path=pallet_hef, input_size=self.model_input_size),
            vdevice=self.vdevice,
            network_group=self.pallet_network_group,
            hef=pallet_hef_obj
        )

        # Runner barcode
        print(f"[DualModel] Creating barcode runner...")
        self.barcode_runner = HailoPicameraRunner(
            HailoPicameraConfig(hef_path=barcode_hef, input_size=self.model_input_size),
            vdevice=self.vdevice,
            network_group=self.barcode_network_group,
            hef=barcode_hef_obj
        )

        print(f"[DualModel] ✅ Ready!")
        print(f"  - Input size: {self.model_input_size[0]}x{self.model_input_size[1]}")
        print(f"  - Conf pallet: {conf_pallet}, barcode: {conf_barcode}")
        print(f"  - IoU pallet: {iou_pallet}, barcode: {iou_barcode}")

    # =============================================================================
    # LETTERBOX INVERSE MAPPING (FIX)
    # =============================================================================

    @staticmethod
    def _letterbox_params(orig_w: int, orig_h: int, model_w: int = 640, model_h: int = 640):
        """
        Parametri letterbox tipici:
        scale = min(model_w/orig_w, model_h/orig_h)
        poi padding centrato (left/top).
        """
        scale = min(model_w / orig_w, model_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        pad_w = model_w - new_w
        pad_h = model_h - new_h

        left = pad_w // 2
        top = pad_h // 2
        return scale, left, top, new_w, new_h

    @staticmethod
    def _map_bbox_from_letterbox(
            bbox: tuple[int, int, int, int],
            img_shape: tuple[int, int],
            model_size: tuple[int, int] = (640, 640),
    ):
        orig_h, orig_w = img_shape
        model_w, model_h = model_size

        scale, left, top, _, _ = DualModelDetector._letterbox_params(orig_w, orig_h, model_w, model_h)

        x1, y1, x2, y2 = bbox

        # invert padding + scale -> float
        x1 = (x1 - left) / scale
        x2 = (x2 - left) / scale
        y1 = (y1 - top) / scale
        y2 = (y2 - top) / scale

        # ✅ round to int FIRST (così min/max lavorano solo con int)
        x1 = int(round(x1))
        x2 = int(round(x2))
        y1 = int(round(y1))
        y2 = int(round(y2))

        # ✅ clamp con int
        x1 = max(0, min(orig_w - 1, x1))
        x2 = max(0, min(orig_w - 1, x2))
        y1 = max(0, min(orig_h - 1, y1))
        y2 = max(0, min(orig_h - 1, y2))

        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    # =============================================================================
    # MAIN API
    # =============================================================================

    def detect(self, image: np.ndarray, read_barcode_text: bool = True) -> Dict:
        """
        Esegue detection completa:
        1) pallet
        2) barcode
        3) matching robusto
        4) OCR barcode (se abilitato)

        image: BGR (H,W,3)
        """
        img_shape = image.shape[:2]  # (H,W)

        # 1) Pallet inference
        tensors_pallet = self.pallet_runner.infer_raw(image)
        pallet_dets = self._postprocess_pallet_bbox(tensors_pallet, img_shape)

        # 2) Barcode inference
        tensors_barcode = self.barcode_runner.infer_raw(image)
        barcode_dets = self._postprocess_barcode(tensors_barcode, img_shape)

        # 3) Matching barcode -> pallet (robusto)
        matches = self._match_barcode_to_pallet(barcode_dets, pallet_dets)

        # 4) OCR barcode (opzionale) + salva testo su match e su barcode det
        if read_barcode_text and len(matches) > 0:
            H, W = img_shape
            for match in matches:
                bc = match["barcode"]
                x1, y1, x2, y2 = bc["bbox"]

                # clamp
                x1 = max(0, min(W - 1, x1))
                x2 = max(0, min(W - 1, x2))
                y1 = max(0, min(H - 1, y1))
                y2 = max(0, min(H - 1, y2))

                if x2 <= x1 or y2 <= y1:
                    match["text"] = ""
                    bc["text"] = ""
                    continue

                bc_crop = image[y1:y2, x1:x2]
                if bc_crop.size == 0:
                    match["text"] = ""
                    bc["text"] = ""
                    continue

                try:
                    hh, ww = bc_crop.shape[:2]
                    min_side = min(hh, ww)
                    if min_side < self.ocr_min_side:
                        scale = self.ocr_min_side / max(1, min_side)
                        bc_crop = cv2.resize(
                            bc_crop,
                            (int(round(ww * scale)), int(round(hh * scale))),
                            interpolation=cv2.INTER_CUBIC
                        )

                    bc_text = read_barcode_from_crop(bc_crop, try_rotations=self.ocr_try_rotations)
                    text = bc_text[0]["data"] if bc_text else ""

                    match["text"] = text
                    bc["text"] = text  # utile per logging detections.csv
                except Exception:
                    match["text"] = ""
                    bc["text"] = ""

        return {
            "pallets": pallet_dets,
            "barcodes": barcode_dets,
            "matches": matches
        }

    def draw_results(self, image: np.ndarray, results: Dict, show_stats: bool = True) -> np.ndarray:
        """Disegna risultati su immagine."""
        output = image.copy()

        # Pallet bbox
        for det in results.get("pallets", []):
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_pallet, 3)

            text = f"PALLET: {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), self.color_pallet, -1)
            cv2.putText(output, text, (x1 + 5, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Barcode bbox + linee
        for match in results.get("matches", []):
            bc = match["barcode"]
            x1, y1, x2, y2 = bc["bbox"]
            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_barcode, 2)

            # Se OCR presente, mostra testo; altrimenti mostra confidenza
            bc_conf = bc.get("conf", 0.0)
            text = match.get("text", "") or bc.get("text", "")
            if text:
                label = f"BC: {text}"
            else:
                label = f"BC {bc_conf:.2f}"

            cv2.putText(output, label[:28], (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_barcode, 2)

            # Linea barcode -> pallet se matchato
            if match.get("pallet") is not None:
                bc_center = self._get_bbox_center(bc["bbox"])
                pallet_center = self._get_bbox_center(match["pallet"]["bbox"])
                cv2.line(output, bc_center, pallet_center, self.color_line, 2)

        # Stats overlay
        if show_stats:
            n_pallets = len(results.get("pallets", []))
            n_barcodes = len(results.get("barcodes", []))
            n_matched = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)
            stats_text = f"P:{n_pallets} B:{n_barcodes} Match:{n_matched}"
            cv2.putText(output, stats_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        return output

    def close(self):
        """Rilascia risorse."""
        try:
            self.pallet_runner.close()
        except Exception:
            pass
        try:
            self.barcode_runner.close()
        except Exception:
            pass

        if hasattr(self, "vdevice") and self.vdevice is not None:
            print("[DualModel] Releasing shared VDevice")
            self.vdevice = None

    # =============================================================================
    # POSTPROCESS PALLET
    # =============================================================================

    def _postprocess_pallet_bbox(self, tensors: Dict, img_shape: Tuple[int, int]) -> List[Dict]:
        """
        Postprocess pallet detection.
        decode -> bbox in coordinate modello (640x640 padded).
        Poi rimappiamo sull'originale via inverse-letterbox.
        """
        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names = ["best_pallet/conv41", "best_pallet/conv52", "best_pallet/conv62"]
        conf_names = ["best_pallet/conv42", "best_pallet/conv53", "best_pallet/conv63"]
        strides = [8, 16, 32]

        all_boxes, all_scores = [], []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue

            reg = tensors[reg_name]
            conf = tensors[conf_name]
            if reg.ndim == 4:
                reg = reg[0]
            if conf.ndim == 4:
                conf = conf[0]

            # threshold dinamico per scala (come avevi tu)
            if stride == 8:
                conf_thresh = self.conf_pallet * 1.2
            elif stride == 16:
                conf_thresh = self.conf_pallet * 1.0
            else:
                conf_thresh = self.conf_pallet * 0.85

            boxes, scores = decode_yolov8_detection_level(
                reg, conf, stride, self.model_input_size, conf_thresh
            )

            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)

        # max_det alto per scenari "molti pallet"
        keep = nms_boxes(boxes, scores, iou_thresh=self.iou_pallet, max_det=300)
        boxes = boxes[keep]
        scores = scores[keep]

        dets: List[Dict] = []
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            mapped = DualModelDetector._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)),
                img_shape,
                model_size=self.model_input_size
            )
            if mapped is None:
                continue

            mx1, my1, mx2, my2 = mapped
            dets.append({
                "bbox": (mx1, my1, mx2, my2),
                "conf": float(score),
                "class_id": 0,
                "label": "pallet"
            })

        return dets

    # =============================================================================
    # POSTPROCESS BARCODE
    # =============================================================================

    def _postprocess_barcode(self, tensors: Dict, img_shape: Tuple[int, int]) -> List[Dict]:
        """
        Postprocess barcode detection + filtri anti falsi positivi.
        decode -> bbox in coordinate modello (640x640 padded).
        Poi rimappiamo sull'originale via inverse-letterbox.
        """
        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names = ["best_barcode/conv41", "best_barcode/conv52", "best_barcode/conv62"]
        conf_names = ["best_barcode/conv42", "best_barcode/conv53", "best_barcode/conv63"]
        strides = [8, 16, 32]

        all_boxes, all_scores = [], []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue

            reg = tensors[reg_name]
            conf = tensors[conf_name]
            if reg.ndim == 4:
                reg = reg[0]
            if conf.ndim == 4:
                conf = conf[0]

            boxes, scores = decode_yolov8_detection_level(
                reg, conf, stride, self.model_input_size, self.conf_barcode
            )

            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)

        keep = nms_boxes(boxes, scores, iou_thresh=self.iou_barcode, max_det=80)
        boxes = boxes[keep]
        scores = scores[keep]

        H, W = img_shape
        img_area = float(W * H)

        results: List[Dict] = []
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            mapped = DualModelDetector._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)),
                img_shape,
                model_size=self.model_input_size
            )
            if mapped is None:
                continue

            mx1, my1, mx2, my2 = mapped
            bw = mx2 - mx1
            bh = my2 - my1
            if bw <= 0 or bh <= 0:
                continue

            area = float(bw * bh)
            area_ratio = area / img_area
            aspect = float(bw / bh) if bh > 0 else 0.0

            # --- FILTRI BARCODE ---
            if area_ratio > self.barcode_max_area_ratio:
                continue
            if area_ratio < self.barcode_min_area_ratio:
                continue
            if aspect < self.barcode_min_aspect or aspect > self.barcode_max_aspect:
                continue

            results.append({
                "bbox": (mx1, my1, mx2, my2),
                "conf": float(s),
                "class_id": 0,
                "label": "barcode",
                "text": ""  # valorizzato dopo, se OCR
            })

        return results

    # =============================================================================
    # MATCHING BARCODE -> PALLET (robusto)
    # =============================================================================

    def _match_barcode_to_pallet(self, barcode_dets: List[Dict], pallet_dets: List[Dict]) -> List[Dict]:
        """
        Matching robusto:
        1) se il centro del barcode cade DENTRO un pallet -> match certo (pallet_id)
        2) altrimenti nearest, ma con soglia distanza (gating) per evitare match assurdi
        """
        results = []

        if not pallet_dets:
            for bc in barcode_dets:
                results.append({"barcode": bc, "pallet": None, "distance": float("inf")})
            return results

        for bc in barcode_dets:
            bx1, by1, bx2, by2 = bc["bbox"]
            bc_center = self._get_bbox_center(bc["bbox"])

            # 1) containment
            contained = None
            for pid, p in enumerate(pallet_dets):
                px1, py1, px2, py2 = p["bbox"]
                if px1 <= bc_center[0] <= px2 and py1 <= bc_center[1] <= py2:
                    contained = (pid, p)
                    break

            if contained is not None:
                pid, p = contained
                bc["pallet_id"] = pid
                results.append({
                    "barcode": bc,
                    "pallet": p,
                    "distance": 0.0,
                    "pallet_id": pid
                })
                continue

            # 2) nearest con gating
            closest = None
            min_dist = float("inf")
            closest_id = None
            for pid, p in enumerate(pallet_dets):
                pallet_center = self._get_bbox_center(p["bbox"])
                dist = self._distance(bc_center, pallet_center)
                if dist < min_dist:
                    min_dist = dist
                    closest = p
                    closest_id = pid

            # gating: soglia = 0.8 * diagonale bbox barcode (min 80px)
            bw = max(1, bx2 - bx1)
            bh = max(1, by2 - by1)
            gate = max(80.0, 0.8 * float(np.sqrt(bw * bw + bh * bh)))

            if min_dist > gate:
                bc["pallet_id"] = None
                results.append({"barcode": bc, "pallet": None, "distance": float(min_dist)})
            else:
                bc["pallet_id"] = closest_id
                results.append({
                    "barcode": bc,
                    "pallet": closest,
                    "distance": float(min_dist),
                    "pallet_id": closest_id
                })

        return results

    # =============================================================================
    # UTILS
    # =============================================================================

    @staticmethod
    def _get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @staticmethod
    def _distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


"""
NOTE QR/DATAMATRIX:
Se vuoi supportare anche barcode 2D (quadrati), cambia in __init__:
- self.barcode_min_aspect = 0.6
- self.barcode_max_area_ratio = 0.15 (o 0.20)
e magari alza un pelo conf_barcode.
"""

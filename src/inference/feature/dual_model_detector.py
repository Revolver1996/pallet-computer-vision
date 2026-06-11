#!/usr/bin/env python3
"""
FILE: src/inference/dual_model_detector.py

Dual-model detector (pallet + barcode) con:
- Preprocessing input: letterbox a 640x640 (fix per immagini statiche)
- Matching barcode -> pallet (containment + nearest con gating permissivo)
- Lettura barcode: pyzbar (~1ms) -> RapidOCR (~50-100ms) -> Tesseract (~200-400ms)
- Cache bbox OCR: evita rilettura su frame stabili
- Quiet zone: padding 25% sul crop prima di pyzbar
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional

from hailo_platform import VDevice, HEF

from .hailo_picamera_runner import HailoPicameraRunner, HailoPicameraConfig
from .barcode_reader import read_text_and_or_decode_from_crop


class DualModelDetector:

    def __init__(
        self,
        pallet_hef:       str,
        barcode_hef:      str,
        conf_pallet:      float           = 0.6,
        conf_barcode:     float           = 0.85,
        iou_pallet:       float           = 0.45,
        iou_barcode:      float           = 0.45,
        model_input_size: Tuple[int, int] = (640, 640),
        ocr_max_calls:    int             = 2,
        cache_max_age:    int             = 10,
    ):
        self.conf_pallet      = conf_pallet
        self.conf_barcode     = conf_barcode
        self.iou_pallet       = iou_pallet
        self.iou_barcode      = iou_barcode
        self.model_input_size = model_input_size
        self.ocr_max_calls    = ocr_max_calls
        self.cache_max_age    = cache_max_age

        self.color_pallet  = (0, 255, 0)
        self.color_barcode = (255, 0, 0)
        self.color_line    = (0, 255, 255)

        self.barcode_max_area_ratio = 0.10
        self.barcode_min_area_ratio = 0.0002
        self.barcode_min_aspect     = 1.2
        self.barcode_max_aspect     = 15.0

        self.try_rotations = True

        self._barcode_text_cache: Dict[tuple, dict] = {}

        print("[DualModel] Creating VDevice")
        self.vdevice = VDevice()

        print("[DualModel] Loading pallet HEF...")
        pallet_hef_obj            = HEF(pallet_hef)
        pallet_network_groups     = self.vdevice.configure(pallet_hef_obj)
        self.pallet_network_group = pallet_network_groups[0]

        print("[DualModel] Loading barcode HEF...")
        barcode_hef_obj            = HEF(barcode_hef)
        barcode_network_groups     = self.vdevice.configure(barcode_hef_obj)
        self.barcode_network_group = barcode_network_groups[0]

        print("[DualModel] Creating pallet runner...")
        self.pallet_runner = HailoPicameraRunner(
            HailoPicameraConfig(
                hef_path=pallet_hef,
                input_size=self.model_input_size,
            ),
            vdevice=self.vdevice,
            network_group=self.pallet_network_group,
            hef=pallet_hef_obj,
        )

        print("[DualModel] Creating barcode runner...")
        self.barcode_runner = HailoPicameraRunner(
            HailoPicameraConfig(
                hef_path=barcode_hef,
                input_size=self.model_input_size,
            ),
            vdevice=self.vdevice,
            network_group=self.barcode_network_group,
            hef=barcode_hef_obj,
        )

        print("[DualModel] Ready!")
        print(f"  - Input size:    {model_input_size[0]}x{model_input_size[1]}")
        print(f"  - Conf pallet:   {conf_pallet},  barcode: {conf_barcode}")
        print(f"  - IoU  pallet:   {iou_pallet},   barcode: {iou_barcode}")
        print(f"  - OCR max calls: {ocr_max_calls}  |  cache_max_age: {cache_max_age}")

    # =========================================================================
    # PREPROCESSING
    # =========================================================================

    def _preprocess_input(self, image: np.ndarray) -> np.ndarray:
        """
        Letterbox resize a model_input_size (640x640).
        Garantisce: uint8, C-contiguous, BGR, shape (640, 640, 3).
        Necessario per immagini statiche con dimensioni arbitrarie.
        Nel live con Picamera2 l'immagine è già quadrata, ma il check
        h==target_h and w==target_w la fa passare senza resize.
        """
        target_w, target_h = self.model_input_size
        h, w = image.shape[:2]

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        if h == target_h and w == target_w:
            return np.ascontiguousarray(image)

        scale   = min(target_w / w, target_h / h)
        new_w   = int(round(w * scale))
        new_h   = int(round(h * scale))
        top     = (target_h - new_h) // 2
        left    = (target_w - new_w) // 2

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        out     = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        out[top:top + new_h, left:left + new_w] = resized

        return np.ascontiguousarray(out)

    # =========================================================================
    # LETTERBOX INVERSE MAPPING
    # =========================================================================

    @staticmethod
    def _letterbox_params(orig_w, orig_h, model_w=640, model_h=640):
        scale = min(model_w / orig_w, model_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        pad_w = model_w - new_w
        pad_h = model_h - new_h
        return scale, pad_w // 2, pad_h // 2, new_w, new_h

    @staticmethod
    def _map_bbox_from_letterbox(
        bbox:       Tuple[int, int, int, int],
        img_shape:  Tuple[int, int],
        model_size: Tuple[int, int] = (640, 640),
    ) -> Optional[Tuple[int, int, int, int]]:
        orig_h, orig_w = img_shape
        model_w, model_h = model_size
        scale, left, top, _, _ = DualModelDetector._letterbox_params(
            orig_w, orig_h, model_w, model_h
        )
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(orig_w - 1, int(round((x1 - left) / scale))))
        x2 = max(0, min(orig_w - 1, int(round((x2 - left) / scale))))
        y1 = max(0, min(orig_h - 1, int(round((y1 - top)  / scale))))
        y2 = max(0, min(orig_h - 1, int(round((y2 - top)  / scale))))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    # =========================================================================
    # MAIN API
    # =========================================================================

    def detect(self, image: np.ndarray, read_barcode_text: bool = True) -> Dict:
        # salva originale PRIMA del preprocess
        orig_image = image
        orig_shape = image.shape[:2]  # (H_orig, W_orig) es. (960, 960)

        preprocessed = self._preprocess_input(image)  # → 640x640 per Hailo

        tensors_pallet = self.pallet_runner.infer_raw(preprocessed)
        pallet_dets = self._postprocess_pallet_bbox(tensors_pallet, orig_shape)  # ← orig_shape

        tensors_barcode = self.barcode_runner.infer_raw(preprocessed)
        barcode_dets = self._postprocess_barcode(tensors_barcode, orig_shape)  # ← orig_shape

        matches = self._match_barcode_to_pallet(barcode_dets, pallet_dets)

        if read_barcode_text and matches:
            H, W = orig_shape
            for match in matches:
                bc = match["barcode"]
                x1, y1, x2, y2 = bc["bbox"]

                x1 = max(0, min(W - 1, int(x1)))
                x2 = max(0, min(W - 1, int(x2)))
                y1 = max(0, min(H - 1, int(y1)))
                y2 = max(0, min(H - 1, int(y2)))

                if x2 <= x1 or y2 <= y1:
                    self._set_barcode_text(bc, match, "", [])
                    continue

                cache_key = (x1, y1, x2, y2)
                cached = self._barcode_text_cache.get(cache_key)
                if cached is not None and cached["age"] < self.cache_max_age:
                    self._set_barcode_text(bc, match, cached["text"], cached["decoded"])
                    cached["age"] += 1
                    continue

                # quiet zone — crop da orig_image (spazio orig_shape)
                pad = 0.25
                bw = x2 - x1
                bh = y2 - y1
                dx = int(bw * pad)
                dy = int(bh * pad)
                x1e = max(0, x1 - dx)
                x2e = min(W - 1, x2 + dx)
                y1e = max(0, y1 - dy)
                y2e = min(H - 1, y2 + dy)

                bc_crop = orig_image[y1e:y2e, x1e:x2e]  # ← orig_image!
                if bc_crop.size == 0:
                    self._set_barcode_text(bc, match, "", [])
                    continue

                try:
                    out = read_text_and_or_decode_from_crop(
                        bc_crop,
                        do_ocr=True,
                        do_decode=True,
                        try_rotations=self.try_rotations,
                        # RIMOSSO ocr_max_calls → non esiste in barcode_reader
                    )
                    self._set_barcode_text(bc, match, out["ocr_text"], out["decoded"])
                    self._barcode_text_cache[cache_key] = {
                        "text": out["ocr_text"],
                        "decoded": out["decoded"],
                        "age": 0,
                    }
                except Exception as e:
                    print("[BARCODE READ ERROR]", repr(e))
                    self._set_barcode_text(bc, match, "", [])

            self._barcode_text_cache = {
                k: v for k, v in self._barcode_text_cache.items()
                if v["age"] < self.cache_max_age
            }

        return {
            "pallets": pallet_dets,
            "barcodes": barcode_dets,
            "matches": matches,
        }

    # =========================================================================
    # DRAW
    # =========================================================================

    def draw_results(
        self,
        image:      np.ndarray,
        results:    Dict,
        show_stats: bool = True,
    ) -> np.ndarray:
        output = image.copy()

        for det in results.get("pallets", []):
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_pallet, 3)
            text = f"PALLET: {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), self.color_pallet, -1)
            cv2.putText(output, text, (x1 + 5, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        for match in results.get("matches", []):
            bc = match["barcode"]
            x1, y1, x2, y2 = bc["bbox"]
            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_barcode, 2)

            text = (
                match.get("testo_barcode") or match.get("text")
                or bc.get("testo_barcode") or bc.get("text") or ""
            )
            label = f"BC: {text}" if text else f"BC {bc.get('conf', 0.0):.2f}"
            cv2.putText(output, label[:28], (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_barcode, 2)

            if match.get("pallet") is not None:
                cv2.line(output,
                         self._get_bbox_center(bc["bbox"]),
                         self._get_bbox_center(match["pallet"]["bbox"]),
                         self.color_line, 2)

        if show_stats:
            n_pallets  = len(results.get("pallets", []))
            n_barcodes = len(results.get("barcodes", []))
            n_matched  = sum(1 for m in results.get("matches", []) if m.get("pallet") is not None)
            cv2.putText(output, f"P:{n_pallets} B:{n_barcodes} Match:{n_matched}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        return output

    # =========================================================================
    # CLOSE
    # =========================================================================

    def close(self):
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

    # =========================================================================
    # POSTPROCESS PALLET
    # =========================================================================

    def _postprocess_pallet_bbox(
        self,
        tensors:   Dict,
        img_shape: Tuple[int, int],
    ) -> List[Dict]:
        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names  = ["best_pallet/conv41", "best_pallet/conv52", "best_pallet/conv62"]
        conf_names = ["best_pallet/conv42", "best_pallet/conv53", "best_pallet/conv63"]
        strides    = [8, 16, 32]

        all_boxes, all_scores = [], []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue
            reg  = tensors[reg_name];  reg  = reg[0]  if reg.ndim  == 4 else reg
            conf = tensors[conf_name]; conf = conf[0] if conf.ndim == 4 else conf

            thresh = self.conf_pallet * (1.2 if stride == 8 else 1.0 if stride == 16 else 0.85)
            boxes, scores = decode_yolov8_detection_level(
                reg, conf, stride, self.model_input_size, thresh
            )
            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes  = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        keep   = nms_boxes(boxes, scores, iou_thresh=self.iou_pallet, max_det=300)
        boxes, scores = boxes[keep], scores[keep]

        dets = []
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            mapped = self._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)), img_shape, self.model_input_size
            )
            if mapped:
                dets.append({
                    "bbox":     mapped,
                    "conf":     float(score),
                    "class_id": 0,
                    "label":    "pallet",
                })
        return dets

    # =========================================================================
    # POSTPROCESS BARCODE
    # =========================================================================

    def _postprocess_barcode(
        self,
        tensors:   Dict,
        img_shape: Tuple[int, int],
    ) -> List[Dict]:
        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names  = ["best_barcode/conv41", "best_barcode/conv52", "best_barcode/conv62"]
        conf_names = ["best_barcode/conv42", "best_barcode/conv53", "best_barcode/conv63"]
        strides    = [8, 16, 32]

        all_boxes, all_scores = [], []

        for reg_name, conf_name, stride in zip(reg_names, conf_names, strides):
            if reg_name not in tensors or conf_name not in tensors:
                continue
            reg  = tensors[reg_name];  reg  = reg[0]  if reg.ndim  == 4 else reg
            conf = tensors[conf_name]; conf = conf[0] if conf.ndim == 4 else conf

            boxes, scores = decode_yolov8_detection_level(
                reg, conf, stride, self.model_input_size, self.conf_barcode
            )
            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return []

        boxes  = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        keep   = nms_boxes(boxes, scores, iou_thresh=self.iou_barcode, max_det=80)
        boxes, scores = boxes[keep], scores[keep]

        H, W     = img_shape
        img_area = float(W * H)
        results  = []

        for (x1, y1, x2, y2), s in zip(boxes, scores):
            mapped = self._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)), img_shape, self.model_input_size
            )
            if not mapped:
                continue

            mx1, my1, mx2, my2 = mapped
            bw, bh = mx2 - mx1, my2 - my1
            if bw <= 0 or bh <= 0:
                continue

            area_ratio = (bw * bh) / img_area
            aspect     = bw / bh

            if not (self.barcode_min_area_ratio <= area_ratio <= self.barcode_max_area_ratio):
                continue
            if not (self.barcode_min_aspect <= aspect <= self.barcode_max_aspect):
                continue

            results.append({
                "bbox":          mapped,
                "conf":          float(s),
                "class_id":      0,
                "label":         "barcode",
                "text":          "",
                "testo_barcode": "",
                "decoded":       [],
            })

        return results

    # =========================================================================
    # MATCHING BARCODE -> PALLET
    # =========================================================================

    def _match_barcode_to_pallet(
        self,
        barcode_dets: List[Dict],
        pallet_dets:  List[Dict],
    ) -> List[Dict]:
        results = []

        if not pallet_dets:
            for bc in barcode_dets:
                bc["pallet_id"] = None
                bc["id_pallet_associato"] = ""
                results.append({"barcode": bc, "pallet": None, "distance": float("inf")})
            return results

        for bc in barcode_dets:
            bx1, by1, bx2, by2 = bc["bbox"]
            bc_center = self._get_bbox_center(bc["bbox"])

            contained = next(
                (
                    (pid, p) for pid, p in enumerate(pallet_dets)
                    if p["bbox"][0] <= bc_center[0] <= p["bbox"][2]
                    and p["bbox"][1] <= bc_center[1] <= p["bbox"][3]
                ),
                None,
            )

            if contained:
                pid, p = contained
                bc["pallet_id"] = pid
                bc["id_pallet_associato"] = pid
                results.append({
                    "barcode":             bc,
                    "pallet":              p,
                    "distance":            0.0,
                    "pallet_id":           pid,
                    "id_pallet_associato": pid,
                })
                continue

            closest_id, closest, min_dist = min(
                (
                    (pid, p, self._distance(bc_center, self._get_bbox_center(p["bbox"])))
                    for pid, p in enumerate(pallet_dets)
                ),
                key=lambda t: t[2],
            )

            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            gate   = max(200.0, 2.0 * float(np.sqrt(bw * bw + bh * bh)))

            if min_dist > gate:
                bc["pallet_id"] = None
                bc["id_pallet_associato"] = ""
                results.append({
                    "barcode":  bc,
                    "pallet":   None,
                    "distance": float(min_dist),
                })
            else:
                bc["pallet_id"] = closest_id
                bc["id_pallet_associato"] = closest_id
                results.append({
                    "barcode":             bc,
                    "pallet":              closest,
                    "distance":            float(min_dist),
                    "pallet_id":           closest_id,
                    "id_pallet_associato": closest_id,
                })

        return results

    # =========================================================================
    # UTILS
    # =========================================================================

    @staticmethod
    def _get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @staticmethod
    def _distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    @staticmethod
    def _set_barcode_text(
        bc:      Dict,
        match:   Dict,
        text:    str,
        decoded: List[Dict],
    ) -> None:
        text = text or ""
        bc["text"] = bc["testo_barcode"] = text
        bc["decoded"] = decoded
        match["text"] = match["testo_barcode"] = text
        match["decoded"] = decoded
        if bc.get("pallet_id") is not None:
            bc["id_pallet_associato"]    = bc["pallet_id"]
            match["id_pallet_associato"] = bc["pallet_id"]


"""
NOTE QR/DATAMATRIX:
Se vuoi supportare barcode 2D (quadrati), nel __init__:
  self.barcode_min_aspect     = 0.6
  self.barcode_max_area_ratio = 0.20
"""

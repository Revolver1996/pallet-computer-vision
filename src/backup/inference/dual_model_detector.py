#!/usr/bin/env python3
"""
FILE: src/inference/dual_model_detector.py
Dual-model detector con VDevice condiviso e 2 network groups (pallet + barcode)

✅ FIX principale:
- Il runner preprocessa con LETTERBOX (resize + padding).
- Quindi i bbox decodificati sono in coordinate 640x640 "paddate".
- Serve rimappare i bbox sull'immagine originale invertendo scale + padding.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from hailo_platform import VDevice, HEF

from .hailo_picamera_runner import HailoPicameraRunner, HailoPicameraConfig
from .barcode_reader import read_barcode_from_crop


class DualModelDetector:
    """
    Detector combinato ottimizzato per Raspberry Pi Camera + Hailo (static images ok)
    - Pallet detection
    - Barcode detection
    - Matching barcode -> pallet
    - OCR opzionale sul crop del barcode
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
        self.model_input_size = model_input_size  # (W,H) logico per mapping, ma usiamo tuple (640,640)

        # Colori (BGR)
        self.color_pallet = (0, 255, 0)
        self.color_barcode = (255, 0, 0)
        self.color_line = (0, 255, 255)

        # ✅ CREA VDevice condiviso
        print(f"[DualModel] Creating VDevice")
        self.vdevice = VDevice()

        # ✅ CARICA + CONFIGURA PALLET
        print(f"[DualModel] Loading pallet HEF...")
        pallet_hef_obj = HEF(pallet_hef)

        print(f"[DualModel] Configuring pallet network group...")
        pallet_network_groups = self.vdevice.configure(pallet_hef_obj)
        self.pallet_network_group = pallet_network_groups[0]

        # ✅ CARICA + CONFIGURA BARCODE
        print(f"[DualModel] Loading barcode HEF...")
        barcode_hef_obj = HEF(barcode_hef)

        print(f"[DualModel] Configuring barcode network group...")
        barcode_network_groups = self.vdevice.configure(barcode_hef_obj)
        self.barcode_network_group = barcode_network_groups[0]

        # ✅ CREA RUNNER PALLET
        print(f"[DualModel] Creating pallet runner...")
        self.pallet_runner = HailoPicameraRunner(
            HailoPicameraConfig(hef_path=pallet_hef, input_size=self.model_input_size),
            vdevice=self.vdevice,
            network_group=self.pallet_network_group,
            hef=pallet_hef_obj
        )

        # ✅ CREA RUNNER BARCODE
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
        Parametri letterbox identici a quelli tipici: scale = min(model_w/orig_w, model_h/orig_h),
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
        bbox: Tuple[int, int, int, int],
        img_shape: Tuple[int, int],
        model_size: Tuple[int, int] = (640, 640),
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Rimappa bbox da coordinate "model input" (es. 640x640 con padding letterbox)
        a coordinate immagine originale (H,W).

        bbox: (x1,y1,x2,y2) in coordinate 640x640
        img_shape: (H,W) dell'immagine originale
        """
        orig_h, orig_w = img_shape
        model_w, model_h = model_size

        scale, left, top, _, _ = DualModelDetector._letterbox_params(orig_w, orig_h, model_w, model_h)

        x1, y1, x2, y2 = bbox

        # invert padding + scale
        x1 = (x1 - left) / scale
        x2 = (x2 - left) / scale
        y1 = (y1 - top) / scale
        y2 = (y2 - top) / scale

        # clamp
        x1 = int(max(0, min(orig_w - 1, x1)))
        x2 = int(max(0, min(orig_w - 1, x2)))
        y1 = int(max(0, min(orig_h - 1, y1)))
        y2 = int(max(0, min(orig_h - 1, y2)))

        # valid bbox
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    # =============================================================================
    # MAIN API
    # =============================================================================

    def detect(self, image: np.ndarray, read_barcode_text: bool = True) -> Dict:
        """
        Esegue detection completa:
        1) pallet
        2) barcode
        3) matching
        4) OCR opzionale

        image: BGR (H,W,3)
        """
        img_shape = image.shape[:2]  # (H,W)

        # 1) Pallet inference
        tensors_pallet = self.pallet_runner.infer_raw(image)
        pallet_dets = self._postprocess_pallet_bbox(tensors_pallet, img_shape)

        # 2) Barcode inference
        tensors_barcode = self.barcode_runner.infer_raw(image)
        barcode_dets = self._postprocess_barcode(tensors_barcode, img_shape)

        # 3) Matching barcode -> pallet
        matches = self._match_barcode_to_pallet(barcode_dets, pallet_dets)

        # 4) OCR barcode (opzionale)
        if read_barcode_text and len(matches) > 0:
            H, W = img_shape
            for match in matches:
                bc_bbox = match['barcode']['bbox']
                x1, y1, x2, y2 = bc_bbox

                # bbox valid + clamp safety
                x1 = max(0, min(W - 1, x1))
                x2 = max(0, min(W - 1, x2))
                y1 = max(0, min(H - 1, y1))
                y2 = max(0, min(H - 1, y2))

                if x2 <= x1 or y2 <= y1:
                    match['text'] = "Invalid bbox"
                    continue

                bc_crop = image[y1:y2, x1:x2]
                if bc_crop.size == 0:
                    match['text'] = "Empty crop"
                    continue

                # (opzionale ma utile) upscaling minimo per OCR se troppo piccolo
                try:
                    hh, ww = bc_crop.shape[:2]
                    min_side = min(hh, ww)
                    if min_side < 80:
                        scale = 80 / max(1, min_side)
                        bc_crop = cv2.resize(
                            bc_crop,
                            (int(round(ww * scale)), int(round(hh * scale))),
                            interpolation=cv2.INTER_CUBIC
                        )

                    bc_text = read_barcode_from_crop(bc_crop, try_rotations=True)
                    match['text'] = bc_text[0]['data'] if bc_text else "Not readable"
                except Exception as e:
                    match['text'] = f"Error: {str(e)[:40]}"

        return {
            'pallets': pallet_dets,
            'barcodes': barcode_dets,
            'matches': matches
        }

    def draw_results(self, image: np.ndarray, results: Dict, show_stats: bool = True) -> np.ndarray:
        """Disegna risultati detection su immagine."""
        output = image.copy()

        # Pallet bbox
        for det in results.get('pallets', []):
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_pallet, 3)

            text = f"PALLET: {det['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(output, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), self.color_pallet, -1)
            cv2.putText(output, text, (x1 + 5, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Barcode bbox + linee
        for match in results.get('matches', []):
            bc = match['barcode']
            x1, y1, x2, y2 = bc['bbox']

            cv2.rectangle(output, (x1, y1), (x2, y2), self.color_barcode, 2)

            text = f"BC: {match.get('text', 'N/A')}"
            cv2.putText(output, text[:25], (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color_barcode, 2)

            if match.get('pallet') is not None:
                bc_center = self._get_bbox_center(bc['bbox'])
                pallet_center = self._get_bbox_center(match['pallet']['bbox'])
                cv2.line(output, bc_center, pallet_center, self.color_line, 2)

        # Stats
        if show_stats:
            n_pallets = len(results.get('pallets', []))
            n_barcodes = len(results.get('barcodes', []))
            n_matched = sum(1 for m in results.get('matches', []) if m.get('pallet') is not None)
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

        if hasattr(self, 'vdevice') and self.vdevice is not None:
            print("[DualModel] Releasing shared VDevice")
            # cleanup automatico
            self.vdevice = None

    # =============================================================================
    # POSTPROCESS PALLET
    # =============================================================================

    def _postprocess_pallet_bbox(self, tensors: Dict, img_shape: Tuple[int, int]) -> List[Dict]:
        """
        Postprocess pallet detection.
        NOTE: decode produce bbox in coordinate modello (640x640).
              Qui rimappiamo su immagine originale con inverse-letterbox.
        """


        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names = [
            'best_pallet/conv41',  # P3 bbox
            'best_pallet/conv52',  # P4 bbox
            'best_pallet/conv62'   # P5 bbox
        ]
        conf_names = [
            'best_pallet/conv42',  # P3 scores
            'best_pallet/conv53',  # P4 scores
            'best_pallet/conv63'   # P5 scores
        ]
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

            # conf threshold dinamico per scala (come avevi tu)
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

        keep = nms_boxes(boxes, scores, iou_thresh=self.iou_pallet, max_det=200)  # TODO -> rivedere
        boxes = boxes[keep]
        scores = scores[keep]

        H, W = img_shape
        img_area = float(W * H)

        dets: List[Dict] = []
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            # rimappa da 640x640 padded -> originale
            mapped = DualModelDetector._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)),
                img_shape,
                model_size=self.model_input_size
            )
            if mapped is None:
                continue

            x1, y1, x2, y2 = mapped

            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue

            area = float(w * h)
            area_ratio = area / img_area
            aspect_ratio = w / h if h > 0 else 0

            # Filtri (puoi allentarli se perdi pallet lontani) //TODO->OTTIMIZZARE
            #if area_ratio < 0.005 or area_ratio > 0.90:
               # continue
            #if aspect_ratio < 0.3 or aspect_ratio > 3.5:
                #continue

            dets.append({
                'bbox': (x1, y1, x2, y2),
                'conf': float(score),
                'class_id': 0,
                'label': 'pallet'
            })


        return dets

    # =============================================================================
    # POSTPROCESS BARCODE
    # =============================================================================

    def _postprocess_barcode(self, tensors: Dict, img_shape: Tuple[int, int]) -> List[Dict]:
        """
        Postprocess barcode detection.
        NOTE: decode produce bbox in coordinate modello (640x640).
              Qui rimappiamo su immagine originale con inverse-letterbox.
        """
        from .yolov8_postprocess import decode_yolov8_detection_level, nms_boxes

        reg_names = [
            "best_barcode/conv41",
            "best_barcode/conv52",
            "best_barcode/conv62"
        ]
        conf_names = [
            "best_barcode/conv42",
            "best_barcode/conv53",
            "best_barcode/conv63"
        ]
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

        keep = nms_boxes(boxes, scores, iou_thresh=self.iou_barcode, max_det=30)
        boxes = boxes[keep]
        scores = scores[keep]

        results: List[Dict] = []
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            mapped = DualModelDetector._map_bbox_from_letterbox(
                (int(x1), int(y1), int(x2), int(y2)),
                img_shape,
                model_size=self.model_input_size
            )
            if mapped is None:
                continue

            x1, y1, x2, y2 = mapped

            results.append({
                "bbox": (x1, y1, x2, y2),
                "conf": float(s),
                "class_id": 0,
                "label": "barcode"
            })

        return results

    # =============================================================================
    # MATCHING BARCODE -> PALLET
    # =============================================================================

    def _match_barcode_to_pallet(self, barcode_dets: List[Dict], pallet_dets: List[Dict]) -> List[Dict]:
        """
        Associa ogni barcode al pallet più vicino (nearest center).
        (Se vuoi renderlo più robusto: prima containment del centro, poi nearest.)
        """
        results = []
        for bc in barcode_dets:
            bc_center = self._get_bbox_center(bc['bbox'])
            closest_pallet = None
            min_dist = float('inf')

            for pallet in pallet_dets:
                pallet_center = self._get_bbox_center(pallet['bbox'])
                dist = self._distance(bc_center, pallet_center)
                if dist < min_dist:
                    min_dist = dist
                    closest_pallet = pallet

            results.append({
                'barcode': bc,
                'pallet': closest_pallet,
                'distance': float(min_dist)
            })
        return results

    @staticmethod
    def _get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    @staticmethod
    def _distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

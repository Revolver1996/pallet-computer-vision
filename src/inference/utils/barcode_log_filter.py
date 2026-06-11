# src/inference/utils/barcode_log_filter.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


BBox = Tuple[int, int, int, int]


def _bbox_to_key(bbox: Any) -> Optional[BBox]:
    """
    Normalizza bbox a tuple(int,int,int,int) per confronti robusti.
    Accetta list/tuple/np array, ritorna None se bbox mancante o non valida.
    """
    if bbox is None:
        return None
    try:
        x1, y1, x2, y2 = bbox
        return (int(x1), int(y1), int(x2), int(y2))
    except Exception:
        return None


@dataclass(frozen=True)
class BarcodeLogFilterConfig:
    """
    keep_only_matched:
        - True: logga SOLO barcode presenti nei matches con pallet valido.
        - False: passthrough (logga tutti i barcode).
    """
    keep_only_matched: bool = True


class BarcodeLogFilter:
    """
    Filtra i barcode da loggare in base ai matches prodotti dal detector.
    Non cambia risultati/disegno; agisce SOLO sul logging.
    """

    def __init__(self, cfg: BarcodeLogFilterConfig = BarcodeLogFilterConfig()):
        self.cfg = cfg

    def filter_barcodes_for_log(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Input:
            results dict: {"pallets": [...], "barcodes": [...], "matches": [...]}
        Output:
            lista barcode (dict) da passare a append_detections_rows
        """
        barcodes = results.get("barcodes", []) or []
        if not self.cfg.keep_only_matched:
            return list(barcodes)

        matches = results.get("matches", []) or []

        matched_keys = set()
        for m in matches:
            # contiamo solo match "validi" (pallet presente)
            if m.get("pallet") is None:
                continue
            bc = m.get("barcode")
            if isinstance(bc, dict):
                k = _bbox_to_key(bc.get("bbox"))
                if k is not None:
                    matched_keys.add(k)

        if not matched_keys:
            return []

        out: List[Dict[str, Any]] = []
        for b in barcodes:
            if not isinstance(b, dict):
                continue
            k = _bbox_to_key(b.get("bbox"))
            if k is not None and k in matched_keys:
                out.append(b)

        return out

    def count_matches(self, results: Dict[str, Any]) -> int:
        """Numero match con pallet valido."""
        matches = results.get("matches", []) or []
        return sum(1 for m in matches if isinstance(m, dict) and m.get("pallet") is not None)

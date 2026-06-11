# src/inference/utils/metric_scale.py
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple


@dataclass
class MetricScaleConfig:
    """
    Conversione OPERATIVA pixel->cm basata su fattore di scala fisso.
    - Valida se setup camera è stabile (distanza/prospettiva ~ costanti).
    - Non è una misura metrologica (vedi tesi).
    """
    cm_per_px: float = 0.0  # se 0 o negativo, conversione disabilitata


class MetricScale:
    def __init__(self, cfg: MetricScaleConfig):
        self.cfg = cfg

    def enabled(self) -> bool:
        return self.cfg.cm_per_px is not None and float(self.cfg.cm_per_px) > 0.0

    def pallet_dims_cm(self, pallet_det: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
        """
        Ritorna (w_cm, h_cm, area_cm2) per un dict pallet con chiave 'bbox' = [x1,y1,x2,y2].
        Se disabilitato o bbox mancante -> None.
        """
        if not self.enabled():
            return None
        bbox = pallet_det.get("bbox")
        if not bbox or len(bbox) != 4:
            return None

        x1, y1, x2, y2 = bbox
        w_px = max(0, int(x2) - int(x1))
        h_px = max(0, int(y2) - int(y1))

        cm_per_px = float(self.cfg.cm_per_px)
        w_cm = w_px * cm_per_px
        h_cm = h_px * cm_per_px
        area_cm2 = w_cm * h_cm
        return w_cm, h_cm, area_cm2
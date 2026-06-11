# src/inference/utils/fps_rate_controller.py
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FpsRateControllerConfig:
    fps_target: float = 30.0
    enabled: bool = True
    # se vuoi: non dormire mai oltre un certo limite, per evitare “code” in loop strani
    max_sleep_s: float = 0.2


class FpsRateController:
    """
    Rate limiter per loop live:
    - chiami start_frame() all’inizio del while
    - chiami end_frame_and_sleep() alla fine
    Questo evita video accelerati quando il writer usa fps fisso.
    """

    def __init__(self, cfg: FpsRateControllerConfig):
        self.cfg = cfg
        self._t0: Optional[float] = None

        self._period = 1.0 / float(cfg.fps_target) if cfg.fps_target > 0 else 0.0

    def start_frame(self) -> None:
        if not self.cfg.enabled or self._period <= 0:
            self._t0 = None
            return
        self._t0 = time.perf_counter()

    def end_frame_and_sleep(self) -> float:
        """
        Ritorna sleep effettivo (secondi). Se non dorme, ritorna 0.0
        """
        if not self.cfg.enabled or self._period <= 0 or self._t0 is None:
            return 0.0

        elapsed = time.perf_counter() - self._t0
        sleep_s = self._period - elapsed

        if sleep_s > 0:
            if self.cfg.max_sleep_s is not None:
                sleep_s = min(sleep_s, float(self.cfg.max_sleep_s))
            time.sleep(sleep_s)
            return sleep_s

        return 0.0

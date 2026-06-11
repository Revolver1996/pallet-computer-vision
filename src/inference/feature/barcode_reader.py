# src/inference/barcode_reader.py

from typing import List, Dict, Tuple, Optional
import re

import cv2
import numpy as np
from pyzbar.pyzbar import decode, ZBarSymbol

# ── RapidOCR ─────────────────────────────────────────────────────────────────
try:
    from rapidocr_onnxruntime import RapidOCR as _RapidOCR
    _HAVE_RAPID = True
except Exception:
    _RapidOCR   = None
    _HAVE_RAPID = False

# ── Tesseract (solo static test) ─────────────────────────────────────────────
try:
    import pytesseract
    _HAVE_TESSERACT = True
except Exception:
    pytesseract     = None
    _HAVE_TESSERACT = False

# =============================================================================
# Singleton RapidOCR + warm-up all'import
# =============================================================================

_rapid_instance: Optional[object] = None

def _get_rapid() -> Optional[object]:
    global _rapid_instance
    if not _HAVE_RAPID:
        return None
    if _rapid_instance is None:
        _rapid_instance = _RapidOCR()
    return _rapid_instance

def _warmup_rapid() -> None:
    rapid = _get_rapid()
    if rapid is None:
        print("[barcode_reader] RapidOCR non disponibile — solo pyzbar attivo")
        return
    try:
        rapid(np.zeros((32, 200, 3), dtype=np.uint8))
        print("[barcode_reader] RapidOCR warm-up OK")
    except Exception as e:
        print(f"[barcode_reader] RapidOCR warm-up FAILED: {e}")

_warmup_rapid()  # una volta sola all'import del modulo

# =============================================================================
# Utils
# =============================================================================

def expand_bbox(
    xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad: float = 0.20,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = map(int, xyxy)
    w = max(1, x2 - x1);  h = max(1, y2 - y1)
    dx, dy   = int(w * pad), int(h * pad)
    nx1, ny1 = max(0, x1 - dx),     max(0, y1 - dy)
    nx2, ny2 = min(img_w, x2 + dx), min(img_h, y2 + dy)
    return (nx1, ny1, nx2, ny2) if nx2 > nx1 and ny2 > ny1 else None

def _clean_alnum_upper(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", (s or "").upper())

# =============================================================================
# PYZBAR
# =============================================================================

_PYZBAR_SYMBOLS = [
    ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.CODE93,
    ZBarSymbol.EAN13,   ZBarSymbol.EAN8,   ZBarSymbol.QRCODE,
]

def _pyzbar_decode_any(img) -> List[Dict]:
    try:
        res = decode(img, symbols=_PYZBAR_SYMBOLS)
    except Exception:
        return []
    return [
        {
            "data":    r.data.decode("utf-8", errors="ignore"),
            "type":    r.type,
            "rect":    (r.rect.left, r.rect.top, r.rect.width, r.rect.height),
            "quality": getattr(r, "quality", None),
        }
        for r in res
    ]

def _upscale_gray(gray: np.ndarray, target_w: int = 700) -> np.ndarray:
    h, w = gray.shape[:2]
    if w <= 0 or h <= 0 or w >= target_w:
        return gray
    scale = float(target_w) / float(w)
    return cv2.resize(gray, (target_w, int(round(h * scale))),
                      interpolation=cv2.INTER_CUBIC)

def _prepare_gray(img_bgr: np.ndarray) -> np.ndarray:
    """CLAHE + blur + upscale. Non strippa nulla — usato da pyzbar."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return _upscale_gray(gray, target_w=700)

def _find_bar_zone(gray: np.ndarray) -> Tuple[int, int]:
    """
    Individua le righe contenenti le barre tramite row-wise std.
    Alta std = alternanza bianco/nero = barre del codice.
    Restituisce (y_top, y_bot) in pixel sul gray dato.
    Conservativo: margine 20% per non tagliare barre parziali.
    """
    h = gray.shape[0]
    if h < 12:
        return 0, h
    row_std = np.std(gray.astype(np.float32), axis=1)
    thresh  = np.percentile(row_std, 45)
    active  = np.where(row_std >= thresh)[0]
    if len(active) == 0:
        return 0, h
    margin = int(0.20 * h)
    y0 = max(0,     active[0]  - margin)
    y1 = min(h - 1, active[-1] + margin)
    return int(y0), int(y1) + 1

# =============================================================================
# DECODE — pyzbar, lazy con early exit
# =============================================================================

def decode_barcode_payload_from_crop(
    img_cv2_bgr: np.ndarray,
    *,
    try_rotations:    bool = True,
    try_small_angles: bool = False,   # False=live, True=static test
) -> List[Dict]:
    """
    Tentativi pyzbar in ordine crescente di costo.
    Early exit al primo successo.
    """
    # 1) BGR diretto — spesso basta
    out = _pyzbar_decode_any(img_cv2_bgr)
    if out: return out

    # 2) gray CLAHE full
    gray = _prepare_gray(img_cv2_bgr)
    out  = _pyzbar_decode_any(gray)
    if out: return out

    # 3) Otsu ± invert
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    for v in (otsu, 255 - otsu):
        out = _pyzbar_decode_any(v)
        if out: return out

    # 4) Adaptive ± invert
    ad = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7,
    )
    for v in (ad, 255 - ad):
        out = _pyzbar_decode_any(v)
        if out: return out

    # 5) Strip alle sole barre (esclude testo etichetta sopra/sotto)
    y0, y1   = _find_bar_zone(gray)
    stripped = gray[y0:y1, :]
    if stripped.shape[0] >= 8:
        s_otsu = cv2.threshold(stripped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        for v in (stripped, s_otsu, 255 - s_otsu):
            out = _pyzbar_decode_any(v)
            if out: return out

    # 6) piccoli angoli ±10° (solo static test — costoso)
    if try_small_angles:
        cx, cy = gray.shape[1] / 2, gray.shape[0] / 2
        for ang in (-10, -5, 5, 10):
            M   = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            rot = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
            out = _pyzbar_decode_any(rot)
            if out: return out

    # 7) rotazioni 90 / 180 / 270
    if try_rotations:
        for rc in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            out = _pyzbar_decode_any(cv2.rotate(gray, rc))
            if out: return out

    return []

# =============================================================================
# OCR — RapidOCR → Tesseract (solo static test)
# =============================================================================

_MIN_SCORE_STRIP = 5   # soglia leniente per strip ristretto (già isolato)
_MIN_SCORE_FULL  = 9   # soglia severa per crop intero (molto rumoroso)

def _score_code(s: str) -> int:
    """
    Qualità della stringa OCR.
    Non applicato al payload pyzbar (sempre trusted).
    """
    if not s or len(s) < 4:
        return -999
    n     = len(s)
    score = 0
    if n >= 8:   score += 4
    elif n >= 6: score += 2
    elif n >= 4: score += 1
    if 4 <= n <= 25: score += 2
    if s.isdigit() and n in (8, 12, 13, 18): score += 6   # EAN/GTIN standard
    if len(set(s)) < 3: score -= 5                         # scarsa varietà
    # sequenze numeriche duplicate → due righe etichetta concatenate
    groups = re.findall(r'\d{2,}', s)
    if any(groups.count(g) > 1 for g in groups):
        score -= 10
    return score

def _ocr_rapid(img_bgr: np.ndarray) -> str:
    rapid = _get_rapid()
    if rapid is None:
        return ""
    try:
        result, _ = rapid(img_bgr)
        if not result:
            return ""
        texts = [r[1] for r in result if r and len(r) >= 2 and r[1]]
        return _clean_alnum_upper(" ".join(texts))
    except Exception:
        return ""

_CFG_TESS = (
    "--oem 3 --psm 7 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

def _ocr_tesseract(img_bgr: np.ndarray) -> str:
    if not _HAVE_TESSERACT:
        return ""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    try:
        c1 = _clean_alnum_upper(pytesseract.image_to_string(otsu,       config=_CFG_TESS))
        c2 = _clean_alnum_upper(pytesseract.image_to_string(255 - otsu, config=_CFG_TESS))
        return c1 if _score_code(c1) >= _score_code(c2) else c2
    except Exception:
        return ""

def _try_ocr(strip: np.ndarray, min_score: int, allow_tesseract: bool) -> str:
    """Prova RapidOCR (e opzionalmente Tesseract) su un crop. '' se sotto soglia."""
    if strip is None or strip.size == 0 or min(strip.shape[:2]) < 4:
        return ""
    txt = _ocr_rapid(strip)
    if _score_code(txt) >= min_score:
        return txt
    if allow_tesseract:
        txt = _ocr_tesseract(strip)
        if _score_code(txt) >= min_score:
            return txt
    return ""

def ocr_text_from_crop(
    img_cv2_bgr: np.ndarray,
    *,
    allow_full_crop:  bool = False,   # False=live, True=static test
    allow_tesseract:  bool = False,   # False=live, True=static test
) -> str:
    """
    Lettura OCR del testo human-readable del barcode.

    Strategia bottom-first (priorità ai numeri sotto le barre):
      1) bottom 25%  → cifre immediatamente sotto le barre (standard EAN/CODE128)
      2) bottom 40%  → quiet zone più ampia
      3) top 25%     → etichette con testo sopra le barre (raro)
      4) crop intero → last resort, solo static test, soglia alta

    Tesseract mai sul live (allow_tesseract=False di default).
    Mai restituisce testo sotto soglia.
    """
    h = img_cv2_bgr.shape[0]

    # 1) bottom 25% — testo direttamente sotto le barre
    txt = _try_ocr(
        img_cv2_bgr[max(0, int(h * 0.75)):, :],
        _MIN_SCORE_STRIP, allow_tesseract,
    )
    if txt: return txt

    # 2) bottom 40% — barcode con quiet zone ampia
    txt = _try_ocr(
        img_cv2_bgr[max(0, int(h * 0.60)):, :],
        _MIN_SCORE_STRIP, allow_tesseract,
    )
    if txt: return txt

    # 3) top 25% — etichette con testo sopra (fallback)
    txt = _try_ocr(
        img_cv2_bgr[:max(1, int(h * 0.25)), :],
        _MIN_SCORE_STRIP, allow_tesseract,
    )
    if txt: return txt

    # 4) crop intero — solo static test, soglia alta
    if allow_full_crop:
        txt = _try_ocr(img_cv2_bgr, _MIN_SCORE_FULL, allow_tesseract)
        if txt: return txt

    return ""   # mai spazzatura

# =============================================================================
# High-level API
# =============================================================================

def read_text_and_or_decode_from_crop(
    img_cv2_bgr: np.ndarray,
    *,
    do_ocr:           bool = True,
    do_decode:        bool = True,
    try_rotations:    bool = True,
    try_small_angles: bool = False,
    allow_full_crop:  bool = False,
    allow_tesseract:  bool = False,
) -> Dict:
    """
    API principale.

    Cascade:
      1) pyzbar → payload sempre trusted
      2) RapidOCR bottom-strip → solo se pyzbar fallisce
      3) Tesseract / full crop → solo se allow_tesseract/allow_full_crop=True

    Parametri live:    defaults (tutto False)
    Parametri static:  try_small_angles=True, allow_full_crop=True, allow_tesseract=True
    """
    decoded:  List[Dict] = []
    ocr_text: str        = ""

    if do_decode:
        decoded = decode_barcode_payload_from_crop(
            img_cv2_bgr,
            try_rotations=try_rotations,
            try_small_angles=try_small_angles,
        )

    if do_ocr:
        if decoded and decoded[0].get("data"):
            # payload pyzbar: trusted, zero filtro score
            ocr_text = _clean_alnum_upper(decoded[0]["data"])
        else:
            # fallback OCR: bottom-first, filtro score attivo
            ocr_text = ocr_text_from_crop(
                img_cv2_bgr,
                allow_full_crop=allow_full_crop,
                allow_tesseract=allow_tesseract,
            )

    return {"ocr_text": ocr_text, "decoded": decoded}


def read_barcodes_from_detection_results(
    image_cv2: np.ndarray,
    detections,
    barcode_class_index: int   = 1,
    expand_pad:          float = 0.20,
    do_ocr:              bool  = True,
    do_decode:           bool  = True,
    try_rotations:       bool  = True,
) -> List[Dict]:
    """Utility per uso diretto su detection boxes grezze (x1,y1,x2,y2,cls,conf)."""
    H, W    = image_cv2.shape[:2]
    results = []
    for (x1, y1, x2, y2, cls_id, conf) in detections:
        if int(cls_id) != int(barcode_class_index):
            continue
        bx1, by1, bx2, by2 = map(int, (x1, y1, x2, y2))
        expanded = expand_bbox((bx1, by1, bx2, by2), W, H, pad=expand_pad)
        if not expanded:
            continue
        cx1, cy1, cx2, cy2 = expanded
        crop = image_cv2[cy1:cy2, cx1:cx2].copy()
        if crop.size == 0:
            continue
        out = read_text_and_or_decode_from_crop(
            crop,
            do_ocr=do_ocr,
            do_decode=do_decode,
            try_rotations=try_rotations,
        )
        results.append({
            "bbox":          (bx1, by1, bx2, by2),
            "bbox_expanded": (cx1, cy1, cx2, cy2),
            "class":         int(cls_id),
            "conf":          float(conf),
            "decoded":       out["decoded"],
            "ocr_text":      out["ocr_text"],
        })
    return results

# src/inference/barcode_reader.py

from typing import List, Dict, Tuple, Optional
import re

import cv2
from PIL import Image, ImageOps
from pyzbar.pyzbar import decode, ZBarSymbol

try:
    import pytesseract  # type: ignore
    _HAVE_TESSERACT = True
except Exception:
    pytesseract = None
    _HAVE_TESSERACT = False


_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_MIN_SCORE = 8

_PYZBAR_SYMBOLS = [
    ZBarSymbol.CODE128, ZBarSymbol.CODE39,
    ZBarSymbol.EAN13, ZBarSymbol.EAN8,
    ZBarSymbol.CODE93, ZBarSymbol.QRCODE,
]

_CFG_FAST = (
    "--oem 3 --psm 7 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)


# ===========================
# Utils
# ===========================

def expand_bbox(
    xyxy: Tuple[int, int, int, int],
    img_w: int, img_h: int,
    pad: float = 0.15,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    dx, dy = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return (
        max(0, x1 - dx), max(0, y1 - dy),
        min(img_w, x2 + dx), min(img_h, y2 + dy),
    )


def pil_from_cv2(img_cv2) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))


def _clean_alnum_upper(s: str) -> str:
    return _ALNUM_RE.sub("", (s or "").upper())


# ===========================
# PYZBAR (primario, ~1ms)
# ===========================

def _preprocess_for_pyzbar(pil_img: Image.Image, target_width: int = 600) -> Image.Image:
    im = pil_img.convert("L")
    im = ImageOps.autocontrast(im)
    w, h = im.size
    if w < target_width:
        new_h = int(h * (target_width / w))
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = Image.LANCZOS
        im = im.resize((target_width, new_h), resample=resample)
    return im


def _pyzbar_decode(pil_img: Image.Image) -> List[Dict]:
    try:
        res = decode(pil_img, symbols=_PYZBAR_SYMBOLS)
    except Exception:
        return []
    return [
        {
            "data": r.data.decode("utf-8", errors="ignore"),
            "type": r.type,
            "rect": (r.rect.left, r.rect.top, r.rect.width, r.rect.height),
            "quality": getattr(r, "quality", None),
        }
        for r in res
    ]


def _decode_pyzbar_full(img_cv2, try_rotations: bool = True) -> List[Dict]:
    """
    Tenta il decode pyzbar con varianti progressive.
    Termina appena trova qualcosa (early-exit).
    """
    pil = _preprocess_for_pyzbar(pil_from_cv2(img_cv2))

    out = _pyzbar_decode(pil)
    if out:
        return out

    # binarizzazione hard (stampa a basso contrasto)
    out = _pyzbar_decode(pil.point(lambda p: 255 if p > 160 else 0))
    if out:
        return out

    # invertita (etichetta scura su sfondo chiaro)
    out = _pyzbar_decode(pil.point(lambda p: 0 if p > 160 else 255))
    if out:
        return out

    if try_rotations:
        for angle in (90, 270, 180):
            out = _pyzbar_decode(pil.rotate(angle, expand=True))
            if out:
                return out

    return []


# ===========================
# OCR Tesseract (fallback, ~300ms)
# Usato SOLO se pyzbar fallisce
# ===========================

def _isolate_text_strip(gray: "cv2.Mat") -> "cv2.Mat":
    """
    Trova automaticamente la banda di testo human-readable
    analizzando la varianza riga per riga.
    Le barre hanno alta varianza, il testo puro molto meno.
    """
    h, w = gray.shape
    row_vars = [float(gray[r, :].var()) for r in range(h)]
    max_var = max(row_vars) if row_vars else 1.0
    threshold = max_var * 0.25

    text_start = int(h * 0.7)  # default geometrico
    for r in range(h - 1, -1, -1):
        if row_vars[r] > threshold:
            text_start = r + 1
            break

    strip = gray[text_start:h, :]
    # strip troppo piccola → usa fallback geometrico
    if strip.shape[0] < 8:
        strip = gray[int(h * 0.75):h, :]

    return strip


def _score_code(s: str) -> int:
    if not s:
        return -999
    n = len(s)
    if n < 6:
        return -999
    score = 3
    if 6 <= n <= 20:
        score += 3
    if s.isdigit() and n in (13, 18):
        score += 6
    if n >= 8:
        score += 2
    if n >= 10:
        score += 1
    if len(set(s)) < 3:
        score -= 4
    return score


def _tesseract_once(img, cfg: str) -> str:
    try:
        return _clean_alnum_upper(pytesseract.image_to_string(img, config=cfg))
    except Exception:
        return ""


def _ocr_on_strip(strip_gray: "cv2.Mat") -> str:
    """
    OCR su strip già isolata. Max 2 varianti, 2 call Tesseract totali.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

    # blur PRIMA dell'upscale
    g = cv2.GaussianBlur(strip_gray, (3, 3), 0)
    g = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # variante 1: Otsu + dilation
    otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    otsu_d = cv2.dilate(otsu, kernel, iterations=1)
    cand1 = _tesseract_once(otsu_d, _CFG_FAST)
    score1 = _score_code(cand1)
    if score1 >= _MIN_SCORE:
        return cand1

    # variante 2: Adaptive + dilation (fallback illuminazione non uniforme)
    ad = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    ad_d = cv2.dilate(ad, kernel, iterations=1)
    cand2 = _tesseract_once(ad_d, _CFG_FAST)
    score2 = _score_code(cand2)

    best = cand2 if score2 > score1 else cand1
    best_score = max(score1, score2)
    return best if best_score >= _MIN_SCORE else ""


def _ocr_fallback(img_cv2_bgr: "cv2.Mat", try_rotations: bool = False) -> str:
    """
    Fallback OCR: chiamato solo se pyzbar ha fallito completamente.
    Isola automaticamente la strip di testo prima di passare a Tesseract.
    """
    if not _HAVE_TESSERACT:
        return ""

    gray = cv2.cvtColor(img_cv2_bgr, cv2.COLOR_BGR2GRAY)

    # taglio laterale minimo
    h, w = gray.shape
    mx = int(w * 0.05)
    if w - 2 * mx > 10:
        gray = gray[:, mx: w - mx]

    strip = _isolate_text_strip(gray)
    result = _ocr_on_strip(strip)
    if result:
        return result

    # rotazioni solo se esplicitamente richiesto
    if try_rotations:
        for rot in (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE):
            r = _ocr_on_strip(cv2.rotate(strip, rot))
            if r:
                return r

    return ""


# ===========================
# High-level helpers
# ===========================

def read_text_and_or_decode_from_crop(
    img_cv2_bgr,
    *,
    do_ocr: bool = True,
    do_decode: bool = True,       # ← True di default (era False: bug architetturale)
    try_rotations: bool = False,
) -> Dict[str, object]:
    """
    Strategia a cascata:
      1. pyzbar decode (C, ~1ms) → se OK, usa payload come testo (0ms OCR)
      2. Solo se pyzbar fallisce → OCR Tesseract su strip isolata (~300ms)

    Returns:
      "ocr_text": str        (A–Z0–9)
      "decoded":  list[dict] (payload pyzbar)
    """
    decoded: List[Dict] = []
    ocr_text = ""

    # --- step 1: pyzbar (sempre, è gratuito) ---
    if do_decode:
        decoded = _decode_pyzbar_full(img_cv2_bgr, try_rotations=try_rotations)

    # --- step 2: testo ---
    if do_ocr:
        if decoded and decoded[0].get("data"):
            # pyzbar ha decodificato → testo = payload, 0 chiamate Tesseract
            ocr_text = _clean_alnum_upper(decoded[0]["data"])
        else:
            # pyzbar fallito → OCR come last resort
            ocr_text = _ocr_fallback(img_cv2_bgr, try_rotations=try_rotations)

    return {"ocr_text": ocr_text, "decoded": decoded}


def read_barcodes_from_detection_results(
    image_cv2,
    detections,
    *,
    barcode_class_index: int = 1,
    expand_pad: float = 0.12,
    do_ocr: bool = True,
    do_decode: bool = True,       # ← True di default
    try_rotations: bool = False,
) -> List[Dict]:
    """
    Processa tutti i barcode rilevati da YOLO in un'immagine.

    Args:
        image_cv2:           immagine BGR completa (numpy)
        detections:          iterable di (x1, y1, x2, y2, cls_id, conf)
        barcode_class_index: indice classe barcode nel modello YOLO
        expand_pad:          padding relativo attorno alla bbox
        do_ocr:              abilita lettura testo human-readable
        do_decode:           abilita decode payload pyzbar
        try_rotations:       abilita rotazioni (più accurato ma più lento)
    """
    H, W = image_cv2.shape[:2]
    results: List[Dict] = []

    for (x1, y1, x2, y2, cls_id, conf) in detections:
        if int(cls_id) != int(barcode_class_index):
            continue

        bx1, by1, bx2, by2 = map(int, (x1, y1, x2, y2))
        cx1, cy1, cx2, cy2 = expand_bbox((bx1, by1, bx2, by2), W, H, pad=expand_pad)
        crop = image_cv2[cy1:cy2, cx1:cx2].copy()

        out = read_text_and_or_decode_from_crop(
            crop,
            do_ocr=do_ocr,
            do_decode=do_decode,
            try_rotations=try_rotations,
        )

        results.append({
            "bbox": (bx1, by1, bx2, by2),
            "bbox_expanded": (cx1, cy1, cx2, cy2),
            "class": int(cls_id),
            "conf": float(conf),
            "decoded": out["decoded"],
            "ocr_text": out["ocr_text"],
        })

    return results

# src/inference/barcode_reader.py
from typing import List, Dict, Tuple
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from pyzbar.pyzbar import decode, ZBarSymbol
import cv2
import math

def expand_bbox(xyxy: Tuple[int,int,int,int], img_w: int, img_h: int, pad=0.15):
    x1,y1,x2,y2 = xyxy
    w = x2 - x1
    h = y2 - y1
    dx = int(w * pad)
    dy = int(h * pad)
    nx1 = max(0, x1 - dx)
    ny1 = max(0, y1 - dy)
    nx2 = min(img_w, x2 + dx)
    ny2 = min(img_h, y2 + dy)
    return nx1, ny1, nx2, ny2

def pil_from_cv2(img_cv2):
    # cv2: BGR -> PIL RGB
    return Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))

def preprocess_for_decode(pil_img: Image.Image, target_width=400):
    im = pil_img.convert("L")
    im = ImageOps.autocontrast(im)

    w, h = im.size
    if w < target_width:
        new_h = int(h * (target_width / w))
        # Pillow >= 10: Image.Resampling.LANCZOS
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:  # Pillow < 10
            resample = Image.LANCZOS  # alias storico / ANTIALIAS
        im = im.resize((target_width, new_h), resample=resample)

    return im

def try_decode_pyzbar(pil_img: Image.Image):
    try:
        res = decode(pil_img, symbols=[ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.EAN13,
                                        ZBarSymbol.QRCODE, ZBarSymbol.EAN8, ZBarSymbol.CODE93])
    except Exception:
        res = []
    out = []
    for r in res:
        out.append({
            "data": r.data.decode("utf-8", errors="ignore"),
            "type": r.type,
            "rect": (r.rect.left, r.rect.top, r.rect.width, r.rect.height),
            "quality": getattr(r, "quality", None),
        })
    return out

def read_barcode_from_crop(img_cv2, try_rotations=True, pad=0.15):
    """
    Input: crop in cv2 (BGR)
    Returns: list of decoded barcodes (maybe empty)
    """
    img_h, img_w = img_cv2.shape[:2]
    pil = pil_from_cv2(img_cv2)
    pil_proc = preprocess_for_decode(pil)
    out = try_decode_pyzbar(pil_proc)
    if out:
        return out

    if try_rotations:
        # try 90/270 degrees
        for angle in (90, 270):
            pil_r = pil_proc.rotate(angle, expand=True)
            out = try_decode_pyzbar(pil_r)
            if out:
                return out

    # As fallback: apply slight blur/threshold variants
    pil_bin = pil_proc.point(lambda p: 255 if p > 180 else 0)
    out = try_decode_pyzbar(pil_bin)
    if out:
        return out
    return []

def read_barcodes_from_detection_results(image_cv2, detections, barcode_class_index=1, expand_pad=0.12):
    """
    image_cv2: full BGR image (numpy)
    detections: iterable of detection objects or boxes (x1,y1,x2,y2, cls, conf)
      Adapt to your model's result format. This function expects a list of tuples.
    returns: list of dicts: {bbox, cls, conf, barcodes: [ {data,type} ]}
    """
    H, W = image_cv2.shape[:2]
    results = []
    for (x1,y1,x2,y2, cls_id, conf) in detections:
        if int(cls_id) != int(barcode_class_index):
            continue
        bx1,by1,bx2,by2 = map(int,(x1,y1,x2,y2))
        ex = expand_bbox((bx1,by1,bx2,by2), W, H, pad=expand_pad)
        cx1,cy1,cx2,cy2 = ex
        crop = image_cv2[cy1:cy2, cx1:cx2].copy()
        decoded = read_barcode_from_crop(crop, try_rotations=True, pad=expand_pad)
        results.append({
            "bbox": (bx1,by1,bx2,by2),
            "bbox_expanded": (cx1,cy1,cx2,cy2),
            "class": int(cls_id),
            "conf": float(conf),
            "decoded": decoded  # list
        })
    return results

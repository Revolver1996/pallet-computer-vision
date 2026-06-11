import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

# Excel in ITA spesso usa ; come separatore
CSV_DELIMITER = ";"

FRAMES_HEADER = [
    "data_ora",
    "id_frame",
    "fps_impostati",
    "tempo_inferenza_ms",
    "pallet_rilevati",
    "barcode_rilevati",
    "barcode_abbinati_a_pallet",
    "file_video",
]

DETECTIONS_HEADER = [
    "data_ora",
    "id_frame",
    "tipo_oggetto",
    "id_oggetto",
    "confidenza",
    "x1", "y1", "x2", "y2",
    "larghezza_px",
    "altezza_px",
    "area_px2",
    "id_pallet_associato",
    "testo_barcode",
    "larghezza_cm",
    "altezza_cm",
    "area_cm2",
]


def _ensure_csv_with_header(csv_path: Path, header: List[str]) -> None:
    """
    Crea il CSV con intestazione se non esiste o è vuoto.
    Nota: utf-8-sig aiuta Excel a leggere bene UTF-8 (accenti).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if (not csv_path.exists()) or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=CSV_DELIMITER, lineterminator="\n")
            writer.writerow(header)


def ensure_log_files(frames_csv: Path, detections_csv: Path) -> None:
    """Forza la creazione immediata dei due file con intestazione."""
    _ensure_csv_with_header(frames_csv, FRAMES_HEADER)
    _ensure_csv_with_header(detections_csv, DETECTIONS_HEADER)


def append_frame_row(
    frames_csv: Path,
    *,
    frame_id: int,
    fps_target: float,
    inference_ms: float,
    num_pallets: int,
    num_barcodes: int,
    num_matches: int,
    video_file: str = "",
    now: Optional[datetime] = None,
) -> None:
    _ensure_csv_with_header(frames_csv, FRAMES_HEADER)
    now = now or datetime.now()

    row = [
        now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        int(frame_id),
        float(fps_target),
        round(float(inference_ms), 2),
        int(num_pallets),
        int(num_barcodes),
        int(num_matches),
        str(video_file or ""),
    ]

    with frames_csv.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=CSV_DELIMITER, lineterminator="\n")
        writer.writerow(row)


# ------------------------- helpers robusti -------------------------

def _as_bbox(det: Dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    b = det.get("bbox")
    if not b or len(b) != 4:
        return None
    return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))


def _iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0 else 0.0


def _get_barcode_text(det: Dict[str, Any]) -> str:
    # Priorità: campo "da tesi" -> OCR -> text legacy
    return (
        det.get("testo_barcode", "")
        or det.get("ocr_text", "")
        or det.get("text", "")
        or ""
    )


def _get_pallet_assoc(det: Dict[str, Any]) -> Any:
    # ritorna "" se non c'è
    v = det.get("id_pallet_associato", det.get("pallet_id", ""))
    return "" if v is None else v


def _best_match_by_iou(
    bbox: Tuple[int, int, int, int],
    candidates: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]],
    iou_min: float = 0.80,
) -> Optional[Dict[str, Any]]:
    best = None
    best_iou = 0.0
    for cb, cdet in candidates:
        i = _iou_xyxy(bbox, cb)
        if i > best_iou:
            best_iou = i
            best = cdet
    if best is not None and best_iou >= iou_min:
        return best
    return None


# ------------------------- main writer -------------------------

def append_detections_rows(
    detections_csv: Path,
    *,
    frame_id: int,
    pallets: List[Dict[str, Any]],
    barcodes: List[Dict[str, Any]],
    matches: List[Dict[str, Any]],
    now: Optional[datetime] = None,
) -> None:
    _ensure_csv_with_header(detections_csv, DETECTIONS_HEADER)
    now = now or datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    # Mappa bbox pallet -> id pallet
    pallet_id_by_bbox = {}
    pallet_bbox_list: List[Tuple[Tuple[int, int, int, int], int]] = []
    for i, p in enumerate(pallets):
        pb = _as_bbox(p)
        if pb is None:
            continue
        pallet_id_by_bbox[pb] = i
        pallet_bbox_list.append((pb, i))

    # Prepara lookup matches: bbox barcode -> info associata
    # (se bbox non coincide, useremo IoU)
    match_barcode_entries: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = []
    for m in matches:
        bc = m.get("barcode", {})
        bb = _as_bbox(bc)
        if bb is None:
            continue
        match_barcode_entries.append((bb, m))

    rows: List[List[Any]] = []

    # ------------------ Pallet rows ------------------
    for i, det in enumerate(pallets):
        bb = _as_bbox(det)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        area = w * h

        w_cm = det.get("w_cm", "")
        h_cm = det.get("h_cm", "")
        area_cm2 = det.get("area_cm2", "")

        rows.append([
            ts,
            int(frame_id),
            "pallet",
            int(i),
            round(float(det.get("conf", 0.0)), 3),
            int(x1), int(y1), int(x2), int(y2),
            int(w),
            int(h),
            int(area),
            "",
            "",
            "" if w_cm == "" else round(float(w_cm), 3),
            "" if h_cm == "" else round(float(h_cm), 3),
            "" if area_cm2 == "" else round(float(area_cm2), 3),
        ])

    # ------------------ Barcode rows ------------------
    # Lista candidati barcode per matching IoU (da barcodes stessi)
    barcode_bbox_list: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = []
    for b in barcodes:
        bb = _as_bbox(b)
        if bb is not None:
            barcode_bbox_list.append((bb, b))

    for i, det in enumerate(barcodes):
        bb = _as_bbox(det)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        area = w * h

        # 1) prova a leggere direttamente dalla detection
        pid = _get_pallet_assoc(det)
        txt = _get_barcode_text(det)

        # 2) fallback dai matches (anche via IoU se bbox differisce)
        if pid == "" or txt == "":
            m = _best_match_by_iou(bb, match_barcode_entries, iou_min=0.80)
            if m is not None:
                # pallet associato dal match
                if pid == "":
                    if m.get("pallet") is not None:
                        pb = _as_bbox(m["pallet"])
                        if pb is not None:
                            pid = pallet_id_by_bbox.get(pb, "")
                    else:
                        pid = ""
                # testo dal match
                if txt == "":
                    txt = (
                        m.get("testo_barcode", "")
                        or m.get("ocr_text", "")
                        or m.get("text", "")
                        or _get_barcode_text(m.get("barcode", {}))
                        or ""
                    )

        rows.append([
            ts,
            int(frame_id),
            "barcode",
            int(i),
            round(float(det.get("conf", 0.0)), 3),
            int(x1), int(y1), int(x2), int(y2),
            int(w),
            int(h),
            int(area),
            pid,
            txt,
            "",
            "",
            "",
        ])

    with detections_csv.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=CSV_DELIMITER, lineterminator="\n")
        writer.writerows(rows)
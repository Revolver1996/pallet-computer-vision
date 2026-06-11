# FILE: src/inference/excel_exporter.py
from pathlib import Path
import csv

from openpyxl import Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo


def _read_csv_rows(csv_path: Path, delimiter: str = ";"):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            yield row


def _sheet_from_csv(ws, csv_path: Path, table_name: str, delimiter: str = ";"):
    rows = list(_read_csv_rows(csv_path, delimiter=delimiter))
    if not rows:
        return

    # scrivi celle
    for r_idx, row in enumerate(rows, start=1):
        ws.append(row)

    # crea tabella excel (range)
    max_row = ws.max_row
    max_col = ws.max_column
    end_col_letter = ws.cell(row=1, column=max_col).column_letter
    table_ref = f"A1:{end_col_letter}{max_row}"

    tab = Table(displayName=table_name, ref=table_ref)
    style = TableStyleInfo(
        name="TableStyleMedium9",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    tab.tableStyleInfo = style
    ws.add_table(tab)

    # freeze header
    ws.freeze_panes = "A2"

    # colonne “auto” più leggibili
    for col in range(1, max_col + 1):
        ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = 18


def export_csvs_to_excel(out_dir: Path, frames_csv: Path, detections_csv: Path, xlsx_name: str = "report.xlsx"):
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / xlsx_name

    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Frames"
    _sheet_from_csv(ws1, frames_csv, table_name="TabellaFrames", delimiter=";")

    ws2 = wb.create_sheet(title="Rilevamenti")
    _sheet_from_csv(ws2, detections_csv, table_name="TabellaRilevamenti", delimiter=";")

    wb.save(xlsx_path)
    return xlsx_path

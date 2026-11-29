"""
Quick Read-Only Schema Profiler for the 5 AMCs needing parser tuning:
SBI, Kotak, Helios, Nippon (.xls), and PPFAS (.xls)
"""

from pathlib import Path
import openpyxl
import xlrd

HOLDINGS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "amc_holdings"


def preview_xlsx(fpath: Path, label: str):
    print(f"\n================ {label}: {fpath.name} ================")
    wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
    print(f"Total Sheets ({len(wb.sheetnames)}): {wb.sheetnames[:10]}")
    # Pick a likely equity sheet (skip index/summary sheet if multiple sheets)
    target = wb.sheetnames[0]
    for s in wb.sheetnames:
        low = s.lower()
        if any(k in low for k in ("flexi", "bluechip", "contra", "large", "equity", "focused", "value")):
            target = s
            break
    if target == wb.sheetnames[0] and len(wb.sheetnames) > 2:
        target = wb.sheetnames[1]

    print(f"--- Sample Sheet: '{target}' (First 15 non-empty rows) ---")
    ws = wb[target]
    shown = 0
    for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
        vals = [str(c).strip() for c in row[:10] if c is not None and str(c).strip()]
        if vals:
            print(f"  Row {r_idx:02d}: {vals[:8]}")
            shown += 1
        if shown >= 15:
            break
    wb.close()


def preview_xls(fpath: Path, label: str):
    print(f"\n================ {label}: {fpath.name} ================")
    wb = xlrd.open_workbook(fpath)
    names = wb.sheet_names()
    print(f"Total Sheets ({len(names)}): {names[:10]}")
    target = names[0]
    for s in names:
        low = s.lower()
        if any(k in low for k in ("flexi", "large", "growth", "ppfcf", "elss", "equity")):
            target = s
            break
    if target == names[0] and len(names) > 2:
        target = names[1]

    print(f"--- Sample Sheet: '{target}' (First 15 non-empty rows) ---")
    sh = wb.sheet_by_name(target)
    shown = 0
    for r_idx in range(min(40, sh.nrows)):
        vals = [str(sh.cell_value(r_idx, c)).strip() for c in range(min(10, sh.ncols)) if str(sh.cell_value(r_idx, c)).strip()]
        if vals:
            print(f"  Row {r_idx+1:02d}: {vals[:8]}")
            shown += 1
        if shown >= 15:
            break


if __name__ == "__main__":
    # 1. SBI
    sbi = HOLDINGS_DIR / "SBI_Oct2026.xlsx"
    if sbi.exists():
        preview_xlsx(sbi, "SBI MF")

    # 2. Kotak
    kotak = HOLDINGS_DIR / "Kotak_Oct2026.xlsx"
    if kotak.exists():
        preview_xlsx(kotak, "Kotak Mahindra MF")

    # 3. Helios (pick Flexi Cap)
    helios_files = sorted((HOLDINGS_DIR / "Helios").glob("*flexi*.xlsx"))
    if helios_files:
        preview_xlsx(helios_files[0], "Helios AMC")

    # 4. Nippon (.xls)
    nippon = HOLDINGS_DIR / "Nippon_Oct2026.xls"
    if nippon.exists():
        preview_xls(nippon, "Nippon India MF")

    # 5. PPFAS (.xls)
    ppfas = HOLDINGS_DIR / "PPFAS_Oct2026.xls"
    if ppfas.exists():
        preview_xls(ppfas, "PPFAS MF")
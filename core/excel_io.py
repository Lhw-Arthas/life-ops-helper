"""CSV/XLSX import, normalization, ticket aggregation, and export."""
from __future__ import annotations

import csv
import os
import re
from datetime import date, datetime, time
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

HEADERS = [
    "运维号", "所属机构", "回复时间", "处理人", "所属系统", "请求类型",
    "是否涉及客户敏感信息提取", "日志意见", "标题", "详述", "状态",
]
HEADER_SCAN_ROWS = 10


def normalize_cell(value):
    """Convert Excel values to stable, human-readable strings."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        if isinstance(value, float):
            # Fixed-point formatting prevents Excel-style identifiers from becoming
            # scientific notation when a cell was stored as a floating-point number.
            text = format(value, ".15f").rstrip("0").rstrip(".")
        else:
            text = str(value)
        return re.sub(r"\.0$", "", text)
    return str(value).strip()


def _header_index(headers: Sequence[str]) -> Dict[str, int]:
    return {str(name).strip(): index for index, name in enumerate(headers) if str(name).strip()}


def _row_to_record(values: Sequence[object], indexes: Mapping[str, int]) -> dict:
    record = {header: "" for header in HEADERS}
    for header, index in indexes.items():
        if header in record and index < len(values):
            record[header] = normalize_cell(values[index])
    return record


def _find_xlsx_header(sheet) -> Tuple[int, List[str]]:
    for row_num, row in enumerate(sheet.iter_rows(min_row=1, max_row=min(HEADER_SCAN_ROWS, sheet.max_row), values_only=True), 1):
        headers = [normalize_cell(value).strip() for value in row]
        if "运维号" in headers and "日志意见" in headers:
            return row_num, headers
    raise ValueError("未在 XLSX 前 10 行中找到同时包含‘运维号’和‘日志意见’的表头。")


def read_xlsx(path: str) -> List[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        header_row, headers = _find_xlsx_header(sheet)
        indexes = _header_index(headers)
        records = []
        for row in sheet.iter_rows(min_row=header_row + 1, values_only=True):
            record = _row_to_record(row, indexes)
            if any(record.values()):
                records.append(record)
        return records
    finally:
        workbook.close()


def read_csv(path: str) -> List[dict]:
    last_error = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with open(path, "r", encoding=encoding, newline="") as stream:
                sample = stream.read(8192)
                stream.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.reader(stream, dialect)
                headers = [str(value).strip() for value in next(reader, [])]
                indexes = _header_index(headers)
                if "运维号" not in indexes or "日志意见" not in indexes:
                    raise ValueError("CSV 首行需包含‘运维号’和‘日志意见’列。")
                return [_row_to_record(row, indexes) for row in reader if any(str(v).strip() for v in row)]
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error:
        raise last_error
    return []


def read_records(path: str) -> List[dict]:
    extension = os.path.splitext(path)[1].lower()
    if extension == ".xlsx":
        return read_xlsx(path)
    if extension == ".csv":
        return read_csv(path)
    raise ValueError("仅支持 .xlsx 和 .csv 文件。")


def write_xlsx(path: str, records: Iterable[Mapping[str, object]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "运维台账"
    sheet.append(HEADERS)
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="245A72")
    for record in records:
        sheet.append([normalize_cell(record.get(header, "")) for header in HEADERS])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column, width in zip("ABCDEFGHIJK", (20, 18, 22, 14, 18, 18, 24, 48, 36, 64, 14)):
        sheet.column_dimensions[column].width = width
    workbook.save(path)


def ensure_history_template(path: str) -> None:
    if not os.path.exists(path):
        write_xlsx(path, [])


def _time_key(record: Mapping[str, object]) -> str:
    return normalize_cell(record.get("回复时间", ""))


def is_effective_opinion(value: object) -> bool:
    opinion = normalize_cell(value).strip()
    return bool(opinion) and opinion not in {"转派", "已阅"} and not all(word in opinion for word in ("转派",))


def aggregate_tickets(records: Iterable[Mapping[str, object]]) -> List[dict]:
    """Group workflow rows by ticket; latest response is the canonical record."""
    groups: Dict[str, List[dict]] = {}
    for item in records:
        record = {header: normalize_cell(item.get(header, "")) for header in HEADERS}
        ticket = record.get("运维号", "").strip()
        if not ticket:
            continue
        groups.setdefault(ticket, []).append(record)
    aggregated = []
    for ticket, rows in groups.items():
        rows.sort(key=_time_key)
        main = dict(rows[-1])
        main["_timeline"] = rows
        main["_history_opinions"] = [row["日志意见"] for row in rows if is_effective_opinion(row["日志意见"])]
        aggregated.append(main)
    return aggregated


def merge_history(existing: Iterable[Mapping[str, object]], incoming: Iterable[Mapping[str, object]]) -> List[dict]:
    """Keep the newest row with a substantive opinion for each ticket."""
    eligible = []
    for record in list(existing) + list(incoming):
        if record.get("运维号") and is_effective_opinion(record.get("日志意见")):
            eligible.append({header: normalize_cell(record.get(header, "")) for header in HEADERS})
    eligible.sort(key=lambda item: (_time_key(item), item["运维号"]))
    latest = {}
    for record in eligible:
        latest[record["运维号"]] = record
    return list(latest.values())


def import_clipboard_text(text: str) -> List[dict]:
    """Parse tab- or comma-separated clipboard content with a header row."""
    rows = list(csv.reader(text.splitlines(), delimiter="\t" if "\t" in text else ","))
    if not rows:
        return []
    indexes = _header_index([str(value).strip() for value in rows[0]])
    if "运维号" not in indexes:
        raise ValueError("剪贴板首行必须包含‘运维号’表头。")
    return [_row_to_record(row, indexes) for row in rows[1:] if any(str(v).strip() for v in row)]


def export_csv(path: str, records: Iterable[Mapping[str, object]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADERS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({header: normalize_cell(record.get(header, "")) for header in HEADERS})

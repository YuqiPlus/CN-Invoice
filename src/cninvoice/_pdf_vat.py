"""Recover VAT layouts when the PDF's font or text order defeats pypdf."""
from __future__ import annotations

import ctypes
import re
import unicodedata
from typing import TYPE_CHECKING

from .models import InvoiceKind, Source
from .parsers import has_exempt_tax_marker, parse_text

if TYPE_CHECKING:
    import pypdfium2 as pdfium


def needs_layout(text: str) -> bool:
    # Missing character maps can leave the entire text layer empty or garbled.
    compact = "".join(text.split())
    return (len(compact) <= 4096 and compact.count("发票号码") <= 1
            and compact.count("价税合计") <= 1
            and ("发票代码" in compact or "价税合计" not in compact or "发票号码" not in compact))


def _rows(page: pdfium.PdfPage) -> str:
    import pypdfium2.raw as raw

    left, bottom, right, top = page.get_bbox()
    width = right - left
    if page.get_rotation() or not 0 < top - bottom < width:
        return ""
    # Group by the text baseline, not the glyph box: a decimal point has a
    # much lower centre than the neighbouring digits. Normalize to a 600pt form.
    scale = 600 / width
    chars: list[tuple[float, float, str]] = []
    x, y = ctypes.c_double(), ctypes.c_double()
    text = page.get_textpage()
    try:
        count = text.count_chars()
        if not 0 < count <= 8192:
            return ""
        get_object = getattr(raw, "FPDFText_GetTextObject", None)
        for index in range(count):
            char = chr(raw.FPDFText_GetUnicode(text, index))
            if char.isspace():
                continue
            if get_object:
                obj = get_object(text, index)
                if obj and raw.FPDFTextObj_GetTextRenderMode(obj) in (
                    raw.FPDF_TEXTRENDERMODE_INVISIBLE, raw.FPDF_TEXTRENDERMODE_CLIP,
                ):
                    return ""
            if not raw.FPDFText_GetCharOrigin(text, index, x, y):
                return ""
            if left <= x.value <= right and bottom <= y.value <= top:
                chars.append(((top - y.value) * scale, (x.value - left) * scale, char))
    finally:
        text.close()
    lines: list[list[tuple[float, float, str]]] = []
    for item in sorted(chars):
        if not lines or item[0] - lines[-1][0][0] > 4:
            lines.append([])
        lines[-1].append(item)
    rows = []
    for line in lines:
        previous = line[0][1]
        row = []
        for _, column, char in sorted(line, key=lambda item: item[1]):
            if column - previous > 13:
                row.append("    ")
            row.append(char)
            previous = column
        rows.append("".join(row))
    return "\n".join(rows)


def recover_layout(page: pdfium.PdfPage, original: str) -> str:
    """Use a single, complete VAT table only. Never join the two representations."""
    prior = parse_text(original, Source.PDF_TEXT)
    if prior.kind not in {InvoiceKind.UNKNOWN, InvoiceKind.VAT} or prior.issues:
        return original
    if (prior.kind == InvoiceKind.VAT and prior.invoice_number
            and prior.amount is not None and prior.total is not None
            and (prior.tax is not None or has_exempt_tax_marker(original))):
        return original
    layout = _rows(page)
    compact = re.sub(r"[ \t]+", "", unicodedata.normalize("NFKC", layout)).replace("−", "-")
    if (compact.count("发票号码") != 1 or compact.count("价税合计") != 1
            or "纳税人识别号" not in compact):
        return original
    # A dropped decimal point can leave three integers that still add up.
    # Require visible cents on each printed currency value in the fallback.
    money = r"¥-?\d[\d,]*\.\d{2}"
    if (not re.search(rf"^合计{money}(?:{money}|\*+|免税|不征税)$", compact, re.MULTILINE)
            or not re.search(rf"^价税合计.*\(小写\){money}$", compact, re.MULTILINE)):
        return original
    candidate = parse_text(layout, Source.PDF_TEXT)
    if (candidate.kind != InvoiceKind.VAT or candidate.amount is None
            or candidate.total is None or candidate.issues):
        return original
    # Digital forms use a single 20-digit number instead of a code + 8 digits.
    codes = compact.count("发票代码")
    digits = len(candidate.invoice_number or "")
    if (codes, digits) not in {(1, 8), (0, 20)}:
        return original
    if not codes and not re.search(r"电子发票\((?:增值税)?(?:普通|专用)发票\)", compact):
        return original
    for key in ("invoice_number", "invoice_code", "issue_date", "amount", "tax", "total"):
        value = getattr(prior, key)
        if value is not None and value != getattr(candidate, key):
            return original
    return layout

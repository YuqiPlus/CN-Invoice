"""Read a narrow set of local VAT QR records. Never keep the raw check code."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from PIL import Image

from .ocr import OCRLine


@dataclass(frozen=True)
class VatCode:
    number: str
    money: Decimal
    # Older forms can encode either the net or gross amount.
    invoice_code: str | None
    bbox: tuple[int, int, int, int]
    day: str


def parse_code(text: str, bbox: tuple[int, int, int, int]) -> VatCode | None:
    parts = [v.strip() for v in text.split(',')]
    if len(parts) not in (7, 8, 9) or parts[0] != '01':
        return None
    _, kind, code, number, money, day, check = parts[:7]
    if (not re.fullmatch(r'-?[0-9]{1,16}\.[0-9]{2}', money)
            or not re.fullmatch(r'[0-9]{8}', day)):
        return None
    try:
        datetime.strptime(day, '%Y%m%d')
    except ValueError:
        return None
    if len(parts) >= 8 and not re.fullmatch(r'[0-9A-Za-z]{3,4}', parts[7]):
        return None
    if len(parts) == 9 and parts[8]:
        return None
    if kind in ('31', '32'):
        if code or check or len(parts) != 8 or not re.fullmatch(r'[0-9]{20}', number):
            return None
    elif kind == '10':
        if not (re.fullmatch(r'[0-9]{12}', code) and re.fullmatch(r'[0-9]{8}', number)
                and re.fullmatch(r'[0-9]{20}', check)):
            return None
    else:
        return None
    return VatCode(number, Decimal(money), code or None, bbox, day)


def vat_codes(image: Image.Image) -> list[VatCode]:
    if not isinstance(image, Image.Image):
        return []
    try:
        import zxingcpp
        results = zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.QRCode)
        codes = []
        for item in results:
            pos = item.position
            points = (pos.top_left, pos.top_right, pos.bottom_left, pos.bottom_right)
            xs, ys = [p.x for p in points], [p.y for p in points]
            code = parse_code(item.text, (max(0, min(xs)), max(0, min(ys)), max(xs), max(ys)))
            if code is not None:
                codes.append(code)
        return codes
    except (ImportError, OSError, ValueError, RuntimeError, TypeError):
        # Decoding is optional. A damaged QR must not disable literal OCR.
        return []


def legacy_cells(lines: list[OCRLine], size: tuple[int, int], code: VatCode) -> dict:
    """Confirm a legacy form with missing Chinese glyphs from independent cells.

    Require both printed identifiers and all three currency cells (or explicit
    stars). No QR value is used to populate a missing OCR field.
    """
    width, height = size
    if not code.invoice_code or width <= height:
        return {}
    header = [line for line in lines if line.cy < .22 * height and line.bbox[0] > .60 * width]
    # The third header line sometimes contains the date as eight joined digits.
    header = [line for line in header if line.compact.lstrip(':') != code.day]
    for key in (code.number, code.invoice_code):
        hits = [line for line in header if re.fullmatch(r':?[0-9]{%d}' % len(key), line.compact)]
        if len(hits) != 1 or hits[0].compact.lstrip(':') != key:
            return {}
        if key == code.number:
            number = hits[0]
    cells = []
    for line in lines:
        if not .50 * height < line.cy < .86 * height or line.bbox[0] < .50 * width:
            continue
        text = line.compact.lstrip(')')
        if re.fullmatch(r'¥-?[0-9]{1,16}\.[0-9]{2}', text):
            cells.append((line, Decimal(text[1:])))
        elif re.fullmatch(r'-?[0-9]{1,16}\.[0-9]{2}', text) and line.bbox[0] > .70 * width:
            cells.append((line, Decimal(text)))
        elif re.fullmatch(r'\*{2,}', text) and line.bbox[0] > .8 * width:
            cells.append((line, None))
    if len(cells) != 3:
        return {}
    cells.sort(key=lambda pair: pair[0].cy)
    (a, net), (b, tax) = sorted(cells[:2], key=lambda pair: pair[0].bbox[0])
    gross, total = cells[2]
    if (net is None or total is None or a.bbox[2] >= b.bbox[0] or not a.compact.startswith('¥')
            or (tax is not None and not b.compact.startswith('¥'))
            or abs(a.cy - b.cy) > .6 * max(a.height, b.height)
            or not .6 < (gross.cy - max(a.cy, b.cy)) / max(gross.height, a.height) < 3
            or min(a.score, gross.score, number.score) < .85 or (tax is not None and b.score < .85)
            or net + (tax or Decimal(0)) != total or code.money not in (net, total)):
        return {}
    values = {'invoice_number': (code.number, number), 'amount': (str(net), a),
              'total': (str(total), gross)}
    if tax is not None:
        values['tax'] = (str(tax), b)
    return values

"""Recognise a damaged paper VAT header using independent page landmarks."""
from __future__ import annotations

import re
from typing import Sequence

from PIL import Image

from ._vat_verify import multiple_vat_documents, printed_total
from .errors import RecognitionError
from .ocr import OCRLine, RapidOCRBackend
from .profiles import DocumentProfile, ProfileDecision, route_profile

_SERIAL = re.compile(r'NO[.:]?[0-9]{8}', re.I)


def _number(lines: Sequence[OCRLine], width: int, height: int) -> str | None:
    numbers = [line for line in lines if _SERIAL.fullmatch(line.compact)]
    if len(numbers) != 1:
        return None
    line = numbers[0]
    if line.score >= .90 and line.cy < .30 * height and line.bbox[0] > .5 * width:
        return line.compact[-8:]
    return None


def paper_vat_number(lines: Sequence[OCRLine], size: tuple[int, int]) -> str | None:
    """Require a paper serial, the printed total row and corroborating VAT fields."""
    w, h = size
    if not 1.1 * h < w < 2.5 * h or any(line.page != 1 for line in lines):
        return None
    number = _number(lines, w, h)
    if not number:
        return None
    labels = [line for line in lines if .45 * h < line.cy < .9 * h and line.bbox[0] < .4 * w
              and re.search(r'(?:价税合.|合计)\(?大写', line.compact)]
    if len(labels) != 1:
        return None
    label = labels[0]
    right = [line for line in lines if line.bbox[0] > .5 * w and
             abs(line.cy - label.cy) <= 2.5 * max(label.height, line.height)]
    lower = any('小写' in line.compact for line in right)
    header = [line.compact for line in lines if line.cy < .30 * h]
    code = any(re.fullmatch(r'[0-9]{10}|[0-9]{12}', t) for t in header)
    title = any(re.search(r'增值.{0,3}[通用]发票', t) for t in header)
    if code and title and not lower:
        # A seal may cover the lowercase total. Require two separate currency
        # cells on the preceding row in that case.
        cells = [line for line in right if line.cy < label.cy and
                 re.fullmatch(r'¥-?[0-9,]+\.[0-9]{2}', line.compact)]
        if len(cells) == 2:
            a, b = sorted(cells, key=lambda line: line.bbox[0])
            if a.bbox[2] < b.bbox[0] and abs(a.cy - b.cy) <= label.height:
                return number
    if not lower:
        return None
    if code and title:
        return number
    table = [line.compact for line in lines if .17 * h < line.cy < label.cy]
    if not any(re.search(r'货物或应|税劳务|劳务.服务名', t) for t in table):
        return None
    if (any('纳税人识别号' in line.compact for line in lines)
            or (code and any(t in ('税额', '税率') for t in table))):
        return number
    return None


def note_layout(result: dict, decision: ProfileDecision) -> None:
    if decision.reason == 'vat_paper_layout':
        result['_ocr_issues'].append(dict(code='vat_layout_recovery', field=None,
            message='标题不清晰，已按票号和金额栏版面识别为增值税发票，请核对原件'))


def route_page(image: Image.Image, baseline: dict, ocr: RapidOCRBackend,
               *, allow_paper: bool = True) -> tuple[ProfileDecision, dict]:
    raw = baseline['_ocr_lines']
    decision = route_profile([line['text'] for line in raw])
    if not allow_paper or decision.reason != 'no_supported_title' or baseline.get('document_count', 1) != 1:
        return decision, baseline
    lines = [OCRLine(**entry) for entry in raw]
    number = paper_vat_number(lines, image.size)
    if not number or multiple_vat_documents(lines):
        return decision, baseline

    decision = ProfileDecision(DocumentProfile.VAT, 'vat_paper_layout')
    if image.width >= 900:
        return decision, baseline
    # A larger view helps OCR separate tiny glyphs. Keep the original image
    # for the detector, QR and crop retries and map OCR evidence back to it.
    size = 1550, round(image.height * 1550 / image.width)
    try:
        with image.resize(size, Image.Resampling.LANCZOS) as enlarged:
            retry = ocr.recognize([enlarged])
    except RecognitionError:
        return decision, baseline
    conflict = ProfileDecision(DocumentProfile.UNKNOWN, 'ambiguous_titles')
    if retry.get('document_count', 1) != 1:
        return conflict, baseline
    revised = [OCRLine(**entry) for entry in retry['_ocr_lines']]
    other = route_profile([line.text for line in revised])
    serials = [line.compact[-8:] for line in revised if _SERIAL.fullmatch(line.compact)]
    if (other.reason == 'ambiguous_titles'
            or other.profile not in (DocumentProfile.UNKNOWN, DocumentProfile.VAT)
            or multiple_vat_documents(revised) or (serials and serials != [number])):
        return conflict, baseline
    if _number(revised, *size) != number:
        return decision, baseline
    totals = {v for line in lines + revised if (v := printed_total(line)) is not None}
    if len(totals) > 1:
        return decision, baseline
    sx, sy = image.width / size[0], image.height / size[1]
    mapped = [
        dict(entry, bbox=[v * factor for v, factor in zip(entry['bbox'], (sx, sy, sx, sy))])
        for entry in retry['_ocr_lines']
    ]
    return decision, dict(retry, _ocr_lines=mapped)

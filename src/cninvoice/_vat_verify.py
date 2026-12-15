"""Cross-check local VAT readings, then try one geometric correction if needed."""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Callable, Sequence

from PIL import Image

from ._financial import financial_amount
from ._vat_qr import VatCode, legacy_cells, vat_codes
from .errors import RecognitionError
from .models import Evidence, InvoiceKind, Source, decimal_value
from .ocr import OCRLine
from .profiles import DocumentProfile, route_profile
from .vat_photo import prepare_vat_photo

_MONEY = ('amount', 'tax', 'total')
_PRINTED = re.compile(r'.*小写[)）:：]*[¥￥]?(-?[0-9][0-9,]*\.[0-9]{2})[元圆]?')
_INTEGER = re.compile(r'.*小写[):]*¥?(-?[0-9]{1,18})')
_BLOCK = {'vat_label_conflict', 'vat_qr_conflict', 'vat_written_conflict', 'specialist_route_conflict',
          'specialist_unavailable', 'vision_field_ambiguous'}


def multiple_vat_documents(lines: Sequence[OCRLine]) -> bool:
    """Separate invoices can have complementary missing fields on the same page."""
    texts = [line.compact for line in lines]
    if any(sum(label in t for t in texts) > 1 for label in ('价税合计', '小写')):
        return True
    titles = [line for line in lines if route_profile([line.text]).profile == DocumentProfile.VAT]
    if len(titles) > 1:
        return True
    numbers = {m[1] for t in texts if (m := re.fullmatch(r'发票号码:?(\d{8}|\d{20})', t))}
    return len(numbers) > 1


def _warn(result, code, message, field='total'):
    result['_ocr_issues'].append(dict(code=code, field=field, message=message))


def _set(result, field, value, line):
    result[field] = value
    result['_ocr_evidence'][field] = Evidence(
        source=Source.OCR, text=line.text, bbox=line.bbox,
        score=line.score, page=line.page).model_dump(mode='json')
    result['_ocr_issues'] = [item for item in result['_ocr_issues'] if not (
        item['code'] == 'vision_field_unreadable' and item['field'] == 'vat.' + field)]


def _drop(result, field):
    result[field] = None
    result['_ocr_evidence'].pop(field, None)
    result.get('_vision_anchor_recoveries', {}).pop(field, None)


def _balanced(result):
    return (all(result.get(k) is not None for k in _MONEY)
            and Decimal(result['amount']) + Decimal(result['tax']) == Decimal(result['total']))


def _written(lines):
    labels = [line for line in lines if '价税合计' in line.compact and '大写' in line.compact]
    if len(labels) != 1:
        return None
    label = labels[0]
    matches = []
    for line in lines:
        if line is label:
            word = line.compact.split('大写', 1)[1].split('小写')[0]
        elif (line.page == label.page and line.bbox[0] >= label.bbox[2] - .5 * label.height
              and abs(line.cy - label.cy) <= max(label.height, line.height)):
            word = line.compact
        else:
            continue
        word = word.strip('():⊗×')
        if word.endswith(('整', '正', '分', '角')) and line.score >= .80:
            amount = financial_amount(word)
            if amount is not None:
                matches.append((word, line, Decimal(amount)))
    return matches[0] if len(matches) == 1 else None


def _check_subtotal_row(result, lines, lower, total):
    """Disambiguate subtotals from item rows using an independently verified gross."""
    labels = [line for line in lines if line.compact.rstrip(':') in ('合计', '计')
              and line.page == lower.page and line.bbox[2] < lower.bbox[0]]
    if not labels:
        return
    cells = [line for line in lines if line.page == lower.page and line.score >= .90
             and .6 < (lower.cy - line.cy) / max(line.height, lower.height) < 2.2
             and re.fullmatch(r'¥-?[0-9]{1,16}\.[0-9]{2}', line.compact)]
    if len(cells) != 2:
        return
    a, b = sorted(cells, key=lambda line: line.bbox[0])
    if not any(abs(label.cy - a.cy) <= 1.2 * max(label.height, a.height) for label in labels):
        return
    if (a.bbox[2] >= b.bbox[0] or abs(a.cy - b.cy) > .6 * max(a.height, b.height)
            or not a.bbox[0] - a.height <= lower.bbox[0] < b.bbox[0]):
        return
    net, tax = decimal_value(a.compact), decimal_value(b.compact)
    if net + tax != total:
        return
    for field, value, line in (('amount', net, a), ('tax', tax, b)):
        if result.get(field) != str(value):
            _set(result, field, str(value), line)
            _warn(result, 'vat_subtotal_recovery', '已按合计行补读，并与大小写合计核对，请复核原件', field)


def printed_total(line: OCRLine | None) -> Decimal | None:
    matched = _PRINTED.fullmatch(line.compact) if line else None
    try:
        return decimal_value(matched[1]) if matched else None
    except ValueError:
        return None


def _verify(result: dict, lines: list[OCRLine], code: VatCode | None) -> None:
    """Only fix conflicting OCR when the two printed total variants agree."""
    words = _written(lines)
    written = None
    if words:
        word, line, written = words
        _set(result, 'total_in_words', word, line)
    lower = [line for line in lines if '小写' in line.compact]
    printed = lower[0] if len(lower) == 1 else None
    integer = _INTEGER.fullmatch(printed.compact) if printed else None
    lower_value = printed_total(printed)
    total = decimal_value(result.get('total'))
    if written is not None:
        if lower_value is not None and lower_value != written:
            _drop(result, 'total')
            _warn(result, 'vat_written_conflict', '价税合计大写与小写不一致，请核对原件')
            return
        if total is not None and total != written:
            if lower_value == written:
                _set(result, 'total', str(written), printed)
                total = written
                result['_ocr_issues'] = [i for i in result['_ocr_issues']
                                         if (i['code'], i.get('field')) != ('vat_label_conflict', 'total')]
                _warn(result, 'vat_written_recovery', '大小写合计一致，已纠正定位区域的误读，请核对原件')
            else:
                _drop(result, 'total')
                _warn(result, 'vat_written_conflict', '大写与识别的合计不符，请核对原件')
                return
    if integer:
        _warn(result, 'vat_decimal_uncertain', '小写金额未读到小数点，请核对原件')
    if written is not None and written == total and not _balanced(result) and printed:
        _check_subtotal_row(result, lines, printed, written)
    # The two field boxes of a detector can hit the very same cell.
    proof = result['_ocr_evidence']
    for field in ('tax', 'amount'):
        if (field in proof and 'total' in proof and proof[field]['bbox'] == proof['total']['bbox']
                and result[field] == result['total'] and written == total):
            _drop(result, field)
            _warn(result, 'vat_value_uncertain', '同一金额格被重复定位，无法确认小计，已留空', field)
    if code is None:
        return
    if result.get('invoice_number') != code.number:
        if result.get('invoice_number'):
            _warn(result, 'vat_qr_conflict', '二维码与票面号码不符，未使用码内金额', 'invoice_number')
        return
    if code.invoice_code:
        # The same QR field can have different meanings on older forms.
        if (result.get('amount') is not None and total is not None
                and code.money not in (total, decimal_value(result['amount']))):
            _warn(result, 'vat_qr_conflict', '票面金额与旧版二维码不一致，请核对原件')
        return
    if total is not None and total != code.money:
        _warn(result, 'vat_qr_conflict', '票面金额与二维码不一致，请核对原件')
        if written != total and (not _balanced(result) or total == 100 * code.money):
            _drop(result, 'total')
        return
    # Never divide an OCR value by 100. Read the decimal from a matching digital
    # code only if the complete signed digit sequence is also printed on the page.
    if (total is None and integer and printed.score >= .85
            and integer[1] == str(code.money).replace('.', '')
            and not any(i['code'] in _BLOCK for i in result['_ocr_issues'])):
        if written is not None and written != code.money:
            _warn(result, 'vat_qr_conflict', '大写合计与二维码不一致，请核对原件')
            return
        if result.get('amount') is not None and result.get('tax') is not None:
            if decimal_value(result['amount']) + decimal_value(result['tax']) != code.money:
                _warn(result, 'vat_qr_conflict', '票面小计与二维码不一致，请核对原件')
                return
        result['total'] = str(code.money)
        result['_ocr_evidence']['total'] = Evidence(
            source=Source.OCR, page=1, text=f'二维码价税合计 {code.money}', bbox=code.bbox
        ).model_dump(mode='json')
        _warn(result, 'vat_qr_recovery', '票号及小写数字与二维码相符，已按码内金额补读，请核对原件')


def _accept_photo(first, second, view):
    if first.get('invoice_number') and first['invoice_number'] != second.get('invoice_number'):
        return
    if (second.get('total_in_words') and first.get('total') and not first.get('total_in_words')
            and any(i['code'] == 'vat_label_conflict' and i.get('field') == 'total'
                    for i in second['_ocr_issues'])
            and financial_amount(second['total_in_words']) != first['total']):
        _drop(first, 'total')
        _warn(first, 'vat_written_conflict', '校正后读出的大写与小写不一致，合计已留空')
        return
    if first.get('total_in_words') and financial_amount(first['total_in_words']) != second['total']:
        return
    # Never mix different sets of numbers. Only allow replacement of a
    # conflicting first read if a second printed signal confirms the new total.
    disagreement = [k for k in _MONEY if first.get(k) is not None and first[k] != second[k]]
    weak_total = (disagreement == ['total'] and first.get('invoice_number') and second.get('total')
                  and (first['_ocr_evidence']['total'].get('score') or 0) < .90
                  and (second['_ocr_evidence']['total'].get('score') or 0) >= .90
                  and '小写' in second['_ocr_evidence']['total']['text'])
    if not _balanced(second) or any(i['code'] in _BLOCK for i in second['_ocr_issues']):
        if weak_total:
            _drop(first, 'total')
            _warn(first, 'vat_value_uncertain', '两次小写金额读数不一致，无法独立核对，已留空')
        return
    if disagreement and not (weak_total or second.get('total_in_words') or (
            first.get('amount') == second['amount'] and first.get('invoice_number'))):
        return
    fields = [k for k in (*_MONEY, 'invoice_number', 'total_in_words')
              if second.get(k) is not None and first.get(k) != second[k]]
    if not fields:
        return
    for key in fields:
        evidence = dict(second['_ocr_evidence'][key])
        if not (key == 'total' and any(i['code'] == 'vat_qr_recovery' for i in second['_ocr_issues'])):
            evidence['bbox'] = view.map_bbox(evidence['bbox'])
        first['_ocr_evidence'][key] = evidence
        first[key] = second[key]
    first['kind'] = second['kind']
    first['_ocr_issues'] = [i for i in first['_ocr_issues'] if
                            i['code'] not in ('vat_unsupported_document', 'specialist_unsupported_document',
                                              'vision_no_fields', 'vision_field_unreadable')]
    if '_specialist_route' in second:
        first['_specialist_route'] = second['_specialist_route']
    first['_ocr_issues'].extend(i for i in second['_ocr_issues'] if i not in first['_ocr_issues']
                                and i['code'] in ('vat_stamp_recovery', 'vat_written_recovery',
                                                  'vat_qr_recovery', 'vat_layout_recovery'))
    _warn(first, 'vat_photo_recovery', '校正后重读了票面字段，三项金额一致，请核对原图', None)


def read_checked(images: Sequence[Image.Image], recognize: Callable, *, allow_unknown=False) -> dict:
    result = recognize(images)
    if len(images) != 1 or result.get('document_count', 1) != 1 or '_ocr_lines' not in result:
        return result
    if any(i['code'] in {'specialist_route_conflict', 'specialist_unavailable'} for i in result['_ocr_issues']):
        return result
    lines = [OCRLine(**v) for v in result['_ocr_lines']]
    unknown = result.get('kind') == InvoiceKind.UNKNOWN
    if result.get('kind') != InvoiceKind.VAT:
        if not (unknown and allow_unknown and
                route_profile([v.text for v in lines]).reason == 'no_supported_title'):
            return result
    if unknown and multiple_vat_documents(lines):
        return {'document_count': 2}
    image = images[0]
    codes = vat_codes(image)
    if len(codes) > 1:
        return {'document_count': len(codes)}
    code = codes[0] if codes else None
    if unknown and code:
        cells = legacy_cells(lines, image.size, code)
        if cells:
            result['kind'] = InvoiceKind.VAT.value
            result['_ocr_issues'] = []
            for key, (value, line) in cells.items():
                _set(result, key, value, line)
            if '_specialist_route' in result:
                result['_specialist_route'] = dict(profile=DocumentProfile.VAT.value,
                                                   basis='vat_qr_layout', status='layout_used')
            _warn(result, 'vat_qr_layout', '标题不清晰，已用票号、代码及金额栏核对，请复核原件', None)
            return result
    if not unknown:
        _verify(result, lines, code)
    if (_balanced(result) or any(i['code'] in _BLOCK for i in result['_ocr_issues'])
            or (result.get('total') is not None and result['total'] == result.get('amount')
                and any(re.fullmatch(r'\*{2,}|免税|不征税', line.compact) for line in lines))):
        return result
    view = prepare_vat_photo(image)
    if view is None:
        return result
    try:
        second = recognize([view.image])
        if second.get('document_count', 1) != 1:
            return {'document_count': 2}
        if second.get('kind') == InvoiceKind.VAT:
            second_lines = [OCRLine(**v) for v in second['_ocr_lines']]
            if multiple_vat_documents(second_lines):
                return {'document_count': 2}
            _verify(second, second_lines, code)
            _accept_photo(result, second, view)
    except RecognitionError:
        pass
    finally:
        view.image.close()
    return result

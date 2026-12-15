"""Use only synthetic amounts, text and identifiers."""
from dataclasses import asdict
from decimal import Decimal
from types import SimpleNamespace

from PIL import Image
import pytest

from cninvoice import InvoiceReader, RecognitionError, Source
from cninvoice import _vat_verify as verify
from cninvoice._vat_qr import legacy_cells, parse_code
from cninvoice.documents import Document, Page
from cninvoice.ocr import OCRLine
from cninvoice.vision import FieldDetection, extract_detected_fields

NUMBER = '12345678901234567890'
DIGITAL = '01,32, ,' + NUMBER + ',113.00,20260228,,ABCD'
OLD = '01,10,012345678901,01234567,100.00,20260228,' + '9' * 20 + ',A123,'
BOX = (2, 3, 42, 43)


def line(text, x=0, y=0, score=.99):
    return OCRLine(text, (x, y, x + 80, y + 15), score)


def form(net='100.00', tax='13.00', total='113.00', number=NUMBER, words=None):
    lines = [line('增值税普通发票'), line('发票号码:' + number, 300),
             line('价税合计（大写）', 5, 240), line('(小写)¥' + total, 410, 240)]
    if net:
        lines.append(line('合计金额¥' + net, 300, 205))
    if tax:
        lines.append(line('合计税额¥' + tax, 510, 205))
    if words:
        lines.append(line(words, 170, 240))
    return lines


def payload(lines):
    result = extract_detected_fields([], lines, known_kind='vat_invoice')
    return dict(result, _ocr_lines=[asdict(v) for v in lines])


def codes(result):
    return {i['code'] for i in result['_ocr_issues']}


def run(monkeypatch, lines, qr=None):
    monkeypatch.setattr(verify, 'vat_codes', lambda image: [] if not qr else [parse_code(qr, BOX)])
    monkeypatch.setattr(verify, 'prepare_vat_photo', lambda image: None)
    with Image.new('RGB', (600, 300)) as image:
        return verify.read_checked([image], lambda images: payload(lines))


@pytest.mark.parametrize('qr', [
    DIGITAL.replace('20260228', '20260229'), DIGITAL.replace('32,', '51,'),
    DIGITAL.replace('113.00', '11300'), DIGITAL.replace('113.00', '113.000'),
    DIGITAL.replace(NUMBER, '01234567'), DIGITAL.replace(', ,', ',1111,'),
    OLD.replace('9' * 20, 'X' * 20), OLD + 'wrong', 'https://example.org/',
])
def test_non_vat_or_malformed_codes_are_ignored(qr):
    assert parse_code(qr, BOX) is None


def test_even_three_balanced_integer_tokens_are_not_vat_amounts(monkeypatch):
    lines = form('10000', '1300', '11300')
    result = run(monkeypatch, lines)
    assert result['total'] is result['amount'] is result['tax'] is None
    assert 'vat_decimal_uncertain' in codes(result)
    detector = extract_detected_fields([FieldDetection('vat.total', BOX, .99)], [OCRLine('¥11300', BOX, .99)])
    assert detector['total'] is None


@pytest.mark.parametrize('sign', ['', '-'])
def test_only_read_exact_signed_digits_with_matching_digital_qr(monkeypatch, sign):
    result = run(monkeypatch, form(None, None, sign + '11300'), DIGITAL.replace('113.00', sign + '113.00'))
    assert result['total'] == sign + '113.00'
    assert result['tax'] is result['amount'] is None
    assert 'vat_qr_recovery' in codes(result)
    evidence = result['_ocr_evidence']['total']
    assert evidence['bbox'] == list(BOX)
    assert NUMBER not in evidence['text'] and 'ABCD' not in evidence['text']


@pytest.mark.parametrize('lines', [
    form('100.00', '13.00', ''), form(total='11301'), form(total='-11300'),
    form(total='11300', number='9' * 20), form('100.00', '12.00', '11300'),
])
def test_qr_never_supplies_missing_changed_or_inconsistent_digits(monkeypatch, lines):
    result = run(monkeypatch, lines, DIGITAL)
    assert result['total'] is None and 'vat_qr_recovery' not in codes(result)


def test_two_qrs_cannot_be_combined(monkeypatch):
    monkeypatch.setattr(verify, 'vat_codes', lambda im: [parse_code(q, BOX) for q in (DIGITAL, OLD)])
    assert verify.read_checked([None], lambda images: payload(form())) == {'document_count': 2}


def test_contradictory_qr_does_not_replace_two_matching_printed_totals(monkeypatch):
    result = run(monkeypatch, form(words='壹佰壹拾叁圆整'), DIGITAL.replace('113.00', '1.13'))
    assert result['total'] == '113.00'
    assert result['total_in_words'] == '壹佰壹拾叁圆整'
    assert 'vat_qr_conflict' in codes(result)


def test_one_hundred_fold_conflict_detected_despite_balanced_amounts(monkeypatch):
    lines = form('10000.00', '1300.00', '11300.00')
    result = run(monkeypatch, lines, DIGITAL)
    assert result['total'] is None and 'vat_qr_conflict' in codes(result)
    result = run(monkeypatch, form('10000.00', '1300.00', '11300.00', words='壹佰壹拾叁元整'))
    assert result['total'] is None and 'vat_written_conflict' in codes(result)


def test_legacy_qr_cannot_disambiguate_subtotal_and_total(monkeypatch):
    good = run(monkeypatch, form(number='01234567'), OLD)
    assert good['total'] == '113.00' and 'vat_qr_conflict' not in codes(good)
    bad = run(monkeypatch, form('100.01', number='01234567'), OLD)
    assert bad['total'] == '113.00' and 'vat_qr_conflict' in codes(bad)
    missing = run(monkeypatch, form(total='10000', number='01234567'), OLD)
    assert missing['total'] is None


def test_legacy_qr_identifiers_and_three_cells_must_all_match():
    code = parse_code(OLD, BOX)
    rows = [line(':012345678901', 770), line(':01234567', 770, 30), line(':20260228', 770, 55),
            line('¥100.00', 650, 390), line('¥13.00', 900, 391), line(')¥113.00', 750, 415)]
    assert legacy_cells(rows, (1000, 600), code)['total'][0] == '113.00'
    for bad in (rows[:-1], rows[1:], rows + [line('¥13.00', 890, 395)],
                rows[:-1] + [line('¥114.00', 750, 415)], rows + [line('12345678', 700, 60)]):
        assert not legacy_cells(bad, (1000, 600), code)


@pytest.mark.parametrize('case', ['success', 'mismatch', 'wrong_id', 'failure', 'multiple'])
def test_photo_retry_is_bounded_and_boxes_are_mapped_back(monkeypatch, case):
    view = SimpleNamespace(image=Image.new('RGB', (600, 300)),
                           map_bbox=lambda box: tuple(n / 2 for n in box))
    monkeypatch.setattr(verify, 'prepare_vat_photo', lambda image: view)
    monkeypatch.setattr(verify, 'vat_codes', lambda image: [])
    calls = []

    def recognize(images):
        calls.append(images[0])
        if len(calls) == 1:
            return payload(form(None, None, '113.00'))
        if case == 'failure':
            raise RecognitionError('unreadable')
        if case == 'multiple':
            return {'document_count': 2}
        return payload(form(tax='13.01' if case == 'mismatch' else '13.00',
                            number='9' * 20 if case == 'wrong_id' else NUMBER))

    with Image.new('RGB', (300, 150)) as image:
        result = verify.read_checked([image], recognize)
        assert calls == [image, view.image]
        with pytest.raises(ValueError):
            view.image.getpixel((0, 0))
    if case == 'multiple':
        assert result == {'document_count': 2}
        return
    assert result['total'] == '113.00'
    if case == 'success':
        assert result['tax'] == '13.00' and 'vat_photo_recovery' in codes(result)
        assert result['_ocr_evidence']['tax']['bbox'] == (255, 102.5, 295, 110)
    else:
        assert result['tax'] is None and 'vat_photo_recovery' not in codes(result)


def native(monkeypatch, body, backend=None):
    text = '增值税普通发票\n发票号码：01234567\n' + body
    document = Document('pdf', b'', pages=[Page(1, text, Source.PDF_TEXT)])
    monkeypatch.setattr('cninvoice.documents.load', lambda *a, **kw: document)
    monkeypatch.setattr('cninvoice.documents.render', lambda *a: [Image.new('RGB', (10, 10))])
    return InvoiceReader(backend, ocr='always' if backend else 'auto').read(b'invoice')


def test_direct_pdf_with_hundred_fold_disagreement_is_flagged(monkeypatch):
    result = native(monkeypatch, '合计¥10000.00¥1300.00\n价税合计(大写)壹佰壹拾叁元整(小写)¥11300.00')
    assert result.amount is result.tax is result.total is None
    assert 'vat_decimal_uncertain' in {issue.code for issue in result.issues}


def test_starred_tax_prohibits_filling_zero_even_with_forced_ocr(monkeypatch):
    text = '合计¥100.00***\n价税合计(小写)¥100.00'
    direct = native(monkeypatch, text)
    assert direct.total == Decimal('100.00') and direct.tax is None
    assert {item.code for item in direct.issues} == {'vat_tax_marker'}
    backend = SimpleNamespace(recognize=lambda images: {'tax': '0.00'})
    assert native(monkeypatch, text, backend).tax is None


def test_conflicting_ocr_identity_does_not_fill_missing_fields(monkeypatch):
    backend = SimpleNamespace(recognize=lambda images: {'invoice_number': '87654321', 'total': '113.00'})
    result = native(monkeypatch, '', backend)
    assert result.invoice_number == '01234567' and result.total is None
    assert 'conflicting_field' in {item.code for item in result.issues}

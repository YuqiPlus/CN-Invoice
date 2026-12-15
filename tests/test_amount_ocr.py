from __future__ import annotations

import json
from decimal import Decimal

import pytest
from PIL import Image

from cninvoice import ReaderConfig, RecognitionError
from cninvoice._amount_ocr import AmountReader, _candidates, _decode, _money
from cninvoice.ocr import OCRLine

BOX = dict(amount=(300, 210, 370, 228), tax=(440, 210, 500, 228), total=(380, 240, 460, 260))


@pytest.fixture
def reader(tmp_path):
    (tmp_path / 'amount.json').write_text(json.dumps(
        dict(format='cninvoice-amount-ctc-v1', alphabet='0123456789.-,¥', height=32, width=224)))
    (tmp_path / 'amount.onnx').write_bytes(b'not loaded')
    return AmountReader(tmp_path, 2)


def page(**kwargs):
    obj = dict(kind='vat_invoice', amount='100.00', tax='13.00', total=None,
               _ocr_issues=[], _ocr_evidence={}, _ocr_lines=[],
               _vision_detections=[dict(field='vat.' + k, score=.9, bbox=box, page=1)
                                   for k, box in BOX.items()])
    obj.update(kwargs)
    for k, box in BOX.items():
        if obj[k] is None:
            continue
        row = dict(text='¥' + obj[k], bbox=box, score=.98, page=1)
        obj['_ocr_lines'].append(row)
        obj['_ocr_evidence'][k] = dict(row, source='ocr')
    return obj


def run(reader, obj, amounts):
    def recognize(image, boxes):
        return [(field, OCRLine(text, box, .99)) for field, box in boxes
                for text in amounts.get(field, [])]
    reader.read = recognize
    with Image.new('RGB', (600, 400), 'white') as image:
        reader.refine(image, obj)
    return obj


@pytest.mark.parametrize('bad', ['***', '', '¥', '¥1,23.40', '¥1.2', '1234', '1.2.3', '-¥2.00',
                                 '¥¥42.00', '3.500', '1.00 2.00', '12345678901234567.00'])
def test_refuse_malformed_or_incomplete_readings(bad):
    assert _money(bad) is None


def test_literal_sign_and_thousands():
    assert _money('¥-1,234.56') == Decimal('-1234.56')
    assert _money('0.00') == Decimal('0.00')


def test_decode_repeat_and_blank():
    np = pytest.importorskip('numpy')
    pytest.importorskip('cv2')
    # ¥ - 11.00    repeated frames for a digit collapse until a blank occurs.
    codes = [14, 12, 2, 2, 0, 2, 11, 1, 0, 1, 0]
    row = np.eye(15, dtype=np.float32)[codes] * 40
    (text, score), = _decode(row[None])
    assert text == '¥-11.00' and score > .99


def test_two_distinct_views_required():
    line = OCRLine('¥113.00', BOX['total'], .98)
    weak = OCRLine('¥113.00', (380, 239, 460, 261), .70)
    assert not _candidates([('total', line)] * 2 + [('total', weak)])['total']


def test_recover_and_keep_literal_evidence(reader):
    result = page(_ocr_issues=[dict(code='vision_field_unreadable', field='vat.total')])
    run(reader, result, dict(total=['¥113.00'], tax=['¥13.00']))
    assert result['total'] == '113.00'
    assert result['_ocr_evidence']['total']['text'] == '¥113.00'
    assert [i['code'] for i in result['_ocr_issues']] == ['vat_amount_recovery']


@pytest.mark.parametrize('key', ['amount', 'tax', 'total'])
def test_no_arithmetic_completion(reader, key):
    prices = dict(amount='100.00', tax='13.00', total='113.00')
    result = page(**{**prices, key: None})
    run(reader, result, {k: [v] for k, v in prices.items() if k != key})
    assert result[key] is None


def test_sign_and_conflict_checks(reader):
    signed = page(amount='-100.00', tax='-13.00')
    run(reader, signed, dict(amount=['¥-100.00'], total=['¥-113.00']))
    assert signed['total'] == '-113.00'
    wrong_sign = page(total='-113.00')
    run(reader, wrong_sign, dict(tax=['¥13.00'], total=['¥113.00']))
    assert wrong_sign['total'] != '113.00'
    written = page(total_in_words='壹佰壹拾肆元整')
    run(reader, written, dict(tax=['¥13.00'], total=['¥113.00']))
    assert written['total'] is None


def test_qr_disagreement_vetoes_retry(reader, monkeypatch):
    from cninvoice._vat_qr import VatCode
    code = VatCode('12345678', Decimal('114.00'), None, (1, 2, 3, 4), '20260101')
    monkeypatch.setattr('cninvoice._amount_ocr.vat_codes', lambda image: [code])
    obj = page(invoice_number=code.number)
    run(reader, obj, dict(amount=['¥100.00'], total=['¥113.00']))
    assert obj['total'] is None and obj['_ocr_issues'][0]['code'] == 'vat_qr_conflict'


def test_ambiguous_balanced_paths_rejected(reader):
    obj = page()
    run(reader, obj, dict(amount=['¥100.00', '¥110.00'], total=['¥113.00', '¥123.00']))
    assert obj['total'] is None


def test_unresolved_gross_disagreement_with_mismatched_subtotals(reader):
    obj = page(total='111.00')
    run(reader, obj, dict(total=['¥115.00'], tax=['¥13.00']))
    assert obj['total'] is None and 'total' not in obj['_ocr_evidence']
    assert obj['_ocr_issues'][0]['code'] == 'vat_amount_conflict'


def test_repeated_equal_cells_need_distinct_rows(reader):
    obj = page(tax=None)
    obj['_vision_detections'][2]['bbox'] = BOX['amount']
    run(reader, obj, dict(amount=['¥100.00'], total=['¥100.00']))
    assert obj['total'] is None


def test_separate_gross_read_does_not_invent_zero(reader):
    obj = page(tax=None)
    run(reader, obj, dict(amount=['¥100.00'], total=['¥100.00']))
    assert obj['total'] == '100.00' and obj['tax'] is None


def test_stars_veto_false_numeric_tax(reader):
    obj = page(tax=None, total='113.00')
    obj['_ocr_lines'].append(dict(text='***', bbox=BOX['tax'], score=.95))
    run(reader, obj, dict(amount=['¥100.00'], tax=['¥13.00'], total=['¥113.00']))
    assert obj['tax'] is None


@pytest.mark.parametrize('kwargs', [
    dict(total='113.00'), dict(kind='rail_ticket'), dict(document_count=2),
    dict(_ocr_issues=[dict(code='vat_qr_conflict')]), dict(_ocr_issues=[dict(code='vat_written_conflict')]),
    dict(_ocr_issues=[dict(code='vision_field_ambiguous')]), dict(_vision_detections=[]),
])
def test_optional_reader_skips_balanced_or_unsafe_regions(reader, kwargs):
    reader.read = lambda *_: pytest.fail('unexpected second pass')
    with Image.new('RGB', (600, 400)) as image:
        reader.refine(image, page(**kwargs))


def test_runtime_failure_keeps_page(reader):
    def fail(*args):
        raise RuntimeError
    reader.read = fail
    obj = page()
    with Image.new('RGB', (600, 400)) as image:
        reader.refine(image, obj)
    assert obj['amount'] == '100.00' and obj['_ocr_issues'][0]['code'] == 'vat_amount_unavailable'


def test_configuration_requires_explicit_vat_and_local_model(reader):
    with pytest.raises(ValueError, match='specialists'):
        ReaderConfig(recognizer='native', amount_model_dir=reader.path.parent)
    with pytest.raises(ValueError, match='vat_invoice'):
        ReaderConfig(recognizer='specialists', ocr_model_dir='.', amount_model_dir=reader.path.parent).create_reader()
    reader.path.unlink()
    with pytest.raises(RecognitionError, match='amount.onnx'):
        AmountReader(reader.path.parent, threads=1)

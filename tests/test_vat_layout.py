from dataclasses import asdict, replace
from decimal import Decimal
from types import SimpleNamespace
import json

from PIL import Image
import pytest

from cninvoice import ReaderConfig
from cninvoice.cli import main
from cninvoice.errors import RecognitionError
from cninvoice.ocr import OCRLine, RapidOCRBackend
from cninvoice.vision import FieldDetection, extract_detected_fields


def line(text, x, y, width=70, score=.98):
    return OCRLine(text, (x, y, x + width, y + 20), score)


def table(amount='¥100.00', tax='0.00', label='合计', total='¥100.00'):
    return [
        line('增值税电子普通发票', 140, 0, 200),
        line('发票号码:01234567', 400, 0, 160),
        line('金额', 300, 60), line('税率', 400, 60), line('税额', 500, 60),
        line(label, 40, 170), line(amount, 300, 170), line(tax, 500, 170),
        line('价税合计(大写)', 20, 200, 130), line('(小写)' + total, 420, 200, 150),
    ]


def parse(lines, **kwargs):
    return extract_detected_fields([], lines, known_kind='vat_invoice', **kwargs)


def test_printed_zero_with_no_currency_mark_has_evidence():
    data = parse(table())
    assert data['tax'] == '0.00'
    assert data['_ocr_evidence']['tax']['text'] == '0.00'
    assert data['_ocr_evidence']['tax']['bbox'] == [500, 170, 570, 190]


@pytest.mark.parametrize('tax', ['***', '免税', '不征税', '', '0%', '0.00%', '待核'])
def test_no_tax_inferred_from_equal_amount_and_total(tax):
    data = parse(table(tax=tax))
    assert data['amount'] == data['total'] == '100.00'
    assert data['tax'] is None and 'tax' not in data['_ocr_evidence']


def test_split_heading_and_signs():
    lines = table('−100.00', '-13.00', total='¥-113.00')
    lines[2:3] = [line('金', 300, 60, 20), line('额', 350, 60, 20)]
    result = parse(lines)
    assert result['amount'] == '-100.00' and result['tax'] == '-13.00'
    assert result['total'] == '-113.00'
    assert parse([x for x in lines if x.text != '税率'])['tax'] is None


def test_fragmented_subtotal_label_requires_both_currency_marks_and_gross():
    lines = table(label='计', tax='¥0.00')
    assert parse(lines)['tax'] == '0.00'
    assert parse(lines[:-1])['tax'] is None
    assert parse(table(label='计'))['tax'] is None


def test_do_not_use_detail_row_or_pick_between_two_possible_cells():
    lines = table(tax='***') + [line('13.00', 500, 120)]
    assert parse(lines)['tax'] is None
    assert parse(table() + [line('13.00', 510, 170)])['tax'] is None
    assert parse(table() + [line('13%', 400, 170)])['tax'] is None
    assert parse(table(label='货物'))['tax'] is None
    assert parse(table(tax='') + [replace(line('0.00', 500, 170), page=2)])['tax'] is None


def test_local_second_pass_has_to_agree_on_literal_and_preserve_bbox():
    def read(images):
        assert [im.size for im in images] == [(210, 60)] * 2
        return [('￥100.00', .96), ('¥100.00', .95)]

    detection = FieldDetection('vat.amount', (300, 170, 370, 190), .95)
    with Image.new('RGB', (600, 260)) as image:
        result = extract_detected_fields([detection], table('10000中'), retry=(image, read))
    assert result['amount'] == '100.00'
    assert result['_ocr_evidence']['amount']['score'] == .95
    assert result['_ocr_evidence']['amount']['bbox'] == [300, 170, 370, 190]
    assert not any(i['code'] == 'vision_field_unreadable' for i in result['_ocr_issues'])


@pytest.mark.parametrize('reads', [
    [], [('¥100.00', .99)], [('¥100.00', .99), ('¥100.01', .99)],
    [('¥100.00', .89), ('¥100.00', .93)], [('¥-100.00', .99)] * 2,
    [('¥10000', .99)] * 2,
])
def test_inconclusive_crops_leave_amount_missing(reads):
    with Image.new('RGB', (600, 260)) as image:
        result = parse(table('10000中'), retry=(image, lambda images: reads))
    assert result['amount'] is None


def test_retry_requires_visible_subtotal_label():
    with Image.new('RGB', (600, 260)) as image:
        for text, expected in [('合计', '0.00'), ('明细', None)]:
            result = parse(table(label=''), retry=(image, lambda images: [(text, .98)] * 2))
            assert result['tax'] == expected


def test_written_unit_retry_cannot_change_the_digits():
    lines = table(total='') + [line('壹佰圈整', 200, 200, 120)]
    with Image.new('RGB', (600, 260)) as image:
        for text, expected in [('壹佰圆整', '100.00'), ('贰佰圆整', None), ('负壹佰圆整', None)]:
            result = parse(lines, retry=(image, lambda images: [(text, .98)] * 2))
            assert result['total'] == expected


def test_low_quality_subtotals_need_validation_and_must_not_be_computed():
    def read(tax):
        return parse([replace(x, score=.83) for x in table(tax=tax)])

    assert read('0.00')['amount'] == '100.00'
    for tax in ('3.00', ''):
        result = read(tax)
        assert result['amount'] is result['tax'] is None
        assert 'amount' not in result['_ocr_evidence']
        assert any(i['code'] == 'vat_value_uncertain' for i in result['_ocr_issues'])


@pytest.fixture()
def mocked_ocr(monkeypatch, tmp_path):
    models = tmp_path / 'models'
    models.mkdir()
    for name in RapidOCRBackend.MODEL_FILES:
        (models / name).touch()
    monkeypatch.setattr('importlib.util.find_spec', lambda name: SimpleNamespace(origin=str(tmp_path / '__init__.py')))
    lines = table()
    monkeypatch.setattr(RapidOCRBackend, 'recognize', lambda self, images: {'_ocr_lines': [asdict(x) for x in lines]})
    file = tmp_path / 'sample.jpg'
    Image.new('RGB', (600, 260)).save(file)
    return lines, file


def test_packaged_ocr_and_cli(mocked_ocr, capsys):
    _, file = mocked_ocr
    invoice = ReaderConfig(recognizer='vat-layout').create_reader().read(file)
    assert invoice.invoice_number == '01234567' and invoice.tax == Decimal('0')
    assert invoice.sources['tax'].text == '0.00' and invoice.needs_review
    assert not any(i.code.startswith('vision_') or i.code == 'vat_label_recovery' for i in invoice.issues)
    assert main([str(file), '--vat-layout']) == 0
    assert json.loads(capsys.readouterr().out)['total'] == '100.00'


def test_vat_defaults_to_both_bundled_models(mocked_ocr, monkeypatch, capsys):
    from cninvoice import SpecialistVisionBackend
    _, file = mocked_ocr
    reader = ReaderConfig(recognizer='vat').create_reader()
    assert isinstance(reader.backend, SpecialistVisionBackend)
    assert reader.backend._amount_reader.session is None
    assert not reader.backend._experts

    def recognize(backend, images):
        assert backend.model_dirs['vat_invoice'] == reader.backend.model_dirs['vat_invoice']
        assert backend._amount_reader.path == reader.backend._amount_reader.path
        return {'kind': 'vat_invoice', 'total': '99.99'}

    monkeypatch.setattr(SpecialistVisionBackend, 'recognize', recognize)
    assert main([str(file), '--vat']) == 0
    assert json.loads(capsys.readouterr().out)['total'] == '99.99'


def test_vat_models_run_on_cpu_with_custom_ocr_directory(tmp_path):
    pytest.importorskip('onnxruntime')
    pytest.importorskip('cv2')
    for name in RapidOCRBackend.MODEL_FILES:
        (tmp_path / name).touch()
    backend = ReaderConfig(recognizer='vat', ocr_model_dir=tmp_path).create_reader().backend
    assert backend.ocr.model_dir == tmp_path
    backend.ocr.recognize = lambda images: {'_ocr_lines': [asdict(x) for x in table()]}
    with Image.new('RGB', (600, 260), 'white') as image:
        result = backend.recognize([image])
        assert result['_specialist_route']['status'] == 'expert_used'
        assert backend._experts['vat_invoice']._session is not None
        reads = backend._amount_reader.read(image, [('total', (420, 200, 550, 220))])
        assert [key for key, _ in reads] == ['total']


def test_vat_reader_rejects_other_titles_and_multiple_invoices(mocked_ocr):
    lines, file = mocked_ocr
    reader = ReaderConfig(recognizer='vat-layout').create_reader()
    lines[0] = line('铁路电子客票', 10, 10)
    assert reader.read(file).total is None
    lines[0] = table()[0]
    lines.append(line('价税合计', 10, 230))
    result = reader.read(file)
    assert result.total is None and 'multiple_documents' in {i.code for i in result.issues}


@pytest.mark.parametrize('mode', ['vat', 'vat-layout'])
def test_missing_ocr_dependency_is_actionable(monkeypatch, mode):
    monkeypatch.setattr('importlib.util.find_spec', lambda name: None)
    with pytest.raises(RecognitionError, match=r'cninvoice\[ocr\]'):
        ReaderConfig(recognizer=mode).create_reader()


def test_adjacent_detail_row_cannot_replace_missing_subtotals():
    lines = table(amount='', tax='***') + [line('97.00', 300, 150), line('3.00', 500, 150)]
    result = parse(lines)
    assert result['tax'] is result['amount'] is None
    lines[7] = line('', 500, 170)
    result = parse(lines)
    assert result['tax'] is result['amount'] is None


@pytest.mark.parametrize('extra', ['增值税专用发票', '发票号码:99999999', '(小写)¥100.00'])
def test_partial_invoices_on_one_page_are_not_combined(mocked_ocr, extra):
    lines, file = mocked_ocr
    lines.append(line(extra, 100, 230))
    result = ReaderConfig(recognizer='vat-layout').create_reader().read(file)
    assert result.invoice_number is result.total is None
    assert 'multiple_documents' in {i.code for i in result.issues}


def test_currency_mark_does_not_rescue_unreadable_total():
    lines = [replace(x, score=.35) for x in table(tax='')]
    assert parse(lines)['total'] is None


@pytest.mark.parametrize('second_pass', [
    'agrees', 'other_invoice', 'different_components', 'sum_mismatch',
    'low_confidence', 'missing_total', 'multiple', 'error',
])
def test_stamp_retry_requires_a_second_independent_read(mocked_ocr, monkeypatch, second_pass):
    lines, file = mocked_ocr
    reader = ReaderConfig(recognizer='vat-layout').create_reader()
    first = lines[:-1]
    second = table()
    if second_pass == 'other_invoice':
        second[1] = replace(second[1], text='发票号码:81234567')
    elif second_pass == 'different_components':
        second = table(amount='¥99.00', tax='1.00')
    elif second_pass == 'sum_mismatch':
        second = table(total='¥101.00')
    elif second_pass == 'low_confidence':
        second[-1] = replace(second[-1], score=.6)
    elif second_pass == 'missing_total':
        second = first
    elif second_pass == 'multiple':
        second.append(line('价税合计', 5, 230))
    calls = []

    def recognize(images):
        calls.append(images[0].mode)
        if len(calls) == 2 and second_pass == 'error':
            raise RecognitionError('unavailable')
        return {'_ocr_lines': [asdict(x) for x in (first if len(calls) == 1 else second)]}

    monkeypatch.setattr(reader.backend.ocr, 'recognize', recognize)
    invoice = reader.read(file)
    assert calls == ['RGB', 'L']
    assert invoice.amount == Decimal('100.00') and invoice.tax == Decimal('0.00')
    if second_pass == 'agrees':
        assert invoice.total == Decimal('100.00')
        assert invoice.sources['total'].text == '(小写)¥100.00'
        assert 'vat_stamp_recovery' in {i.code for i in invoice.issues}
        assert invoice.needs_review
    else:
        assert invoice.total is None and 'total' not in invoice.sources


def test_conflicting_totals_do_not_trigger_stamp_retry(mocked_ocr, monkeypatch):
    lines, file = mocked_ocr
    lines.append(line('壹佰零壹元整', 190, 200, 150))
    reader = ReaderConfig(recognizer='vat-layout').create_reader()
    def recognize(images):
        assert images[0].mode == 'RGB'
        return {'_ocr_lines': [asdict(x) for x in lines]}

    monkeypatch.setattr(reader.backend.ocr, 'recognize', recognize)
    invoice = reader.read(file)
    assert invoice.total is None
    assert any(i.code == 'vat_label_conflict' for i in invoice.issues)

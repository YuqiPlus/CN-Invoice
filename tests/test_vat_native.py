from decimal import Decimal

import pytest

from cninvoice import InvoiceReader, Source
from cninvoice.documents import Document, Page
from cninvoice.parsers import parse_text


TITLE = "电子发票（普通发票）      发票号码：00000001234567890123"


@pytest.mark.parametrize("source", [Source.PDF_TEXT, Source.OFD_TEXT])
def test_native_vat_shifted_labels_keep_printed_values_and_page(source):
    invoice = parse_text(
        TITLE + "\n合 计   100.00￥    13.00￥\n价税合计（大写） （小写）壹佰壹拾叁元整    ￥ 113.00",
        source,
        page=2,
    )
    assert invoice.invoice_type == "电子发票(普通发票)"
    assert invoice.invoice_number == "00000001234567890123"
    assert (invoice.amount, invoice.tax, invoice.total) == (Decimal("100"), Decimal("13"), Decimal("113"))
    assert invoice.total_in_words == "壹佰壹拾叁元整"
    assert invoice.sources["total"].source == source and invoice.sources["total"].page == 2


@pytest.mark.parametrize("tail", ["", "¥113.000", "¥113.00¥114.00", "\n¥113.00", "备注 ¥113.00"])
def test_shifted_labels_require_a_single_printed_numeric_total_on_the_same_row(tail):
    invoice = parse_text(TITLE + "\n合计￥100.00￥13.00\n价税合计（大写）（小写）壹佰壹拾叁元整" + tail, Source.PDF_TEXT)
    assert invoice.amount == Decimal("100") and invoice.tax == Decimal("13")
    assert invoice.total is None


@pytest.mark.parametrize("marker", ["***", "免税", "不征税"])
def test_vat_exempt_aggregate_keeps_only_printed_amount(marker):
    invoice = parse_text(TITLE + "\n合计 ￥100.00 " + marker, Source.PDF_TEXT)
    assert invoice.amount == Decimal("100") and invoice.tax is None and invoice.total is None
    missing_column = parse_text(TITLE + "\n合计 ￥100.00", Source.PDF_TEXT)
    assert missing_column.amount is None and missing_column.tax is None


def test_red_total_keeps_its_sign_and_does_not_override_an_arithmetic_mismatch(monkeypatch):
    text = TITLE + "\n合计−100.00￥ −13.00￥\n价税合计（大写）（小写）负壹佰壹拾肆元整 ￥−114.00"
    document = Document("pdf", b"", pages=[Page(1, text, Source.PDF_TEXT)])
    monkeypatch.setattr("cninvoice.documents.load", lambda *args, **kwargs: document)
    invoice = InvoiceReader().read(b"sample")
    assert (invoice.amount, invoice.tax, invoice.total) == (Decimal("-100"), Decimal("-13"), Decimal("-114"))
    assert {issue.code for issue in invoice.issues} == {"amount_mismatch"}
    assert invoice.needs_review


@pytest.mark.parametrize("left,right", [("购", "销"), ("买", "售")])
def test_vertical_party_headings_are_not_part_of_company_names(left, right):
    invoice = parse_text(TITLE + f"\n{left}  名称：甲供销     {right}  名称：乙公司", Source.PDF_TEXT)
    assert invoice.buyer.name == "甲供销"
    assert invoice.seller.name == "乙公司"


def test_misordered_party_labels_need_two_distinct_columns():
    label = "统一社会信用代码/纳税人识别号："
    text = (TITLE + "\n购  名称：甲公司       乙公司销名称：\n"
            "信   A12345678901234567       B12345678901234567信\n"
            f"息  {label}     息  {label}")
    invoice = parse_text(text, Source.PDF_TEXT)
    assert (invoice.buyer.name, invoice.seller.name) == ("甲公司", "乙公司")
    assert (invoice.buyer.tax_id, invoice.seller.tax_id) == ("A12345678901234567", "B12345678901234567")
    merged = parse_text(text.replace("       ", ""), Source.PDF_TEXT)
    assert merged.buyer.name is None and merged.seller.name is None
    assert merged.buyer.tax_id is None and merged.seller.tax_id is None


def test_shifted_totals_do_not_apply_to_unlabelled_detail_rows_or_ocr():
    text = TITLE + "\n商品100.00￥13.00￥\n价税合计（大写）（小写）壹佰壹拾叁元整￥113.00"
    native = parse_text(text, Source.PDF_TEXT)
    assert native.amount is None and native.tax is None
    assert parse_text(text, Source.OCR).total is None

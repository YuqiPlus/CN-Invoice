# CN-Invoice 横版增值税发票模型

这两个 ONNX 模型面向中文横版增值税发票。字段检测器在整张发票上定位金额和票号，金额识别器在首轮读数不完整或有疑点时重读金额区域。一般用户只需安装 Python 包。

```bash
python -m pip install -U "cninvoice[ocr]>=0.3.0"
cninvoice invoice.jpg --vat
```

```python
from cninvoice import ReaderConfig

reader = ReaderConfig(recognizer="vat").create_reader()
invoice = reader.read("invoice.jpg")
print(invoice.invoice_number, invoice.amount, invoice.tax, invoice.total)
print(invoice.needs_review, invoice.issues)
```

## 模型文件

| 路径 | 用途 |
| --- | --- |
| `vat_invoice/detector.onnx` | 320 × 320 RGB 图像上的四类字段定位，输出边界框、置信度和类别 |
| `vat_invoice/model.json` | 类别顺序、尺寸和检测阈值 |
| `amount/amount.onnx` | 32 × 224 灰度字行的 CTC 识别，保留负号和小数点 |
| `amount/amount.json` | 字符表、尺寸和格式版本 |

PyPI 发行包已包含这四个文件。GitHub Release 的单独 ZIP 方便检查模型或自行集成。ZIP 不包含通用 OCR 权重，也不是 `ReaderConfig.from_bundle()` 使用的完整便携包。安装时由 RapidOCR 3.10.0 提供通用 OCR，识别时无需联网。要指定解压后的模型目录，可运行以下代码。

```python
from cninvoice import ReaderConfig, RapidOCRBackend

reader = ReaderConfig(
    recognizer="specialists",
    specialist_model_dirs={"vat_invoice": "./vat_invoice"},
    amount_model_dir="./amount",
    ocr_model_dir=RapidOCRBackend.packaged_models(),
).create_reader()
```

## 训练和适用范围

定位器使用票面标注框训练，金额模型使用实际金额裁图及合成数字，并模拟模糊与印章遮挡。发布文件不包含票据、标注、裁图或训练检查点。模型和代码按项目 MIT 许可证提供，第三方依赖遵循各自的许可。

两个模型与版面规则、OCR 和金额核对配合使用。模糊、缺边、遮挡、红字和非标准版式仍可能导致漏读或错读。金额缺失时保留空值，不能将空值当作零。请在报销前核对原件。模型不能验证发票真伪。

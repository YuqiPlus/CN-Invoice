# CN-Invoice

将中国发票和报销票据解析为 Python `Invoice` 对象。支持 PDF、OFD、XML 和图片。先读取结构化数据和文字层，扫描件和照片可在本地用 CPU 识别。

- 横版增值税发票可提取发票号码、不含税金额、税额和价税合计。
- 金额使用 `Decimal`，缺失字段返回 `None`，发票号码保留前导零。
- 可查阅字段来源、金额校验结果和复核提示。
- 铁路、航空等票据有独立的字段结构。需要识图时，可以按票种配置专用模型，也可选择云端识别或 AI 复核。

## 安装

需要 Python 3.10 或更高版本。根据输入文件选择一种安装方式。

| 用途 | 安装命令 |
| --- | --- |
| 解析 PDF 文字层、OFD、XML | `python -m pip install cninvoice` |
| 使用内置模型识别横版增值税发票照片、截图和扫描件 | `python -m pip install -U "cninvoice[ocr]"` |
| 加载自备 ONNX 字段检测器和金额模型 | `python -m pip install "cninvoice[vision]"` |

## 快速开始

从 0.3.0 起，`cninvoice[ocr]` 自带**增值税发票字段定位模型和金额识别模型**。配合 RapidOCR 在本地运行，无需手动下载权重、配置模型目录或申请 API 密钥。批量识别时建议复用同一个读取器。

```bash
python -m pip install -U "cninvoice[ocr]"
cninvoice invoice.jpg --vat
```

```python
from cninvoice import ReaderConfig

reader = ReaderConfig(recognizer="vat").create_reader()
invoice = reader.read("invoice.jpg")
print(invoice.invoice_number, invoice.amount, invoice.tax, invoice.total)
if invoice.needs_review:
    print(invoice.issues)
```

如果只处理有文字层或结构化数据的文件，使用基础安装和 `read_invoice()` 即可。

```python
from cninvoice import read_invoice

invoice = read_invoice("invoice.pdf")

print(invoice.kind)            # 票据类型
print(invoice.invoice_number)  # 发票号码
print(invoice.amount)          # 不含税金额
print(invoice.tax)             # 税额
print(invoice.total)           # 价税合计
print(invoice.needs_review)    # 是否需要人工核对

# 转为 JSON，金额序列化为字符串
print(invoice.model_dump_json(indent=2))
```

`read_invoice()` 接受文件路径、`bytes` 或二进制文件对象。PDF、OFD、XML 优先直接解析；扫描件和图片需要配置识图后端。

```python
from pathlib import Path
from cninvoice import read_invoice

invoice = read_invoice(Path("invoice.xml"))
invoice = read_invoice(Path("invoice.ofd").read_bytes())

with open("invoice.pdf", "rb") as file:
    invoice = read_invoice(file)
```

## 返回字段

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `kind` | `InvoiceKind` | 增值税发票、铁路客票、航空行程单等票据类型 |
| `invoice_number` | `str \| None` | 发票号码，保留前导零 |
| `invoice_code` | `str \| None` | 发票代码 |
| `issue_date` | `date \| None` | 开票日期 |
| `amount` | `Decimal \| None` | 不含税合计金额 |
| `tax` | `Decimal \| None` | 合计税额 |
| `total` | `Decimal \| None` | 价税合计或票据总金额 |
| `buyer` / `seller` | `Party` | 购销方名称、税号、地址及银行信息 |
| `items` | `list[LineItem]` | 明细项目 |
| `rail` / `air` | `RailJourney \| AirJourney \| None` | 铁路或航空行程信息 |
| `sources` | `dict[str, Evidence]` | 字段来源及可用的票面证据 |
| `issues` | `list[Issue]` | 缺项、冲突和校验提示 |
| `needs_review` | `bool` | 是否需要人工核对 |

字段是否有值取决于票面内容、文件格式和识别后端。未识别出的金额保持 `None`；票面明确为零才返回零。`amount`、`tax`、`total` 全部读取到时会检查相加关系，但不会通过计算补齐缺项。

## 本地图片识别

### 横版增值税发票

在命令行中使用 `--vat` 启用本地识别。

```bash
cninvoice invoice.jpg --vat
cninvoice scanned.pdf --vat
```

读取器会先尝试解析 PDF、OFD、XML 的文字或结构化数据。图片模式在本地读取发票号码、合计金额、税额和价税合计。税额印为 `0.00` 时可返回零，星号、免税标志和无法确认的金额保留为 `None`。识别结果可通过 `invoice.sources` 核对原文及位置。请优先提供清晰的原件，每页仅放一张发票。

优先传入原始 PDF。对于文字错序的横版发票，读取器会尝试按 PDF 字符位置恢复合计行。处理照片时，如果金额缺失或不一致，读取器会尝试校正表格倾斜、透视和阴影，补读字段的位置仍对应原图。

图片中的价税合计会与可辨认的大写金额及本地解码的二维码交叉核对。数电票小写金额丢失小数点时，只有票号及带符号的完整数字都吻合、已有证据无冲突，才可采用二维码中的金额。无法确认时保留空值或提示复核。三项金额的加和仅用于校验，不能生成缺失金额。这些检查不能鉴别发票真伪。

### 使用自备字段检测器

默认的 `--vat` 和 `recognizer="vat"` 已启用两个内置模型。若要复用 0.2.0 的纯版面识别方式，使用 `--vat-layout` 或 `recognizer="vat-layout"`。可以在 [GitHub Releases](https://github.com/YuqiPlus/CN-Invoice/releases) 单独下载 ONNX 模型及参数，详见[模型说明](https://github.com/YuqiPlus/CN-Invoice/blob/main/src/cninvoice/weights/README.md)。

以下两种方式供自行替换模型的开发者使用。

#### 加载模型包

将模型包解压，传入包含 `bundle.json` 的目录：

```python
from cninvoice import ReaderConfig

reader = ReaderConfig.from_bundle("./models/vat-bundle").create_reader()
invoice = reader.read("invoice.png")

print(invoice.total)
print(invoice.needs_review)
```

`from_bundle()` 校验模型文件的大小与 SHA-256，使用包内的检测器及 OCR 文件。如果包中还有金额识别模型，读取器会在需要时对金额栏进行第二次识别。

#### 直接指定模型目录

```python
from cninvoice import ReaderConfig

reader = ReaderConfig(
    recognizer="specialists",
    specialist_model_dirs={"vat_invoice": "./models/vat"},
    ocr_model_dir="./models/ocr",
).create_reader()

invoice = reader.read("invoice.jpg")
```

检测器目录包含 `detector.onnx` 和 `model.json`。票种配置项包括 `vat_invoice`、`rail_einvoice`、`ride_itinerary`、`air_itinerary`；每项需要对应的模型。OCR 模型文件名及模型包构建方式见 [模型配置](https://github.com/YuqiPlus/CN-Invoice/blob/main/docs/MODELS.md)。

视觉识别当前用于单张图片或单页文件。OCR／模型结果会标记为待复核，模糊、遮挡、红字及不同版式可能导致字段缺失。

## 命令行

```bash
cninvoice invoice.pdf
cninvoice invoice.xml
cninvoice invoice.png --vision-model ./models/vat --ocr-models ./models/ocr
```

输出为 JSON。更多选项见 `cninvoice --help`。

## 开发与训练

```bash
git clone https://github.com/YuqiPlus/CN-Invoice.git
cd CN-Invoice
python -m pip install -e ".[dev,benchmark,ocr]"
python -m pytest
```

训练依赖：

```bash
python -m pip install -e ".[train,vision,benchmark]"
```

`training/` 包含样本准备、可选教师模型标注、标注校验、票种拆分、检测器训练和 ONNX 导出工具。各脚本通过 `--help` 查看参数。数据处理工具的私有输出放在 `.private/` 下。

欢迎通过 [Issues](https://github.com/YuqiPlus/CN-Invoice/issues) 提交问题和通过 Pull Request 贡献改进。发行流程见 [发布指南](https://github.com/YuqiPlus/CN-Invoice/blob/main/docs/PUBLISHING.md)。

## 许可证

代码和内置增值税模型采用 [MIT License](https://github.com/YuqiPlus/CN-Invoice/blob/main/LICENSE)。使用第三方模型或数据时，请保留其各自的许可证与来源说明。

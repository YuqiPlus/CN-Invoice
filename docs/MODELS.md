# 本地模型配置

本地推理使用 ONNX Runtime CPU 后端。0.3.0 起，横版增值税发票默认使用内置 ONNX 字段定位器和金额识别器，搭配 RapidOCR 读取文字。

## 横版增值税发票

安装 `python -m pip install "cninvoice[ocr]"` 后，用 `ReaderConfig(recognizer="vat").create_reader()` 或 `cninvoice invoice.jpg --vat` 读取单页票据。本版的 `ocr` 和 `vision` 依赖固定使用 RapidOCR 3.10.0。不同版本的文字分行结果可能影响低清票种判断。默认使用 RapidOCR 包内的三个模型文件。若该安装包没有随附模型，请用 `ocr_model_dir` 或 `--ocr-models` 指定下方的 OCR 目录。识别时不会联网下载权重。

如需使用旧版的 OCR 和版面规则，可将识别模式设为 `vat-layout`，或在命令行指定 `--vat-layout`。

图片读取依赖票面标题、列名、合计行和大小写标签。部分金额框或大写单位不清晰时，程序会对同一区域做两次局部识别，结果一致且符合版式约束才用于补读。若图片仅缺价税合计，程序可用红色通道减弱印章干扰，再读一次整页。只有发票号码、不含税金额、税额均与首遍一致，且高置信度的小写总额通过加和校验时，才采用补读值，并标记 `vat_stamp_recovery`。低清图可能缺失字段。请检查 `invoice.needs_review`、`invoice.issues` 及 `invoice.sources`。

### PDF、照片和金额核对

- 推荐直接传 PDF。文字层缺字或错序时，读取器用 PDFium 的字符基线和横坐标尝试还原单张横版增值税表格。恢复的票号和金额不能与已有读数冲突。单页原件有明确的星号、免税或不征税合计栏，且不含税金额等于价税合计时，保留空税额并提示 `vat_tax_marker`。强制渲染 PDF 时，系统字库不完整仍可能导致中文缺失。
- 图片识别使用 `ocr` 或 `vision` 附带的 `zxing-cpp` 在本地读码。未安装解码器或二维码损坏时仍可识别票面。二维码原始校验串不会写入识别证据。旧式八位票号的码内金额可能对应不同栏位，因此仅作核对。
- 在 `vat` 模式或已配置增值税模型的 `specialists` 自动模式下，标题和表头缺字的横版纸票还可按版面判断。程序会核对右上角的八位票号、下方合计栏，以及发票代码和残缺标题或税务表格特征。只有通过这些检查的低清图片才会额外放大重读。采用版面判断时会提示 `vat_layout_recovery`，请核对原件。未读清的金额不会按加减法补齐。
- 图片金额缺失或不平衡时，仅在检测到单张发票表格结构时尝试一次几何校正。纠偏图必须读出三项金额并通过加和校验，已有票号也要一致。采用补读值时标记 `vat_photo_recovery`，并把坐标映射回输入图片。反复读取结果冲突时，部分金额可能留空。
- 三项金额相加吻合也可能同时丢失小数点。横版 VAT 图片中的纯整数金额不能单独作为可靠读数。可用的数电票码需与票号和小写金额的完整带符号数字匹配。检查 `vat_decimal_uncertain`、`vat_qr_recovery`、`vat_qr_conflict` 和 `vat_written_conflict` 等提示，并对照原件确认。码内金额不会用于倒算税额。

## 目录结构

增值税字段模型目录：

```text
models/vat/
├── detector.onnx
└── model.json
```

`detector.onnx` 使用项目训练及导出脚本生成，可使用 `ssdlite320_mobilenet_v3_large` 或增值税专用的 `vat_center_stride4`。`model.json` 记录字段顺序、输入尺寸和阈值；它必须与检测器一起使用，不能仅把任意 ONNX 文件改成相同文件名。

OCR 目录需要以下兼容 RapidOCR 的文件：

```text
models/ocr/
├── PP-OCRv6_det_small.onnx
├── ch_ppocr_mobile_v2.0_cls_mobile.onnx
└── PP-OCRv6_rec_small.onnx
```

普通用户无需配置这些目录。[模型说明](../src/cninvoice/weights/README.md) 列出了单独下载和手动加载权重的方法。单独的模型 ZIP 不含 OCR，不能作为下方的便携模型包加载。

## 按票种加载

```python
from cninvoice import ReaderConfig

reader = ReaderConfig(
    recognizer="specialists",
    specialist_model_dirs={
        "vat_invoice": "./models/vat",
        # 取得对应模型后可增加以下票种：
        # "rail_einvoice": "./models/rail",
        # "ride_itinerary": "./models/ride",
        # "air_itinerary": "./models/air",
    },
    ocr_model_dir="./models/ocr",
).create_reader()
```

OCR 标题及版式规则先选择票种，再调用对应检测器。未配置的票种不会借用其他检测器。`ReaderConfig(document_profile="vat_invoice", ...)` 可在已知票种时显式指定；冲突的票面标题仍会产生复核提示。

## 训练和导出

安装开发及训练依赖后，用以下命令查看数据、检测器和导出脚本的参数：

```bash
python -m pip install -e ".[train,vision,benchmark]"
python training/build_specialists.py --help
python training/train_detector.py --help
python training/export_detector.py --help
```

训练脚本接收本地数据清单和初始权重，导出脚本从训练目录中的 `best.pt` 与 `model.json` 生成 `detector.onnx`，并检查 ONNX 与 PyTorch 输出的一致性。

### 横版增值税专用训练

训练集的 `document_profile` 应为 `vat_invoice`，训练和验证组按发票身份分开。同一份票的截图、原图和增强版本应留在同一组。已有 SSDLite 训练可以加 `--vat-photos`，启用倾斜、旋转、透视、低分辨率和阴影增强。图像与四个字段框使用同一几何变换，验证集保留原图。

另一种选择是从随机权重训练小型卷积网络。该网络在 320 × 320 输入上以 4 像素为步长预测四张热力图，再回归字段框的偏移和宽高。数据清单的字段顺序为 `vat.amount`、`vat.tax`、`vat.total`、`vat.invoice_number`，每张图的每类字段最多一个框。税额为星号时不需要数值框。指定新的输出目录后运行

```bash
python training/train_vat_centers.py \
  --dataset .private/vat/dataset.json \
  --output .private/vat/center-run \
  --device cuda:0 --epochs 140 --batch-size 24 --workers 2
```

该脚本自动导出 `detector.onnx` 和 `model.json`，可直接用于 `specialist_model_dirs`。它按四类字段的验证分数均值选取检查点。各类只计最高分框，分数至少 0.35，交并比至少 0.5 算命中。每类得分等于命中数减去误检数的 0.1 倍，再除以该类标注数。模型定位到正确区域时，OCR 仍可能读错数字。替换模型前应在独立样本上同时检查错读、漏读、税额留空和全流程耗时。

### 可选的增值税金额复读模型

`specialists` 支持在已有增值税定位器和 RapidOCR 之外配置本地金额识别器。该目录包含 `amount.onnx` 和 `amount.json`。省略 `amount_model_dir` 时不加载此模型。完整原件仍优先直接读取。

```python
from cninvoice import ReaderConfig

reader = ReaderConfig(
    recognizer="specialists",
    specialist_model_dirs={"vat_invoice": "./models/vat"},
    ocr_model_dir="./models/ocr",
    amount_model_dir="./models/amount",
).create_reader()
invoice = reader.read("invoice.jpg")
print(invoice.amount, invoice.tax, invoice.total, invoice.issues)
```

金额模型读取定位框及相邻 OCR 行的多个裁图，输入是 32 × 224 的灰度字行，CTC 输出数字及标点。金额完整且加和相符、票种不符、多票或存在明确的标签与二维码冲突时跳过复读。补读值必须在至少两个不同裁框上读到相同的带两位小数的金额，并通过位置和金额组合检查。税额缺失时，如果不同栏位分别读到相同的不含税金额和价税合计，可以补读合计，税额仍为 `None`。不会根据另外两个数倒算第三项。

采用补读值会提示 `vat_amount_recovery`。无法交叉核对时可能提示 `vat_amount_conflict`，原本就与小计不符的合计可能留空。运行失败时提示 `vat_amount_unavailable` 并保留原 OCR 结果。不同裁框可能同时误读，请检查 `invoice.sources` 中的原文与位置，尤其是红字和低清票。

#### 训练金额模型

在仓库根目录安装 `python -m pip install -e ".[train,vision]"`。准备仅含本地裁图的 JSON 数组，`row` 是原发票的稳定标识，同一票的所有裁图必须同组。将文件路径写成相对清单的路径或绝对路径。`visible` 保存实际可见的符号和数字。星号、空白、多个金额挤在同一行的框不应标成金额零。

```json
[
  {"row": 1, "split": "train", "file": "train/net.png", "value": "123.45", "visible": "¥123.45"},
  {"row": 2, "split": "val", "file": "val/tax.png", "value": "-3.21", "visible": "¥-3.21"}
]
```

将示例字体换成本地可用、覆盖数字和人民币符号的字体。可以重复添加 `--font`。以下示例先用合成样本预训练，再混入真实金额图，最后增强小字与表格线。各阶段使用新的输出目录。

```bash
python -m training.train_amount --manifest ./crops/manifest.json \
  --font ./fonts/regular.ttf --real-fraction 0 --output ./models/pretrain
python -m training.train_amount --manifest ./crops/manifest.json \
  --font ./fonts/regular.ttf --init ./models/pretrain/best.pt \
  --paper --steps 6500 --real-fraction .14 --lr .00075 --output ./models/print
python -m training.train_amount --manifest ./crops/manifest.json \
  --font ./fonts/regular.ttf --init ./models/print/best.pt \
  --paper --tiny --steps 5000 --real-fraction .10 --lr .00032 --seed 60612 \
  --output ./models/amount
```

训练红字和印章遮挡样本时，可在最后一条命令中加上 `--negative-probability .35 --stamp-probability .27`。两个参数均在 0 到 1 之间。

- `--negative-probability` 默认为 0.17，控制合成金额出现负号的概率。真实裁图的正负号以票面标注为准。
- `--stamp-probability` 默认为 0。前 350 个训练批次结束后，按指定概率在真实和合成训练裁图上叠加半透明弧线及墨迹，模拟局部遮挡。

这两个参数不会改变验证裁图和合成验证样本的生成规则。对比实验时固定 `--seed`、数据划分和字体。独立整票测试应另留真实模糊、盖章和红字票，分别检查漏读、错读和负号丢失。

脚本使用真实验证集上的数字和符号结果选取检查点，导出并比对 PyTorch 和 ONNX 输出。打包时在下方命令添加 `--amount-model-dir ./models/amount`，可通过 `ReaderConfig.from_bundle` 自动启用复读。

## 打包便携模型

准备好字段模型目录、OCR 文件、模型说明及上游许可后：

```bash
python tools/build_model_bundle.py \
  --model-dir ./models/vat \
  --ocr-dir ./models/ocr \
  --ocr-license-dir ./models/ocr-licenses \
  --model-card ./models/MODEL_CARD.md \
  --output ./model-release
```

`ocr-license-dir` 包含 `LICENSE` 和 `MODEL_LICENSES.md`。工具将运行文件、模型说明、许可和 SHA-256 清单打包为 ZIP；不包含训练数据和检查点。当前打包工具用于增值税专用模型。

使用者解压后加载包含 `bundle.json` 的目录：

```python
from cninvoice import ReaderConfig

reader = ReaderConfig.from_bundle("./models/vat-bundle").create_reader()
invoice = reader.read("invoice.png")
```

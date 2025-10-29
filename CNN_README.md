# Trochoidal Laser Pattern Recognition - CNN模型系統

這個專案實作了一個使用深度卷積神經網路(CNN)來辨識Trochoidal Laser（螺旋雷射）圖案的系統，專門用於OAM（Orbital Angular Momentum，軌道角動量）模式分類。

## 目錄
- [功能特色](#功能特色)
- [系統需求](#系統需求)
- [安裝](#安裝)
- [快速開始](#快速開始)
- [模型架構](#模型架構)
- [訓練模型](#訓練模型)
- [模型推論](#模型推論)
- [資料集格式](#資料集格式)
- [進階使用](#進階使用)
- [常見問題](#常見問題)

## 功能特色

- **三種CNN架構**：
  - Custom CNN：自定義5層卷積架構，專為螺旋模式設計
  - ResNet Transfer Learning：使用預訓練ResNet50進行遷移學習
  - Lightweight CNN：輕量化架構，適合快速實驗

- **完整訓練流程**：
  - 自動資料分割（訓練/驗證/測試）
  - 資料增強（旋轉、平移、縮放等）
  - 學習率自動調整
  - 早停機制防止過擬合
  - TensorBoard視覺化

- **靈活的推論系統**：
  - 單張圖片預測
  - 批次圖片預測
  - Top-K預測結果
  - 視覺化預測結果

## 系統需求

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Matplotlib
- Pillow
- scikit-learn
- seaborn

## 安裝

1. 克隆此專案：
```bash
git clone <repository-url>
cd OAM-Orbital-Angular-Momentum-Data-Generation-and-model-training
```

2. 安裝依賴套件：
```bash
pip install tensorflow numpy matplotlib pillow scikit-learn seaborn
```

或使用requirements.txt（如果有的話）：
```bash
pip install -r requirements.txt
```

## 快速開始

### 1. 生成資料集

首先，使用資料集生成腳本建立OAM圖像：

```python
import numpy as np
import os
import matplotlib.pyplot as plt

# 使用現有的 oam_dataset.py 生成資料
python oam_dataset.py
```

或者修改參數自訂生成：
```python
from oam_dataset import generate_oam_image

# 生成單張圖像
img = generate_oam_image(l=2, img_size=256, noise_level=0.1)
plt.imshow(img, cmap='gray')
plt.show()
```

### 2. 訓練模型

使用預設參數訓練Custom CNN：

```bash
python train_trochoidal_cnn.py \
    --data_dir /path/to/oam_dataset \
    --model_type custom \
    --epochs 50 \
    --batch_size 32 \
    --output_dir ./models
```

### 3. 進行預測

對單張圖片進行預測：

```bash
python predict_trochoidal_cnn.py \
    --model_path ./models/custom_trochoidal_cnn_best.h5 \
    --image_path /path/to/test_image.png \
    --visualize
```

## 模型架構

### Custom CNN架構

這是專為螺旋雷射模式設計的自定義CNN架構：

```
Input (224×224×3)
    ↓
[Block 1] Conv2D(32) → BN → Conv2D(32) → BN → MaxPool → Dropout(0.25)
    ↓
[Block 2] Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)
    ↓
[Block 3] Conv2D(128) → BN → Conv2D(128) → BN → MaxPool → Dropout(0.3)
    ↓
[Block 4] Conv2D(256) → BN → Conv2D(256) → BN → MaxPool → Dropout(0.3)
    ↓
[Block 5] Conv2D(512) → BN → Conv2D(512) → BN → GlobalAvgPool → Dropout(0.5)
    ↓
Dense(256) → BN → Dropout(0.5) → Dense(128) → BN → Dropout(0.3)
    ↓
Dense(10, softmax)
    ↓
Output (10 classes)
```

**特點**：
- 使用Batch Normalization加速訓練並穩定學習
- 多層Dropout防止過擬合
- GlobalAveragePooling減少參數量
- 深層架構能學習複雜的螺旋模式

### ResNet Transfer Learning

使用預訓練的ResNet50作為特徵提取器：
- ImageNet預訓練權重
- 冻結base model進行初始訓練
- 自定義分類頭適應OAM任務

### Lightweight CNN

輕量化版本，適合快速實驗：
- 4個卷積block
- 較少的filters
- 更快的訓練速度
- 適合資源受限環境

## 訓練模型

### 基本訓練

```bash
python train_trochoidal_cnn.py \
    --data_dir /path/to/oam_dataset \
    --model_type custom \
    --epochs 50
```

### 進階參數設定

```bash
python train_trochoidal_cnn.py \
    --data_dir /path/to/oam_dataset \
    --model_type resnet \
    --input_size 224 \
    --batch_size 16 \
    --learning_rate 0.0001 \
    --epochs 100 \
    --output_dir ./my_models \
    --validation_split 0.15 \
    --test_split 0.15
```

### 訓練參數說明

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--data_dir` | 資料集目錄路徑（必須包含mode_*子目錄） | 必填 |
| `--model_type` | 模型類型（custom/resnet/lightweight） | custom |
| `--input_size` | 輸入圖片尺寸 | 224 |
| `--batch_size` | 批次大小 | 32 |
| `--learning_rate` | 初始學習率 | 0.001 |
| `--epochs` | 訓練輪數 | 50 |
| `--output_dir` | 模型輸出目錄 | ./models |
| `--validation_split` | 驗證集比例 | 0.15 |
| `--test_split` | 測試集比例 | 0.15 |

### 訓練輸出

訓練完成後，會在output_dir產生以下檔案：

```
models/
├── custom_trochoidal_cnn_20240115_123456_best.h5      # 最佳模型
├── custom_trochoidal_cnn_20240115_123456_final.h5     # 最終模型
├── custom_trochoidal_cnn_20240115_123456_training.csv # 訓練記錄
├── custom_trochoidal_cnn_20240115_123456_metrics.json # 評估指標
├── custom_trochoidal_cnn_20240115_123456_training_history.png  # 訓練曲線
├── custom_trochoidal_cnn_20240115_123456_confusion_matrix.png  # 混淆矩陣
└── logs/                                               # TensorBoard日誌
```

### 監控訓練過程

使用TensorBoard監控訓練：

```bash
tensorboard --logdir ./models/logs
```

然後在瀏覽器開啟：http://localhost:6006

## 模型推論

### 單張圖片預測

```bash
python predict_trochoidal_cnn.py \
    --model_path ./models/custom_trochoidal_cnn_best.h5 \
    --image_path /path/to/test_image.png \
    --top_k 3 \
    --visualize
```

輸出範例：
```
============================================================
Prediction Results:
============================================================
Predicted Class: mode_2
Confidence: 98.45%

Top 3 Predictions:
  1. mode_2: 98.45%
  2. mode_3: 1.23%
  3. mode_1: 0.18%
============================================================
```

### 批次預測

```bash
python predict_trochoidal_cnn.py \
    --model_path ./models/custom_trochoidal_cnn_best.h5 \
    --image_dir /path/to/test_images/ \
    --output_json results.json
```

### 帶視覺化的預測

```bash
python predict_trochoidal_cnn.py \
    --model_path ./models/model.h5 \
    --image_path test.png \
    --visualize \
    --output_viz prediction_result.png
```

這會產生兩張圖：
- `prediction_result.png`：預測結果視覺化
- `prediction_result_probs.png`：所有類別的機率分布

### Python API使用

```python
from predict_trochoidal_cnn import TrochoidalCNNPredictor

# 建立預測器
predictor = TrochoidalCNNPredictor(
    model_path='./models/model.h5',
    input_size=224
)

# 預測單張圖片
result = predictor.predict_single('test_image.png', top_k=3)
print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")

# 視覺化結果
predictor.visualize_prediction('test_image.png', result, save_path='result.png')
```

## 資料集格式

資料集應該按以下結構組織：

```
oam_dataset/
├── mode_-5/
│   ├── oam_mode_-5_img_0.png
│   ├── oam_mode_-5_img_1.png
│   └── ...
├── mode_-4/
│   ├── oam_mode_-4_img_0.png
│   └── ...
├── mode_-3/
├── mode_-2/
├── mode_-1/
├── mode_0/
├── mode_1/
├── mode_2/
├── mode_3/
└── mode_4/
    └── ...
```

每個mode目錄代表一個OAM模式類別，目錄內包含該類別的所有圖片。

## 進階使用

### 在Python中使用模型

```python
from trochoidal_cnn_model import create_trochoidal_cnn

# 建立並編譯模型
model = create_trochoidal_cnn(
    model_type='custom',
    input_shape=(224, 224, 3),
    num_classes=10,
    learning_rate=0.001
)

# 查看模型架構
model.summary()

# 訓練模型
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=50,
    callbacks=[...]
)

# 儲存模型
model.save('my_model.h5')
```

### 使用OOP接口

```python
from trochoidal_cnn_model import TrochoidalCNN

# 建立模型物件
cnn = TrochoidalCNN(input_shape=(224, 224, 3), num_classes=10)

# 選擇架構
cnn.build_custom_cnn()  # 或 build_resnet_transfer() 或 build_lightweight_cnn()

# 編譯
cnn.compile_model(learning_rate=0.001, optimizer='adam')

# 取得模型
model = cnn.get_model()
```

### 自訂訓練流程

```python
from train_trochoidal_cnn import TrochoidalCNNTrainer

# 建立訓練器
trainer = TrochoidalCNNTrainer(
    data_dir='/path/to/dataset',
    model_type='custom',
    batch_size=32,
    learning_rate=0.001,
    epochs=50,
    output_dir='./models'
)

# 準備資料
trainer.prepare_data(validation_split=0.15, test_split=0.15)

# 建立模型
trainer.build_model()

# 訓練
model_name = trainer.train()

# 評估
trainer.evaluate(model_name)

# 繪製訓練歷史
trainer.plot_training_history(model_name)
```

### Fine-tuning ResNet模型

對於ResNet遷移學習，可以在初始訓練後解凍並fine-tune：

```python
from tensorflow.keras.models import load_model

# 載入初始訓練的模型
model = load_model('resnet_model_initial.h5')

# 解凍ResNet的最後幾層
for layer in model.layers[0].layers[-30:]:
    layer.trainable = True

# 用更小的學習率重新編譯
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 繼續訓練
model.fit(train_data, validation_data=val_data, epochs=20)
```

## 常見問題

### Q1: 訓練時出現記憶體不足錯誤

**A:** 嘗試以下方法：
- 減少batch_size（例如從32降到16或8）
- 使用lightweight模型
- 減少input_size（例如從224降到128）

```bash
python train_trochoidal_cnn.py \
    --data_dir /path/to/data \
    --model_type lightweight \
    --batch_size 16 \
    --input_size 128
```

### Q2: 模型準確率不高

**A:** 可以嘗試：
1. 增加訓練輪數
2. 調整學習率
3. 增加資料增強
4. 使用更深的模型（custom或resnet）
5. 確保資料集質量和平衡性

### Q3: 訓練速度太慢

**A:**
- 使用GPU加速（確保安裝tensorflow-gpu）
- 使用lightweight模型
- 增加batch_size（在記憶體允許的情況下）
- 減少input_size

### Q4: 如何處理灰階圖像？

**A:** 預測腳本會自動將灰階圖像轉換為RGB格式。如果訓練資料都是灰階，可以修改input_shape為(224, 224, 1)並調整模型代碼。

### Q5: 可以在Google Colab上訓練嗎？

**A:** 可以！上傳腳本到Colab，然後：

```python
# 在Colab中
!pip install tensorflow matplotlib seaborn scikit-learn

# 從Google Drive掛載資料
from google.colab import drive
drive.mount('/content/drive')

# 訓練
!python train_trochoidal_cnn.py \
    --data_dir /content/drive/MyDrive/oam_dataset \
    --model_type custom \
    --epochs 50 \
    --output_dir /content/drive/MyDrive/models
```

### Q6: 如何選擇最佳模型？

**A:**
- **Custom CNN**：平衡性能和速度，適合大多數情況
- **ResNet Transfer**：需要最高準確率，有足夠訓練時間
- **Lightweight CNN**：快速實驗、資源受限環境

### Q7: 預測結果信心度很低怎麼辦？

**A:**
- 檢查輸入圖像質量
- 確認圖像預處理與訓練時一致
- 檢查模型是否在相似資料上訓練
- 考慮重新訓練或增加訓練資料

## 技術細節

### 資料增強策略

訓練時使用的資料增強：
- 旋轉：±30度
- 寬度/高度平移：±20%
- 剪切變換：20%
- 縮放：±20%
- 水平翻轉
- 垂直翻轉

這些增強有助於模型學習旋轉不變性，這對螺旋模式識別很重要。

### 評估指標

模型訓練和評估使用以下指標：
- **Accuracy**：整體準確率
- **Precision**：精確率（減少假陽性）
- **Recall**：召回率（減少假陰性）
- **F1 Score**：Precision和Recall的調和平均

### 優化器和學習率策略

- 預設優化器：Adam
- 初始學習率：0.001
- 學習率衰減：ReduceLROnPlateau（當驗證損失plateau時降低50%）
- 最小學習率：1e-7

## 參考資料

- [TensorFlow官方文件](https://www.tensorflow.org/)
- [Keras CNN指南](https://keras.io/guides/)
- OAM (Orbital Angular Momentum) 相關物理文獻

## 授權

請參考主專案的授權條款。

## 聯絡方式

如有問題或建議，請提交Issue到GitHub repository。

---

**版本**: 1.0.0
**最後更新**: 2024-01-15

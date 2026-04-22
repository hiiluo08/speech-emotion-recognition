# Audio Sentiment Analysis On RAVDESS

Đồ án môn học **Speech Emotion Recognition (SER)** — nhận diện cảm xúc từ giọng nói trên bộ dữ liệu **RAVDESS**.

Pipeline: tiền xử lý audio → trích xuất 1058 đặc trưng → huấn luyện 3 mô hình → ensemble.

| Mô hình | Vai trò |
|---------|---------|
| SVM (RBF + PCA) | Classifier trên không gian giảm chiều |
| XGBoost (GPU) | Gradient boosting, train bằng CUDA |
| Logistic Regression | Baseline tuyến tính |
| Weighted Soft Voting | Ensemble kết hợp cả 3 theo accuracy weight |

**Môn học:** CO3117 — Machine Learning | **Học kỳ:** HK252

## Thành viên nhóm

| MSSV | Họ tên |
|------|--------|
| 2311997 | Nguyễn Huy Lượng |
| 2311805 | Trần Huỳnh Hạ Lam |
| 2310250 | Nguyễn Võ Thiên Bảo |

## Cấu trúc thư mục

```text
2311997-2311805-2310250/
├── README.md
├── requirements.txt
├── Dockerfile
├── audio-sentiment-analysis.ipynb         # Notebook gốc (monolithic, để đối chiếu)
├── src/                                   # Python modules
│   ├── config.py                          # Constants, paths, random seed
│   ├── data_loading.py                    # Parse filename, load dataset
│   ├── preprocessing.py                   # Trim, normalize, augmentation
│   ├── feature_extraction.py              # 1058-dim feature extraction
│   ├── models.py                          # AugmentedLOGO, pipelines, training
│   └── evaluation.py                      # Confusion matrix, ensemble, metrics
├── notebooks/                             # Notebooks chia nhỏ, import từ src/
│   ├── 01_eda.ipynb                       # EDA
│   ├── 02_feature_extraction.ipynb        # Trích xuất features
│   └── 03_training_and_evaluation.ipynb   # Tuning, training, evaluation
├── data/Audio_Speech_Actors_01-24/        # RAVDESS audio
├── features/                              # Pre-extracted features (.npy)
├── models/                                # Saved trained models (.pkl)
├── figures/                               # Exported plots
├── report/report.md                       # LaTeX report
└── slides/                                # Slide thuyết trình
```

## Yêu cầu môi trường

- Python 3.10+ (khuyến nghị 3.12)
- NVIDIA GPU + CUDA drivers (cho XGBoost GPU)
- RAM ≥ 8 GB

> Nếu không có GPU NVIDIA, sửa `device='cuda'` → `device='cpu'` trong `src/models.py` và notebook `03_training_and_evaluation.ipynb`.

## Hướng dẫn chạy

### 1. Cài thư viện

```bash
pip install -r requirements.txt
```

### 2. Chuẩn bị dữ liệu

Tải dataset từ Google Drive (xem link trong [`data/README-data.md`](data/README-data.md)), giải nén và đặt vào `data/` sao cho có cấu trúc:

```text
data/Audio_Speech_Actors_01-24/
    Actor_01/
    Actor_02/
    ...
    Actor_24/
```

### 3. Chạy notebooks

Khởi động Jupyter rồi chạy **lần lượt** các notebook trong `notebooks/`:

```bash
jupyter notebook
```

| Bước | Notebook | Mô tả | Thời gian ước lượng |
|------|----------|-------|---------------------|
| 1 | `01_eda.ipynb` | Khám phá dữ liệu, trực quan hóa | ~5 phút |
| 2 | `02_feature_extraction.ipynb` | Trích xuất features gốc + augmented | ~30–60 phút |
| 3 | `03_training_and_evaluation.ipynb` | Tuning, training, ensemble, so sánh | ~2–4 giờ (GPU) |

> Nếu `features/` đã có sẵn dữ liệu, có thể bỏ qua bước 1 và 2 và chạy thẳng bước 3.

## Ghi chú
- Trained models được lưu tự động vào `models/` sau khi chạy xong bước 3.

# Pre-extracted Features

Thư mục này chứa các file đặc trưng đã được trích xuất sẵn từ dataset RAVDESS, giúp **bỏ qua bước feature extraction** (~30–60 phút) và chạy thẳng notebook training.

## Tải features

Tải toàn bộ thư mục features từ Google Drive:

[**Download features (Google Drive)**](https://drive.google.com/drive/folders/1995NV1gvLsnMP-v6MkD9tipixEbAo61b?usp=sharing)

Sau khi tải, đặt tất cả các file vào thư mục `features/` sao cho có cấu trúc:

```text
features/
├── X.npy              # Feature matrix gốc (1440, 1058)
├── y.npy              # Labels gốc (1440,) — giá trị 1–8
├── groups.npy         # Actor IDs gốc (1440,) — giá trị 1–24
├── X_aug.npy          # Feature matrix augmented (4320, 1058)
├── y_aug.npy          # Labels augmented (4320,) — giá trị 1–8
├── groups_aug.npy     # Actor IDs augmented (4320,) — giá trị 1–24
└── metadata.csv       # Metadata của từng file audio
```

## Mô tả các file

| File | Shape | Mô tả |
|------|-------|-------|
| `X.npy` | (1440, 1058) | 1058 features cho 1440 mẫu audio gốc |
| `y.npy` | (1440,) | Nhãn cảm xúc (1=neutral, 2=calm, ..., 8=surprised) |
| `groups.npy` | (1440,) | Actor ID, dùng cho Leave-One-Group-Out CV |
| `X_aug.npy` | (4320, 1058) | Features từ data augmentation (3× mỗi mẫu gốc) |
| `y_aug.npy` | (4320,) | Labels cho augmented data |
| `groups_aug.npy` | (4320,) | Actor IDs cho augmented data |
| `metadata.csv` | 1440 rows | file_path, emotion, actor, gender, ... |

## Cách sử dụng

Khi đã có đủ các file trên trong `features/`, mở và chạy thẳng:

```
notebooks/03_training_and_evaluation.ipynb
```

Không cần tải dataset audio gốc, không cần chạy `01_eda.ipynb` hay `02_feature_extraction.ipynb`.

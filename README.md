---
title: Vietnamese Receipt OCR
emoji: 🧾
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# OCR Hóa đơn Tiếng Việt End-to-End (Bản Release — `accuracy` mode)

Ứng dụng Web Demo & REST API nhận dạng hóa đơn tiếng Việt End-to-End đóng gói độc lập trong **1 dịch vụ FastAPI duy nhất** (100% ONNXRuntime, không phụ thuộc PyTorch hay CDN ngoài):

- **Text Detection (`accuracy` — cố định mặc định):** `PP-OCRv6_det_medium.onnx` (62.1 MB), `limit_type="max"`, `limit_side_len=1280`, `thresh=0.45`, `box_thresh=0.50`, `unclip_ratio=1.40`, `use_dilation=False`.
  - Kết quả kiểm chứng mù trên tập `holdout=120` (694 GT, MC-OCR 2021): `R@0.50=0.9193`, `mIoU=0.7913`, `matched_cer=0.1149`, `e2e_gt_cer=0.1333`, `diac_cer=0.0042`, giảm 50% chồng lấn và 40% dính đường `-----` so với bản `PP-OCRv5_SERVER @ 1920`, nhanh hơn 30% (mean) / 37% (p95).
- **Xử lý hình học & khung bảng:** Tự động xoay `0°/90°/180°/270°`, khử nghiêng tinh (`deskew`), tẩy khung bảng kẻ ô cấp toàn trang (`Global Table-Grid Clean`), tách cột dọc & tách hộp dính nhiều dòng (`CRNN-Verified Line Split`), `Text-Guided ROI Re-detect`.
- **Text Recognition & Hậu xử lý:** `CRNN v2 ONNX` (`crnn_v2.onnx`, 50.0 MB) + `CTC Prefix Beam Search` + mô hình ngôn ngữ tiếng Việt (`vi_lm.json.gz`) + trích xuất hóa đơn có cấu trúc & kiểm tra đối chiếu tổng tiền (`kie_extractor.py`).
- **Giao diện Web offline:** Zoom/Pan mượt, đồng bộ 2 chiều giữa khung chữ và dòng văn bản, chỉnh sửa trực tiếp, xuất `.TXT` / `.CSV` / `.JSON`.

---

## Cấu trúc thư mục

```text
vietnamese-receipt-ocr-web/
├── app.py                   # FastAPI server (/, /api/health, /api/ocr, /api/samples, /api/kie)
├── ocr_engine.py            # Pipeline OCR v2 (khóa cố định mode=accuracy / PP-OCRv6_MEDIUM)
├── kie_extractor.py         # Trích xuất KIE & kiểm tra cộng tiền hóa đơn
├── vi_lm.py                 # Bộ giải mã & rescore mô hình ngôn ngữ tiếng Việt
├── models/
│   ├── PP-OCRv6_det_medium.onnx   # 62.1 MB (Git LFS)
│   ├── crnn_v2.onnx               # 50.0 MB (Git LFS)
│   ├── crnn_v2_meta.json
│   └── vi_lm.json.gz
├── static/                  # HTML / CSS / JS offline
├── samples/                 # 15 hóa đơn mẫu cho giao diện demo
├── requirements.txt
├── Dockerfile               # Sẵn sàng deploy Hugging Face Spaces / Render / Railway / Cloud Run
├── .dockerignore
├── .gitignore
├── .gitattributes           # Cấu hình Git LFS cho *.onnx
├── run_local.bat            # Chạy nhanh 1 click trên Windows
└── README.md
```

---

## 1. Chạy local trên Windows

Double-click `run_local.bat` (hoặc chạy trong PowerShell tại thư mục này):

```powershell
.\run_local.bat
```

Sau đó mở trình duyệt tại:
- **Giao diện Web:** http://localhost:7860 (hoặc http://127.0.0.1:7860 — **không** mở `http://0.0.0.0:7860` trên Chrome Windows)
- **Tài liệu API:** http://localhost:7860/docs
- **Health Check:** http://localhost:7860/api/health

---

## 2. Push lên GitHub (bắt buộc bật Git LFS cho file `.onnx`)

```bash
cd vietnamese-receipt-ocr-web
git init
git lfs install
git add .
git commit -m "Release Vietnamese Receipt OCR Web (PP-OCRv6_MEDIUM accuracy mode)"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO>.git
git push -u origin main
```

---

## 3. Deploy Web bằng Docker (Hugging Face Spaces / Render / Railway / VPS)

```bash
docker build -t vietnamese-receipt-ocr-web .
docker run -d -p 7860:7860 --name receipt-ocr vietnamese-receipt-ocr-web
```

- **Hugging Face Spaces (Docker SDK):** Tạo Space chọn **Docker** → đẩy nội dung thư mục này lên Space repo (đảm bảo đã chạy `git lfs install`). Space mặc định đọc cổng `7860`. *(Thêm YAML frontmatter `title`, `sdk: docker`, `app_port: 7860` ở đầu `README.md` nếu đẩy thẳng lên HF Spaces.)*
- **Render / Railway / Cloud Run:** Chọn deploy từ Dockerfile, biến môi trường `PORT` được tự động nhận qua `CMD`.

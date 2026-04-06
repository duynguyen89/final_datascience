# 🏙️ HCMC Smart Property AI - Hệ thống Chẩn Đoán & Định Giá Bất Động Sản

Dự án Xây dựng mô hình Machine Learning dự đoán giá trị thị trường và phát hiện giá nhà bất thường tại TP.HCM (Quận Bình Thạnh, Gò Vấp, Phú Nhuận).

**👨‍💻 Nhóm tác giả (Nhóm 3) - GUI - Project 1**
* **Ngô Thị Phương Yến** 
* **Nguyễn Huỳnh Duy** 

---

## 🎯 Tính Năng Cốt Lõi

Hệ thống được thiết kế dưới dạng Web-App (**Streamlit**) tích hợp mô hình học máy **XGBoost Regressor** với hiệu năng siêu tốc:

### 1. 💰 Dự đoán giá nhà (Valuation Model)
* **Dự đoán đơn lẻ**: Cho phép người dùng nhập tay các thông số (Diện tích, Chiều ngang, Số tầng, Số phòng ngủ, Loại hình, Quận) để xuất ra giá trị thị trường sát nhất.
* **Quét dự đoán hàng loạt**: Hỗ trợ Upload file cấu trúc CSV hàng ngàn dòng (Batch Prediction) và xử lý tính toán giá trị đồng bộ hoàn toàn bằng cơ chế Vectorized, siêu tốc tính xong hàng vạn dòng chỉ trong 1 giây.

### 2. 🔍 Phát hiện bất thường (Anomaly Detection)
* **Kiểm tra 1 căn nhà**: Nạp thông tin nhà và Giá đang rao bán. Hệ thống tiến hành so sánh biên độ chênh lệch với mô hình dự đoán. Nếu độ lệch nằm ngoài ngưỡng an toàn (-25% đến +30%), hệ thống sẽ "cắm cờ" phân loại là: `🚩 GIÁ CAO` hoặc `💎 GIÁ HỜI` (hoặc có rủi ro pháp lý/tranh chấp).
* **Truy quét bất thường hàng loạt**: Upload file CSV phân tích tự động toàn bộ danh sách bất động sản với tốc độ cao. Chức năng tự động ánh xạ cấu trúc (Auto-mapping: `gia_ban` -> `gia_rao_ban`) giúp trải nghiệm thân thiện và mượt mà.

---

## 📂 Kiến Trúc Dự Án (MVC Pattern)

Dự án được chuẩn hóa theo mô hình Model - View - Controller giúp source code trong sạch và dễ dàng bảo trì:

```text
GUI/
│
├── frontend/
│   └── app.py                      # Code giao diện Web App bằng Streamlit
│
├── backend/
│   └── *.py                        # Mã nguồn xử lý dữ liệu logic backend
│
├── models/                         
│   ├── *.pkl                       # Các file mô hình học máy đã đóng gói
│
├── Data/                           # Thư mục chứa các file dữ liệu .csv gốc
├── Cleaned_data/                   # Thư m ục chứa các file dữ liệu .csv đã làm sạch
├── Sample_data/                    # Thư mục chứa các file dữ liệu .csv mẫu
│
├── images/                         # Nơi lưu ảnh cho frontend
│   └── *.png
│
└── README.md                       # Tài liệu hướng dẫn
```

---

## 🚀 Hướng Dẫn Cài Đặt và Khởi Chạy

### 1. Cài đặt thư viện yêu cầu
Dự án được xây dựng trên môi trường Python. Hãy đảm bảo cài đặt các thư viện lõi phục vụ Frontend và Machine Learning:
```bash
pip install streamlit pandas numpy xgboost scikit-learn joblib scipy pillow
```

### 2. Khởi chạy trên máy local
Mở Terminal / Command Prompt tại thư mục Root của dự án (hoặc thư mục `frontend`) và chạy lệnh sau để khởi động App lên cổng Localhost `8501`/`8503`:

```bash
streamlit run frontend/app.py
```

### 3. Khởi chạy trên Streamlit Cloud
Link truy cập: https://group3-project1-final.streamlit.app/

### 4. Tải file mẫu trải nghiệm
Sau khi website khởi chạy, bạn duyệt qua mục **Trang chủ** và tải xuống **File Mẫu (CSV)** tương ứng để thực hiện kéo-thả thử tính năng *Dự báo & Quét bất thường hàng loạt*.

---

🏆 *Chúc các bạn có trải nghiệm và đánh giá tốt ! Xin cảm ơn !*

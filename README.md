# Text Summarization App
Ứng dụng tóm tắt văn bản sử dụng mô hình học sâu.

## Hướng dẫn sử dụng
### 1. Chạy backend trên Google Colab
- Tải mô hình (`encoder_model.h5`, `decoder_model.h5`, `tokenizer.pkl`) vào thư mục `backend/models/`.
- Chạy `backend/app.py` để khởi động API.

### 2. Chạy frontend trên máy tính (VS Code)
- Chạy `pip install -r requirements.txt`
- Chạy `python frontend/app.py` để mở giao diện người dùng.

### 3. Kết nối API
- Cập nhật `API_URL` trong `frontend/app.py` bằng URL của ngrok từ Colab.

# Sentiment Analysis Classification

## Giới thiệu

Sentiment Analysis Classification là một ứng dụng web phân tích cảm xúc bình luận đánh giá sản phẩm, được xây dựng bằng Streamlit. Ứng dụng sử dụng các kỹ thuật machine learning tiên tiến để phân tích và phân loại cảm xúc từ dữ liệu văn bản, hỗ trợ doanh nghiệp hiểu rõ hơn về ý kiến khách hàng.

## Tính năng chính

- **Phân tích cảm xúc đa mô hình**: Kết hợp Rule-based, SVM và Naive Bayes để đảm bảo độ chính xác cao
- **Phát hiện spam tự động**: Lọc bỏ các bình luận không liên quan
- **Gợi ý phản hồi thông minh**: Tạo phản hồi phù hợp dựa trên cảm xúc phân tích
- **Quản lý sản phẩm**: Theo dõi và phân tích nhiều sản phẩm khác nhau
- **Trực quan hóa dữ liệu**: Biểu đồ và thống kê chi tiết về cảm xúc
- **Lịch sử phân tích**: Lưu trữ và quản lý kết quả phân tích qua thời gian

## Các mô hình phân tích cảm xúc

### 1. Rule-based Model
- Sử dụng từ điển cảm xúc tích cực, tiêu cực và trung lập
- Phân tích dựa trên từ khóa và quy tắc ngôn ngữ
- Ưu điểm: Nhanh, không cần huấn luyện, dễ giải thích

### 2. Support Vector Machine (SVM)
- Mô hình học máy có giám sát với TF-IDF vectorization
- Tối ưu hóa cho phân loại văn bản
- Ưu điểm: Độ chính xác cao, hiệu quả với dữ liệu nhỏ

### 3. Naive Bayes
- Phân loại xác suất dựa trên định lý Bayes
- Đặc biệt hiệu quả với dữ liệu văn bản
- Ưu điểm: Tốc độ nhanh, yêu cầu ít tài nguyên

## Cài đặt

### Yêu cầu hệ thống
- Python 3.7+
- pip (trình quản lý gói Python)

### Cài đặt dependencies
```bash
pip install streamlit pandas scikit-learn matplotlib seaborn undetected-chromedriver beautifulsoup4 requests
```

### Chạy ứng dụng
```bash
streamlit run main.py
```

Ứng dụng sẽ khởi động và chạy trên `http://localhost:8501`

## Sử dụng

1. Mở trình duyệt và truy cập `http://localhost:8501`
2. Upload file dữ liệu bình luận (định dạng CSV)
3. Chọn mô hình phân tích cảm xúc mong muốn
4. Xem kết quả phân tích và biểu đồ trực quan
5. Xuất báo cáo hoặc lưu lịch sử phân tích

## Repository

[https://github.com/NgocHuy1125/SentimentAnalysisClassification](https://github.com/NgocHuy1125/SentimentAnalysisClassification)
# Sentiment Analysis Classification

## Mô tả dự án

Dự án này là một ứng dụng web phân tích cảm xúc bình luận đánh giá sản phẩm sử dụng Streamlit. Ứng dụng kết hợp nhiều kỹ thuật machine learning để phân tích cảm xúc, phát hiện spam, và gợi ý phản hồi cho các bình luận.

## Tính năng chính

- **Phân tích cảm xúc**: Sử dụng các mô hình Rule-based, SVM, và Naive Bayes
- **Phát hiện spam**: Tự động lọc các bình luận không liên quan
- **Gợi ý phản hồi**: Tạo phản hồi phù hợp dựa trên cảm xúc của bình luận
- **Quản lý sản phẩm**: Theo dõi và phân tích nhiều sản phẩm khác nhau
- **Trực quan hóa dữ liệu**: Biểu đồ và thống kê chi tiết
- **Lịch sử phân tích**: Lưu trữ và quản lý kết quả phân tích

## Cài đặt

1. Clone repository:
```bash
git clone https://github.com/NgocHuy1125/SentimentAnalysisClassification.git
cd SentimentAnalysisClassification
```

2. Cài đặt dependencies:
```bash
pip install streamlit pandas scikit-learn matplotlib seaborn undetected-chromedriver bs4 requests
```

## Sử dụng

Chạy ứng dụng:
```bash
streamlit run main.py
```

Ứng dụng sẽ chạy trên `http://localhost:8501`

## Cấu trúc dự án

```
SentimentAnalysisClassification/
├── main.py                    # File chính của ứng dụng Streamlit
├── README.md                  # Tài liệu dự án
├── comments/                  # Thư mục chứa dữ liệu bình luận
│   ├── managed_products.json  # Danh sách sản phẩm được quản lý
│   ├── analysis_history.json  # Lịch sử phân tích
│   └── *.csv                  # Files dữ liệu bình luận
├── modules/                   # Các module chức năng
│   ├── __init__.py
│   ├── text_processor.py      # Xử lý văn bản
│   ├── sentiment_analyzer.py  # Phân tích cảm xúc
│   ├── response_generator.py  # Tạo phản hồi
│   ├── file_utils.py          # Tiện ích file
│   ├── spam_detector.py       # Phát hiện spam
│   ├── model_handler.py       # Quản lý mô hình ML
│   └── web_crawler.py         # Crawl dữ liệu web
├── sentiments/                # Dữ liệu cảm xúc
│   ├── sentiments.json
│   ├── positive.txt
│   ├── negative.txt
│   └── neutral.txt
└── generate_safe_filename/    # Tiện ích tạo tên file an toàn
    └── model_handler.py
```

## Các mô hình phân tích cảm xúc

### 1. Rule-based
- Sử dụng từ điển cảm xúc tích cực, tiêu cực, trung lập
- Phân tích dựa trên từ khóa và quy tắc

### 2. SVM (Support Vector Machine)
- Mô hình học máy có giám sát
- Sử dụng TF-IDF vectorization

### 3. Naive Bayes
- Phân loại xác suất
- Hiệu quả với dữ liệu văn bản

## Phát hiện spam

- Sử dụng TF-IDF và mô hình phân loại
- Lọc bình luận không liên quan hoặc spam

## Gợi ý phản hồi

- Tạo phản hồi tự động dựa trên cảm xúc
- Phù hợp với ngữ cảnh sản phẩm

## Yêu cầu hệ thống

- Python 3.7+
- Các thư viện: streamlit, pandas, scikit-learn, matplotlib, seaborn, bs4, requests, undetected-chromedriver

## Đóng góp

1. Fork dự án
2. Tạo branch mới (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Tạo Pull Request

## Giấy phép

Dự án này sử dụng giấy phép MIT. Xem file `LICENSE` để biết thêm chi tiết.

## Liên hệ

NgocHuy1125 - [GitHub](https://github.com/NgocHuy1125)

Link dự án: [https://github.com/NgocHuy1125/SentimentAnalysisClassification](https://github.com/NgocHuy1125/SentimentAnalysisClassification)
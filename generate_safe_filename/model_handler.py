# modules/ml_models.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
from .text_processor import preprocess_text_for_tfidf # Sử dụng hàm tiền xử lý chung cho ML

# --- SVM Model ---
def train_svm_model(X_texts, y_labels):
    """
    Huấn luyện mô hình SVM.
    X_texts: List các bình luận (đã hoặc chưa tiền xử lý).
    y_labels: List các nhãn cảm xúc tương ứng.
    Trả về: pipeline đã huấn luyện (bao gồm TfidfVectorizer và SVC).
    """
    # Tiền xử lý X_texts nếu cần (nếu chưa được tiền xử lý trước khi truyền vào)
    processed_texts = [preprocess_text_for_tfidf(text) for text in X_texts]

    # Tạo pipeline: TfidfVectorizer -> SVC
    # Điều chỉnh tham số của TfidfVectorizer và SVC nếu cần
    svm_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)), # Tương tự SpamDetector
        ('svc', SVC(kernel='linear', probability=True, C=1.0, class_weight='balanced')) # Thêm class_weight nếu dữ liệu mất cân bằng
    ])

    try:
        svm_pipeline.fit(processed_texts, y_labels)
        return svm_pipeline
    except Exception as e:
        print(f"Lỗi khi huấn luyện SVM: {e}")
        return None

def predict_with_svm(svm_pipeline, X_new_texts):
    """
    Dự đoán cảm xúc bằng mô hình SVM đã huấn luyện.
    svm_pipeline: Pipeline SVM đã huấn luyện.
    X_new_texts: List các bình luận mới cần dự đoán (chuỗi thô).
    Trả về: List các nhãn dự đoán.
    """
    if not svm_pipeline:
        return ["Lỗi: Mô hình SVM chưa được huấn luyện"] * len(X_new_texts)
    try:
        # Tiền xử lý văn bản mới giống như khi huấn luyện (pipeline sẽ tự làm nếu dùng text thô)
        # Hoặc tiền xử lý trước:
        processed_new_texts = [preprocess_text_for_tfidf(text) for text in X_new_texts]
        predictions = svm_pipeline.predict(processed_new_texts)
        return predictions.tolist() # Chuyển thành list
    except Exception as e:
        print(f"Lỗi khi dự đoán bằng SVM: {e}")
        return [f"Lỗi SVM: {e}"] * len(X_new_texts)

# --- Naive Bayes Model ---
def train_naive_bayes_model(X_texts, y_labels):
    """
    Huấn luyện mô hình Naive Bayes.
    X_texts: List các bình luận.
    y_labels: List các nhãn cảm xúc.
    Trả về: pipeline đã huấn luyện.
    """
    processed_texts = [preprocess_text_for_tfidf(text) for text in X_texts]
    
    nb_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)),
        ('nb', MultinomialNB(alpha=0.1)) # alpha là smoothing parameter
    ])
    try:
        nb_pipeline.fit(processed_texts, y_labels)
        return nb_pipeline
    except Exception as e:
        print(f"Lỗi khi huấn luyện Naive Bayes: {e}")
        return None

def predict_with_naive_bayes(nb_pipeline, X_new_texts):
    """
    Dự đoán cảm xúc bằng mô hình Naive Bayes đã huấn luyện.
    nb_pipeline: Pipeline Naive Bayes đã huấn luyện.
    X_new_texts: List các bình luận mới.
    Trả về: List các nhãn dự đoán.
    """
    if not nb_pipeline:
        return ["Lỗi: Mô hình NB chưa được huấn luyện"] * len(X_new_texts)
    try:
        processed_new_texts = [preprocess_text_for_tfidf(text) for text in X_new_texts]
        predictions = nb_pipeline.predict(processed_new_texts)
        return predictions.tolist()
    except Exception as e:
        print(f"Lỗi khi dự đoán bằng Naive Bayes: {e}")
        return [f"Lỗi NB: {e}"] * len(X_new_texts)

def evaluate_model(pipeline, X_test_texts, y_test_labels):
    """
    Đánh giá mô hình trên tập kiểm tra.
    pipeline: Pipeline đã huấn luyện.
    X_test_texts: List bình luận trong tập kiểm tra.
    y_test_labels: List nhãn thật trong tập kiểm tra.
    Trả về: Chuỗi classification report.
    """
    if not pipeline:
        return "Mô hình chưa được huấn luyện để đánh giá."
    try:
        processed_test_texts = [preprocess_text_for_tfidf(text) for text in X_test_texts]
        y_pred = pipeline.predict(processed_test_texts)
        return classification_report(y_test_labels, y_pred, zero_division=0)
    except Exception as e:
        print(f"Lỗi khi đánh giá mô hình: {e}")
        return f"Lỗi đánh giá: {e}"
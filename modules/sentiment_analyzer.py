import re
from .text_processor import preprocess_text_for_sentiment

positive_keywords = [
    "tuyệt vời", "quá tuyệt", "xuất sắc", "hoàn hảo", "quá đẹp", "đẹp lắm", "đỉnh", "đỉnh cao",
    "siêu tốc", "nhanh", "giao hàng nhanh", "ship nhanh", "bọc kỹ", "gói cẩn thận", "ổn định",
    "chắc chắn", "bền", "cứng cáp", "hài lòng", "quá hài lòng", "tốt", "xài tốt", "sài tốt",
    "vừa vặn", "thoải mái", "êm ái", "mịn", "ngon", "xịn", "xịn sò", "cao cấp", "đáng tiền",
    "đáng giá", "xứng đáng", "giá tốt", "rẻ mà chất lượng", "ngon bổ rẻ", "tiện", "tiện lợi",
    "tiện dụng", "dễ dùng", "dễ sử dụng", "hợp lý", "giá hợp lý", "đẹp mê ly", "mượt", "mượt mà",
    "mượt lắm", "nhạy", "êm", "sạch sẽ", "thơm", "cực thơm", "dịu nhẹ", "dùng thích",
    "đáng yêu", "dễ thương", "ưng", "ưng ý", "ưng lắm", "quá oke", "rất oke", "ok lắm", "ok", "oke",
    "chuyên nghiệp", "tận tình", "nhiệt tình", "đóng gói đẹp", "sản phẩm ổn", "giống hình",
    "đúng mô tả", "chất lượng ổn", "sẽ mua lại", "ủng hộ tiếp", "sản phẩm chất lượng",
    "hàng ngon", "rất hài lòng", "xứng đồng tiền", "thoải mái", "rất vừa vặn", "đẹp",
    "good", "tốttt",
]

negative_keywords = [
    "kém", "quá kém", "cực kỳ kém", "tệ", "rất tệ", "quá tệ", "tồi", "quá tồi", "thất vọng",
    "siêu thất vọng", "rất thất vọng", "trầy xước", "trầy", "móp", "móp méo", "bị bể",
    "bị nứt", "nứt", "vỡ", "hư", "hư hỏng", "dễ hư", "dễ bể", "lỗi", "bị lỗi", "không hoạt động",
    "không chạy", "không đáng", "không xứng đáng", "không hài lòng", "không ổn", "không chắc",
    "không chắc chắn", "lỏng lẻo", "lỏng", "rung lắc", "không như mong đợi", "khác mô tả",
    "sai màu", "sai hàng", "giao sai", "hàng lỗi", "mờ", "nhòe", "nhỏ quá", "mỏng manh",
    "mỏng", "quá nhỏ", "khó dùng", "khó xài", "khó chịu", "rất ồn", "ồn", "kêu to", "nóng",
    "nóng ran", "nóng máy", "giòn", "dễ gãy", "gãy", "rời rạc", "dùng khó", "rắc rối",
    "lằng nhằng", "bất tiện", "giá cao", "giá chát", "đắt đỏ", "không đáng tiền",
    "giao hàng chậm", "ship lâu", "bọc sơ sài", "đóng gói ẩu", "sản phẩm kém",
    "dịch vụ tệ", "chăm sóc khách hàng tệ", "trễ", "phản hồi chậm", "đợi lâu",
    "chờ lâu", "không phản hồi", "chậm trễ", "không tốt", "rất không hài lòng",
    "không giống hình", "không giống mô tả", "không giống quảng cáo",
    "không giống như hình", "không giống như mô tả", "không đáng tiền", "dở"
]

neutral_keywords = [
    "nhưng", "tuy nhiên", "mặc dù", "dù", "hơi", "có vẻ", "có chút", "khá", "tạm ổn", "được", "bình thường",
    "cũng được", "cũng tạm"
]


def calculate_sentiment_score_from_text(text):
    processed_text = preprocess_text_for_sentiment(text)
    words = processed_text.split()
    score = 0
    positive_hits = 0
    negative_hits = 0
    keyword_details = []
    for word in words:
        if word in positive_keywords:
            score += 1
            positive_hits += 1
            keyword_details.append((word, "+1"))
        elif word in negative_keywords:
            score -= 1
            negative_hits += 1
            keyword_details.append((word, "-1"))
        elif word in neutral_keywords:
            keyword_details.append((word, "-0.5"))
    total_sentiment_words = positive_hits + negative_hits
    if total_sentiment_words == 0:
        return 0, "Trung lập", keyword_details
    avg_score = score / total_sentiment_words
    if avg_score >= 0.2: return avg_score, "Tích cực", keyword_details
    elif avg_score <= -0.2: return avg_score, "Tiêu cực", keyword_details
    else: return avg_score, "Trung lập", keyword_details

def sentiment_from_rating(rating):
    try: rating = int(rating)
    except (ValueError, TypeError): return "Trung lập"
    if rating >= 4: return "Tích cực"
    elif rating == 3: return "Trung lập"
    elif rating <= 2: return "Tiêu cực"
    return "Trung lập"

def get_final_sentiment_analysis(comment_text, rating_value,
                                 svm_prediction=None, nb_prediction=None):
    """
    Kết hợp cảm xúc từ rule-based, rating, và tùy chọn từ SVM, Naive Bayes.
    svm_prediction: Nhãn dự đoán từ SVM (ví dụ: "Tích cực")
    nb_prediction: Nhãn dự đoán từ Naive Bayes (ví dụ: "Tiêu cực")
    """
    comment_score, comment_sentiment_label, keyword_details = calculate_sentiment_score_from_text(comment_text)
    rating_sentiment_label = sentiment_from_rating(rating_value)
    try: rating_value_int = int(rating_value)
    except: rating_value_int = 3

    # Logic kết hợp ban đầu (rule-based và rating)
    rule_rating_label = "Trung lập"
    if comment_sentiment_label == rating_sentiment_label:
        rule_rating_label = comment_sentiment_label
    else:
        if rating_value_int == 5:
            rule_rating_label = "Tích cực" if not (comment_sentiment_label == "Tiêu cực" and comment_score <= -0.5) else "Trung lập"
        elif rating_value_int == 1:
            rule_rating_label = "Tiêu cực" if not (comment_sentiment_label == "Tích cực" and comment_score >= 0.5) else "Trung lập"
        elif rating_value_int == 4:
            rule_rating_label = "Tích cực" if comment_sentiment_label != "Tiêu cực" else "Trung lập"
        elif rating_value_int == 2:
            rule_rating_label = "Tiêu cực" if comment_sentiment_label != "Tích cực" else "Trung lập"
        elif rating_value_int == 3:
            rule_rating_label = comment_sentiment_label
        else:
            rule_rating_label = comment_sentiment_label

    final_combined_label = rule_rating_label

    predictions_available = []
    if svm_prediction and "Lỗi" not in svm_prediction : predictions_available.append(svm_prediction)
    if nb_prediction and "Lỗi" not in nb_prediction: predictions_available.append(nb_prediction)
    
    predictions_available.append(rule_rating_label)

    if len(predictions_available) > 1:
        from collections import Counter
        vote_counts = Counter(predictions_available)
        top_votes = vote_counts.most_common(1)
        if top_votes:
            final_combined_label = top_votes[0][0]
            if rating_value_int == 5 and comment_sentiment_label == "Tích cực" and rule_rating_label == "Tích cực":
                final_combined_label = "Tích cực"
            elif rating_value_int == 1 and comment_sentiment_label == "Tiêu cực" and rule_rating_label == "Tiêu cực":
                final_combined_label = "Tiêu cực"
    
    return {
        "comment_text_original": comment_text,
        "comment_text_processed": preprocess_text_for_sentiment(comment_text),
        "rating_value": rating_value_int,
        "comment_sentiment_score": round(comment_score, 3),
        "comment_sentiment_label_rule": comment_sentiment_label, # Rule-based
        "rating_sentiment_label": rating_sentiment_label,
        "rule_rating_combined_label": rule_rating_label, # Kết hợp rule và rating
        "svm_prediction_label": svm_prediction if svm_prediction else "N/A",
        "nb_prediction_label": nb_prediction if nb_prediction else "N/A",
        "final_sentiment_label": final_combined_label, # Nhãn cuối cùng sau khi kết hợp tất cả
        "keywords_detected": keyword_details
    }
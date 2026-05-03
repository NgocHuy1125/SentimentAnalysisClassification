import re

VIETNAMESE_STOP_WORDS = [
    'bị', 'bởi', 'cả', 'các', 'cái', 'cần', 'càng', 'chỉ', 'chiếc', 'cho', 'chứ', 'chưa', 'có', 'có thể', 'cứ',
    'cùng', 'cũng', 'đã', 'đang', 'đây', 'để', 'đến', 'đều', 'điều', 'do', 'đó', 'được', 'gì', 'khi', 'không',
    'là', 'lại', 'lên', 'lúc', 'mà', 'mỗi', 'một', 'một cách', 'này', 'nên', 'nếu', 'ngay', 'nhiều', 'như',
    'nhưng', 'những', 'nơi', 'nữa', 'phải', 'qua', 'ra', 'rằng', 'rất', 'rồi', 'sau', 'sẽ', 'so', 'sự', 'tại',
    'theo', 'thì', 'trên', 'trước', 'từ', 'từng', 'và', 'vẫn', 'vào', 'vậy', 'vì', 'việc', 'với', 'vừa', 'xem',
    'xin', 'thank', 'thanks', 'thankyou', 'cảm ơn', 'cám ơn', 'like', 'ủng hộ', 'ủng hộ shop', 'đáng mua',
    'đã nhận', 'hàng tốt', 'ok', 'oke', 'okie', 'oki', 'a', 'ah', 'ạ', 'à', 'á', 'â', 'ê', 'rồi nha',
    'nhận xu', 'giao xu', 'để nhận xu', 'để có xu', 'lấy xu', 'vì xu', 'xu', 'xu hướng',
    'nhận được xu', 'để được nhận xu', 'mình đánh giá để nhận xu', 'viết để nhận xu', 'comment nhận xu',
    'mua xong đánh giá để nhận xu', 'viết đánh giá nhận xu', 'nhận xét để có xu',
    'hình ảnh mang tính chất', 'video mang tính chất', 'minh họa', 'mang tính chất', 'tính chất minh họa',
    'shop giao nhanh', 'shop đóng gói cẩn thận', 'giao hàng nhanh', 'shipper thân thiện', 'đóng gói đẹp',
    'đã giao', 'giao đủ hàng', 'đúng mẫu mã', 'đúng như mô tả', 'giống hình', 'đúng hàng', 'đầy đủ phụ kiện',
    'ukm', 'ko', 'k', 'kg', 'khong', 'kh', 'hk', 'hông', 'hong', 'r', 'shop', 'ảnh', 'video', 'sản phẩm tốt',
    'em', 'anh', 'chị', 'bé', 'bạn', 'mình', 'cô', 'chú', 'bác'
]

def is_irrelevant_comment(text):
    if not isinstance(text, str):
        return True

    text = text.lower()

    spam_phrases = [
        "nhận xu", "để nhận xu", "comment nhận xu", "viết đánh giá nhận xu",
        "video mang tính chất minh họa", "hình ảnh mang tính chất minh họa",
        "giao hàng nhanh", "shop đóng gói đẹp", "đóng gói cẩn thận",
        "mình đánh giá để nhận xu", "viết để có xu", "nhận được xu", "nhận xét để có xu"
    ]

    for phrase in spam_phrases:
        if phrase in text:
            return True
    return False

def preprocess_text_for_tfidf(text, remove_stopwords=True):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"(?:tính năng nổi bật|chất lượng sản phẩm)\s*:\s*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\S*@\S*\s?', '', text)
    text = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()

    if remove_stopwords:
        words = [word for word in words if word not in VIETNAMESE_STOP_WORDS and len(word) > 1]

    return " ".join(words)

def preprocess_text_for_sentiment(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"(?:tính năng nổi bật|chất lượng sản phẩm)\s*:\s*", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

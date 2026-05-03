import os
import json
import re
import streamlit as st
from datetime import datetime, timedelta
import pandas as pd

COMMENTS_DIR = "comments"
HISTORY_FILE = os.path.join(COMMENTS_DIR, "analysis_history.json")

if not os.path.exists(COMMENTS_DIR):
    try:
        os.makedirs(COMMENTS_DIR)
    except OSError as e:
        # Xử lý trường hợp không tạo được thư mục (ví dụ: không có quyền)
        # Bạn có thể log lỗi hoặc hiển thị thông báo nếu Streamlit context có sẵn
        if 'st' in globals():
            st.error(f"Không thể tạo thư mục '{COMMENTS_DIR}': {e}")
        else:
            print(f"Lỗi: Không thể tạo thư mục '{COMMENTS_DIR}': {e}")


def load_managed_products(file_path=os.path.join(COMMENTS_DIR, "managed_products.json")):
    # Không cần kiểm tra 'COMMENTS_DIR' in globals() nữa vì nó đã được định nghĩa ở trên
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            if 'st' in globals():
                st.error(f"Lỗi đọc file {file_path}. File có thể bị hỏng. Sẽ tạo file mới nếu lưu lại.")
            return []
        except Exception as e:
            if 'st' in globals():
                 st.error(f"Lỗi không xác định khi đọc {file_path}: {e}")
            return []
    return []

def save_managed_products(products_list, file_path=os.path.join(COMMENTS_DIR, "managed_products.json")):
    try:
        dir_name = os.path.dirname(file_path)
        if dir_name and not os.path.exists(dir_name): # Đảm bảo thư mục cha tồn tại
            os.makedirs(dir_name)
            
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(products_list, f, indent=4, ensure_ascii=False)
    except Exception as e:
        if 'st' in globals():
            st.error(f"Lỗi khi lưu file {file_path}: {e}")

def generate_safe_filename(name):
    if not isinstance(name, str):
        name = "untitled"
    name = re.sub(r'[^\w\s-]', '', name.lower())
    name = re.sub(r'[-\s]+', '-', name).strip('-_')
    if not name:
        name = "product"
    return name + ".csv"

def format_date_string(date_str):
    if not isinstance(date_str, str):
        return str(date_str)
    try:
        dt_obj = pd.to_datetime(date_str, errors='raise')
        return dt_obj.strftime('%Y-%m-%d')
    except (ValueError, TypeError, pd.errors.ParserError): # Thêm pd.errors.ParserError
        common_formats = ["%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S",
                          "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                          "%d/%m/%Y", "%d-%m-%Y",
                          "%Y/%m/%d", "%Y-%m-%d"]
        for fmt in common_formats:
            try:
                # Thử parse chỉ phần ngày nếu có 'T'
                date_part = date_str.split("T")[0]
                dt_obj = datetime.strptime(date_part, fmt.split(" ")[0] if " " in fmt else fmt)
                return dt_obj.strftime('%Y-%m-%d')
            except (ValueError, TypeError):
                continue
    return date_str

def parse_relative_time(text_input):
    if pd.isna(text_input):
        return None
    
    now = datetime.now()
    text = str(text_input).strip().lower()

    # 1. Xử lý thời gian tương đối
    time_deltas = {
        r"(\d+)\s*giây trước": timedelta(seconds=1),
        r"(\d+)\s*phút trước": timedelta(minutes=1),
        r"(\d+)\s*giờ trước": timedelta(hours=1),
        r"(\d+)\s*ngày trước": timedelta(days=1),
        r"(\d+)\s*tuần trước": timedelta(weeks=1),
        r"(\d+)\s*tháng trước": timedelta(days=30), # Ước lượng
        r"(\d+)\s*năm trước": timedelta(days=365)   # Ước lượng
    }
    for pattern, delta_unit in time_deltas.items():
        match = re.match(pattern, text)
        if match:
            return now - (delta_unit * int(match.group(1)))

    if "hôm qua" in text: return now - timedelta(days=1)
    if "hôm nay" in text: return now

    # 2. Xử lý chuỗi ngày tháng cụ thể
    try:
        dt_obj = pd.to_datetime(text, errors='raise')
        return dt_obj
    except (ValueError, TypeError, pd.errors.ParserError):
        common_formats_vn = ["%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S",
                             "%d/%m/%Y", "%d-%m-%Y",
                             "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"] # Thêm định dạng năm trước
        for fmt in common_formats_vn:
            try:
                return datetime.strptime(text, fmt)
            except (ValueError, TypeError):
                continue
    return None

# --- Analysis History Functions ---
def load_analysis_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content: return []
                return json.loads(content)
        except Exception: return []
    return []

def save_analysis_history(history):
    try:
        dir_name = os.path.dirname(HISTORY_FILE)
        if dir_name and not os.path.exists(dir_name): # Đảm bảo thư mục cha tồn tại
            os.makedirs(dir_name)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        if 'st' in globals():
            st.error(f"Lỗi khi lưu lịch sử phân tích: {e}")

def add_analysis_history(name, num_comments, time_range, analyzed_date, detail_data):
    history = load_analysis_history()
    history.append({
        "name": name, "num_comments": num_comments, "time_range": time_range,
        "analyzed_date": analyzed_date, "detail_data": detail_data
    })
    save_analysis_history(history)

def delete_analysis_history(idx):
    history = load_analysis_history()
    if 0 <= idx < len(history):
        history.pop(idx)
        save_analysis_history(history)
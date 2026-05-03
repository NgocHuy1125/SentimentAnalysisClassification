import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import traceback
from datetime import datetime
from sklearn.model_selection import train_test_split

from modules.text_processor import preprocess_text_for_sentiment, preprocess_text_for_tfidf
from modules.sentiment_analyzer import get_final_sentiment_analysis, sentiment_from_rating
from modules.response_generator import suggest_response, generate_overall_assessment
from modules.file_utils import (load_managed_products, save_managed_products,
                                generate_safe_filename, parse_relative_time, format_date_string,
                                load_analysis_history, delete_analysis_history, add_analysis_history)
from modules.spam_detector import SpamDetector
from modules.model_handler import (train_svm_model, predict_with_svm, evaluate_model,
                               train_naive_bayes_model, predict_with_naive_bayes)

COMMENTS_DIR = "comments"
MANAGED_PRODUCTS_FILE = os.path.join(COMMENTS_DIR, "managed_products.json")
if not os.path.exists(COMMENTS_DIR): os.makedirs(COMMENTS_DIR)

st.set_page_config(page_title="PHÂN TÍCH CẢM XÚC BÌNH LUẬN", layout="wide")
st.title("🧠 PHÂN TÍCH CẢM XÚC BÌNH LUẬN ĐÁNH GIÁ")
st.markdown("Dự đoán cảm xúc (Rule-based, SVM, Naive Bayes) và kiểm tra tính liên quan.")

default_session_states = {
    'svm_pipeline': None, 'nb_pipeline': None,
    'svm_trained': False, 'nb_trained': False,
    'svm_metrics': None, 'nb_metrics': None,
    'sentiment_data': pd.DataFrame(),
    'managed_products': load_managed_products(MANAGED_PRODUCTS_FILE),
    'spam_detector_fitted': False,
    'spam_detector': SpamDetector(min_df=1, max_df=0.9, ngram_range=(1,1)),
    'last_trained_file_id': None # Thêm để theo dõi file đã dùng để huấn luyện
}
for key, value in default_session_states.items():
    if key not in st.session_state: st.session_state[key] = value

def display_detailed_analysis_results(df_analyzed, analysis_title="Kết quả phân tích chi tiết"):
    st.subheader(analysis_title)
    df_relevant = pd.DataFrame(); df_spam = pd.DataFrame()

    if "Is_Relevant" in df_analyzed.columns:
        if df_analyzed["Is_Relevant"].dtype == 'object':
            df_analyzed["Is_Relevant"] = df_analyzed["Is_Relevant"].apply(lambda x: x.lower() == 'true' if isinstance(x, str) else bool(x))
        df_relevant = df_analyzed[df_analyzed["Is_Relevant"] == True].copy()
        df_spam = df_analyzed[df_analyzed["Is_Relevant"] == False].copy()
    else:
        df_relevant = df_analyzed.copy()
        if not df_relevant.empty:
             df_relevant["Is_Relevant"] = True

    num_total_comments = len(df_analyzed); num_relevant_comments = len(df_relevant); num_spam_comments = len(df_spam)

    if "Is_Relevant" in df_analyzed.columns or not df_analyzed.empty:
        st.metric("Tổng bình luận đầu vào", num_total_comments)
        if "Is_Relevant" in df_analyzed.columns:
            col_metric1, col_metric2 = st.columns(2)
            col_metric1.metric("Bình luận liên quan (phân tích)", num_relevant_comments)
            col_metric2.metric("Bình luận nghi ngờ ảo (bỏ qua)", num_spam_comments, delta_color="inverse" if num_spam_comments > 0 else "normal")
        st.markdown("---")

    if num_relevant_comments > 0:
        st.write("**Bảng chi tiết (các bình luận liên quan):**")
        cols_to_show = ["Ten_Khach_Hang", "Binh_Luan", "Rating", "KQ_DanhGia", "comment_sentiment_label_rule", "rule_rating_combined_label", "svm_prediction_label", "nb_prediction_label", "Diem_BL", "Tu_Khoa", "Phan_Hoi_Goi_Y"]
        st.dataframe(df_relevant[[c for c in cols_to_show if c in df_relevant.columns]], height=300)
        st.markdown("---")

        st.write("**Thống kê (các bình luận liên quan):**")
        col_stats_rating, col_stats_sentiment = st.columns(2)

        with col_stats_rating:
            st.markdown("###### Phân bố theo Số sao (Rating)")
            if "Rating" in df_relevant.columns:
                rating_counts = df_relevant["Rating"].value_counts().sort_index()
                if not rating_counts.empty:
                    fig_rating, ax_rating = plt.subplots(figsize=(6,4))
                    sns.barplot(x=rating_counts.index, y=rating_counts.values, ax=ax_rating, palette="viridis")
                    ax_rating.set_title("Phân bố bình luận theo Số sao")
                    ax_rating.set_xlabel("Số sao")
                    ax_rating.set_ylabel("Số lượng bình luận")
                    st.pyplot(fig_rating)
                    for star, count in rating_counts.items():
                        st.write(f"- {int(star)} sao: **{count}** bình luận ({(count / num_relevant_comments) * 100:.1f}%)")
                else:
                    st.write("Không có dữ liệu Rating để thống kê.")
            else:
                st.warning("Không tìm thấy cột 'Rating' để thống kê số sao.")

        with col_stats_sentiment:
            st.markdown("###### Phân bố theo Cảm xúc")
            if "KQ_DanhGia" in df_relevant.columns:
                sentiment_counts = df_relevant["KQ_DanhGia"].value_counts()
                if not sentiment_counts.empty:
                    fig_sentiment, ax_sentiment = plt.subplots(figsize=(6,4))
                    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, ax=ax_sentiment, palette=["#2ECC71", "#F1C40F", "#E74C3C", "#BDC3C7", "#9B59B6"])
                    ax_sentiment.set_title("Phân bố bình luận theo Cảm xúc")
                    ax_sentiment.set_ylabel("Số lượng bình luận")
                    st.pyplot(fig_sentiment)
                    for sentiment, count in sentiment_counts.items():
                        st.write(f"- {sentiment}: **{count}** bình luận ({(count / num_relevant_comments) * 100:.1f}%)")
                else:
                    st.write("Không có dữ liệu KQ_DanhGia để thống kê cảm xúc.")
            else:
                st.warning("Không tìm thấy cột 'KQ_DanhGia' để thống kê cảm xúc.")
        
        st.markdown("---")
        if "KQ_DanhGia" in df_relevant.columns and not df_relevant["KQ_DanhGia"].value_counts().empty:
            st.write("**Nhận xét chung:**"); st.info(generate_overall_assessment(df_relevant["KQ_DanhGia"].value_counts(), num_relevant_comments))

    elif "Is_Relevant" in df_analyzed.columns and num_total_comments > 0 and num_relevant_comments == 0:
        st.warning("Tất cả bình luận đầu vào bị nghi ngờ là không liên quan hoặc chất lượng thấp.")
    elif not df_analyzed.empty and "Is_Relevant" not in df_analyzed.columns:
        pass
    elif df_analyzed.empty:
         st.info("Không có dữ liệu để hiển thị kết quả chi tiết.")

    if num_spam_comments > 0:
        st.markdown("---"); st.subheader(f"Danh sách {num_spam_comments} bình luận bị bỏ qua (nghi ngờ ảo):")
        cols_spam = ["Ten_Khach_Hang", "Binh_Luan", "Rating"]
        if "Ngay_Dang_Formatted" in df_spam.columns: cols_spam.append("Ngay_Dang_Formatted")
        elif "Thoi_Gian_Dang" in df_spam.columns: cols_spam.append("Thoi_Gian_Dang")
        st.dataframe(df_spam[[c for c in cols_spam if c in df_spam.columns]], height=200)

# --- Hàm huấn luyện tự động ---
def auto_train_models(uploaded_file):
    training_triggered = False
    # Reset trạng thái huấn luyện nếu file mới hoặc chưa có file huấn luyện
    if st.session_state.last_trained_file_id != uploaded_file.file_id:
        st.session_state.spam_detector_fitted = False
        st.session_state.svm_trained = False
        st.session_state.nb_trained = False
        st.session_state.svm_metrics = None
        st.session_state.nb_metrics = None
        st.session_state.last_trained_file_id = uploaded_file.file_id # Cập nhật ID file đã huấn luyện

    # Huấn luyện Bộ lọc Spam
    if not st.session_state.spam_detector_fitted:
        training_triggered = True
        st.info("⚙️ Đang tự động huấn luyện Bộ lọc Spam (TF-IDF)...")
        try:
            uploaded_file.seek(0) # Đảm bảo đọc file từ đầu
            df_for_fit_spam = pd.read_csv(uploaded_file, delimiter="|", encoding='utf-8')
            if "Binh_Luan" in df_for_fit_spam.columns:
                corpus_to_fit_spam = df_for_fit_spam["Binh_Luan"].dropna().astype(str).tolist()
                if corpus_to_fit_spam:
                    st.session_state.spam_detector.fit(corpus_to_fit_spam)
                    st.session_state.spam_detector_fitted = True
                    st.success(f"✅ Bộ lọc spam đã tự động huấn luyện (Từ vựng: {st.session_state.spam_detector.vocabulary_size}).")
                else:
                    st.warning("⚠️ Không có bình luận hợp lệ để huấn luyện bộ lọc spam.")
            else:
                st.error("❌ File CSV thiếu cột 'Binh_Luan' để huấn luyện bộ lọc spam.")
        except Exception as e_fit_spam:
            st.error(f" Lỗi khi tự động huấn luyện bộ lọc spam: {e_fit_spam}")
        uploaded_file.seek(0) # Reset con trỏ file sau khi đọc

    # Huấn luyện SVM & Naive Bayes
    if not st.session_state.svm_trained or not st.session_state.nb_trained:
        training_triggered = True
        st.info("⚙️ Đang tự động huấn luyện Sentiment Models (SVM & Naive Bayes)...")
        try:
            uploaded_file.seek(0) # Đảm bảo đọc file từ đầu
            df_train_ml = pd.read_csv(uploaded_file, delimiter="|", encoding='utf-8')
            if "Binh_Luan" in df_train_ml.columns and "Rating" in df_train_ml.columns:
                df_train_ml.dropna(subset=["Binh_Luan", "Rating"], inplace=True)
                try:
                    df_train_ml["Rating"] = df_train_ml["Rating"].astype(int)
                except ValueError:
                    st.error("Lỗi: Cột 'Rating' chứa giá trị không phải số. Vui lòng kiểm tra lại file CSV.")
                    return
                
                df_train_ml["Temp_Label"] = df_train_ml["Rating"].apply(sentiment_from_rating)
                X_texts_train_ml = df_train_ml["Binh_Luan"].astype(str).tolist()
                y_labels_train_ml = df_train_ml["Temp_Label"].tolist()

                if len(X_texts_train_ml) < 10 or len(set(y_labels_train_ml)) < 2:
                    st.warning("⚠️ Không đủ dữ liệu hoặc số lớp (<2) để huấn luyện ML models.")
                else:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X_texts_train_ml, y_labels_train_ml, test_size=0.2, random_state=42,
                        stratify=y_labels_train_ml if len(set(y_labels_train_ml)) > 1 else None
                    )
                    if not st.session_state.svm_trained:
                        with st.spinner("Đang huấn luyện SVM..."):
                            st.session_state.svm_pipeline = train_svm_model(X_train, y_train)
                            if st.session_state.svm_pipeline:
                                st.session_state.svm_trained = True
                                st.session_state.svm_metrics = evaluate_model(st.session_state.svm_pipeline, X_test, y_test)
                                st.success("✅ SVM đã tự động huấn luyện!")
                            else:
                                st.error("❌ Lỗi khi tự động huấn luyện SVM.")
                    
                    if not st.session_state.nb_trained:
                        with st.spinner("Đang huấn luyện Naive Bayes..."):
                            st.session_state.nb_pipeline = train_naive_bayes_model(X_train, y_train)
                            if st.session_state.nb_pipeline:
                                st.session_state.nb_trained = True
                                st.session_state.nb_metrics = evaluate_model(st.session_state.nb_pipeline, X_test, y_test)
                                st.success("✅ Naive Bayes đã tự động huấn luyện!")
                            else:
                                st.error("❌ Lỗi khi tự động huấn luyện Naive Bayes.")
            else:
                st.error("❌ File CSV thiếu cột 'Binh_Luan' hoặc 'Rating' để huấn luyện ML models.")
        except Exception as e_train_ml:
            st.error(f" Lỗi khi tự động huấn luyện ML models: {e_train_ml}")
        uploaded_file.seek(0) # Reset con trỏ file sau khi đọc
    
    if training_triggered:
        st.rerun() # Chạy lại để cập nhật UI sau khi huấn luyện

tab_names = ["📄 Phân tích từ File CSV", "💬 Phân tích thủ công", "🗂️ Quản lý Sản phẩm", "🕑 Lịch sử phân tích"]
tab1, tab2, tab4, tab5 = st.tabs(tab_names)

with tab1:
    st.header(tab_names[0])
    uploaded_file_csv_tab1 = st.file_uploader("Tải lên file CSV (phân cách bằng `|`)", type=["csv"], key="csv_uploader_tab1_main_v6_fix")

    if uploaded_file_csv_tab1 is not None:
        # --- TỰ ĐỘNG HUẤN LUYỆN ---
        auto_train_models(uploaded_file_csv_tab1)
        # -------------------------

        st.markdown("---")
        with st.expander(" Trạng thái Huấn luyện Mô hình (từ file CSV này)", expanded=True):
            col_train_spam_main, col_train_ml_main = st.columns(2)

            with col_train_spam_main:
                st.markdown("###### Bộ lọc Spam (TF-IDF)")
                if st.session_state.spam_detector_fitted:
                    st.success(f"✅ Đã huấn luyện (Từ vựng: {st.session_state.spam_detector.vocabulary_size}).")
                else:
                    st.info("Chưa được huấn luyện hoặc đang chờ dữ liệu.")
            
            with col_train_ml_main:
                st.markdown("###### Sentiment Models (SVM & NB)")
                if st.session_state.svm_trained:
                    st.markdown(f"**SVM:** <span style='color:green;'>Đã huấn luyện</span> ✅", unsafe_allow_html=True)
                    #if st.session_state.svm_metrics:
                    #    with st.popover("Xem đánh giá SVM"): st.text(st.session_state.svm_metrics)
                else:
                    st.info("SVM: Chưa được huấn luyện hoặc đang chờ dữ liệu.")

                if st.session_state.nb_trained:
                    st.markdown(f"**Naive Bayes:** <span style='color:green;'>Đã huấn luyện</span> ✅", unsafe_allow_html=True)
                    #if st.session_state.nb_metrics:
                    #    with st.popover("Xem đánh giá Naive Bayes"): st.text(st.session_state.nb_metrics)
                else:
                    st.info("Naive Bayes: Chưa được huấn luyện hoặc đang chờ dữ liệu.")
        st.markdown("---")

        # Phần còn lại của Tab 1 (Bộ lọc, Phân tích dữ liệu, Lưu lịch sử) giữ nguyên
        df_filtered_csv_tab1 = pd.DataFrame()
        try:
            uploaded_file_csv_tab1.seek(0) # Đảm bảo đọc file từ đầu cho các xử lý sau
            df_upload_csv_tab1 = pd.read_csv(uploaded_file_csv_tab1, delimiter="|", encoding='utf-8')
            required_cols = ["Ten_Khach_Hang", "Binh_Luan", "Rating", "Thoi_Gian_Dang", "Ten_San_Pham"]
            if not all(col in df_upload_csv_tab1.columns for col in required_cols): st.error(f"❌ File CSV thiếu cột: {', '.join([c for c in required_cols if c not in df_upload_csv_tab1.columns])}"); st.stop()
            
            # Chuyển đổi Rating sang số và xử lý NaN ngay sau khi đọc df
            if "Rating" in df_upload_csv_tab1.columns:
                df_upload_csv_tab1["Rating"] = pd.to_numeric(df_upload_csv_tab1["Rating"], errors='coerce').fillna(3).astype(int)
            else: # Nếu không có cột Rating, tạo cột mặc định để tránh lỗi sau này
                df_upload_csv_tab1["Rating"] = 3


            df_upload_csv_tab1["Thoi_Gian_Parsed"] = df_upload_csv_tab1["Thoi_Gian_Dang"].apply(parse_relative_time)
            df_upload_csv_tab1["Ngay_Dang_Formatted"] = df_upload_csv_tab1["Thoi_Gian_Dang"].apply(format_date_string)
            
            st.subheader("Bộ lọc dữ liệu CSV")
            col_star_from, col_star_to, col_time_csv, col_all_csv = st.columns([1, 1, 2, 0.5])
            with col_star_from: min_r_csv = int(df_upload_csv_tab1["Rating"].min()) if not df_upload_csv_tab1["Rating"].empty else 1; rating_min_csv = st.number_input("Số sao từ", 1, 5, min_r_csv, 1, key="rating_min_csv_tab1_main_v6_fix")
            with col_star_to: max_r_csv = int(df_upload_csv_tab1["Rating"].max()) if not df_upload_csv_tab1["Rating"].empty else 5; rating_max_csv = st.number_input("Đến số sao", 1, 5, max_r_csv, 1, key="rating_max_csv_tab1_main_v6_fix")
            with col_time_csv:
                date_range_csv = None
                if df_upload_csv_tab1["Thoi_Gian_Parsed"].notnull().any():
                    min_d_obj_csv = df_upload_csv_tab1["Thoi_Gian_Parsed"].dropna().min(); max_d_obj_csv = df_upload_csv_tab1["Thoi_Gian_Parsed"].dropna().max()
                    date_range_csv = st.date_input("Khoảng thời gian đăng", (min_d_obj_csv.date(), max_d_obj_csv.date()), min_d_obj_csv.date(), max_d_obj_csv.date(), key="csv_date_filter_parsed_tab1_main_v6_fix")
            with col_all_csv: all_opt_csv = st.checkbox("Tất cả", True, key="all_filter_csv_tab1_main_v6_fix")
            if all_opt_csv: df_filtered_csv_tab1 = df_upload_csv_tab1.copy()
            else:
                if rating_min_csv <= rating_max_csv: df_filtered_csv_tab1 = df_upload_csv_tab1[df_upload_csv_tab1["Rating"].isin(list(range(rating_min_csv, rating_max_csv + 1)))]
                else: st.warning("Số sao bắt đầu phải nhỏ hơn hoặc bằng số sao kết thúc."); df_filtered_csv_tab1 = pd.DataFrame(columns=df_upload_csv_tab1.columns)
                if date_range_csv and isinstance(date_range_csv, tuple) and len(date_range_csv) == 2 and not df_filtered_csv_tab1.empty:
                    start_d_csv_obj = pd.to_datetime(date_range_csv[0]); end_d_csv_obj = pd.to_datetime(date_range_csv[1])
                    df_filtered_csv_tab1 = df_filtered_csv_tab1[(df_filtered_csv_tab1["Thoi_Gian_Parsed"] >= start_d_csv_obj) & (df_filtered_csv_tab1["Thoi_Gian_Parsed"] <= end_d_csv_obj + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]
            
            st.write("📄 **Dữ liệu sau lọc (5 dòng đầu):**")
            cols_to_preview = ["Ten_Khach_Hang", "Binh_Luan", "Rating", "Ngay_Dang_Formatted"] + [c for c in df_filtered_csv_tab1.columns if c not in ["Ten_Khach_Hang", "Binh_Luan", "Rating", "Ngay_Dang_Formatted", "Thoi_Gian_Dang", "Thoi_Gian_Parsed"]]
            st.dataframe(df_filtered_csv_tab1[cols_to_preview].head())

            if not df_filtered_csv_tab1.empty:
                if st.button("🚀 Phân tích dữ liệu đã lọc", key="analyze_filtered_csv_tab1_v6_fix"):
                    with st.spinner("Đang phân tích..."):
                        analysis_results_list_tab1 = []
                        comments_ml_tab1 = df_filtered_csv_tab1["Binh_Luan"].astype(str).tolist()
                        svm_preds_tab1 = ["N/A"] * len(comments_ml_tab1); nb_preds_tab1 = ["N/A"] * len(comments_ml_tab1)
                        if st.session_state.svm_trained: svm_preds_tab1 = predict_with_svm(st.session_state.svm_pipeline, comments_ml_tab1)
                        if st.session_state.nb_trained: nb_preds_tab1 = predict_with_naive_bayes(st.session_state.nb_pipeline, comments_ml_tab1)
                        idx_map_tab1 = {orig_idx: new_idx for new_idx, orig_idx in enumerate(df_filtered_csv_tab1.index.tolist())}
                        for orig_idx, row in df_filtered_csv_tab1.iterrows():
                            comment = str(row["Binh_Luan"]) if pd.notna(row["Binh_Luan"]) else ""
                            rating = row["Rating"] # Rating đã được xử lý thành int ở trên
                            is_relevant = True
                            if st.session_state.spam_detector_fitted and comment: is_relevant = st.session_state.spam_detector.check_comment_relevance(comment, 0.05, 2)
                            if not comment.strip(): is_relevant = False
                            ml_idx = idx_map_tab1.get(orig_idx, -1)
                            svm_pred = svm_preds_tab1[ml_idx] if ml_idx != -1 and ml_idx < len(svm_preds_tab1) else "N/A"
                            nb_pred = nb_preds_tab1[ml_idx] if ml_idx != -1 and ml_idx < len(nb_preds_tab1) else "N/A"
                            sa_data = {}
                            if is_relevant:
                                analysis = get_final_sentiment_analysis(comment, rating, svm_pred, nb_pred)
                                sa_data = { "KQ_DanhGia": analysis["final_sentiment_label"], "comment_sentiment_label_rule": analysis["comment_sentiment_label_rule"], "rule_rating_combined_label": analysis["rule_rating_combined_label"], "svm_prediction_label": analysis["svm_prediction_label"], "nb_prediction_label": analysis["nb_prediction_label"], "Diem_BL": analysis["comment_sentiment_score"], "Tu_Khoa": ", ".join([f"{kw[0]}({kw[1]})" for kw in analysis["keywords_detected"]]) or "Không có" }
                            else: sa_data = {"KQ_DanhGia": "Bỏ qua (Ảo)", "comment_sentiment_label_rule": "-", "rule_rating_combined_label": "-", "svm_prediction_label": "-", "nb_prediction_label": "-", "Diem_BL":0, "Tu_Khoa":"Không phân tích"}
                            current_row = {col: row[col] for col in df_filtered_csv_tab1.columns}
                            current_row["Is_Relevant"] = is_relevant; current_row.update(sa_data)
                            analysis_results_list_tab1.append(current_row)
                        df_analyzed_tab1_final = pd.DataFrame(analysis_results_list_tab1)
                        if not df_analyzed_tab1_final.empty: df_analyzed_tab1_final["Phan_Hoi_Goi_Y"] = df_analyzed_tab1_final.apply(lambda r: suggest_response(r["KQ_DanhGia"], r["Ten_Khach_Hang"]) if r["Is_Relevant"] else "Không cần (Ảo)", axis=1)
                    st.success("✅ Phân tích hoàn tất!")
                    st.session_state['df_analyzed_for_history_tab1'] = df_analyzed_tab1_final.copy()
                    display_detailed_analysis_results(df_analyzed_tab1_final, "Kết quả phân tích từ File CSV")
                    if not df_analyzed_tab1_final.empty:
                        st.download_button("📥 Tải KQ CSV", df_analyzed_tab1_final.to_csv(index=False, sep="|").encode('utf-8'), f"final_{generate_safe_filename(uploaded_file_csv_tab1.name)}", "text/csv", key="dl_final_csv_tab1_main_v6_fix")
            else: st.info("Không có dữ liệu phù hợp với bộ lọc.")
        except pd.errors.EmptyDataError: st.error("Lỗi: File CSV rỗng/không đúng định dạng.")
        except Exception as e_csv_tab1: st.error(f"❌ Lỗi xử lý CSV: {e_csv_tab1}"); st.error(traceback.format_exc())
        uploaded_file_csv_tab1.seek(0) # Reset con trỏ file cuối cùng

    else: st.info("📤 Vui lòng tải file CSV để bắt đầu.")

    if 'df_analyzed_for_history_tab1' in st.session_state and not st.session_state.df_analyzed_for_history_tab1.empty:
        df_to_save_hist_tab1 = st.session_state.df_analyzed_for_history_tab1
        st.markdown("---"); st.subheader("💾 Lưu vào lịch sử")
        history_name_csv_tab1 = st.text_input("Nhập tên lần phân tích:", key="hist_name_tab1_input_final_main_v6_fix")
        if st.button("💾 Lưu lịch sử", key="save_hist_tab1_btn_final_main_v6_fix"):
            if history_name_csv_tab1 and history_name_csv_tab1.strip():
                time_range = "N/A"
                if "Ngay_Dang_Formatted" in df_to_save_hist_tab1.columns:
                    time_col = df_to_save_hist_tab1["Ngay_Dang_Formatted"].dropna()
                    if not time_col.empty: time_range = f"{time_col.min()} - {time_col.max()}"
                num_relevant = len(df_to_save_hist_tab1[df_to_save_hist_tab1["Is_Relevant"] == True]) if "Is_Relevant" in df_to_save_hist_tab1.columns else len(df_to_save_hist_tab1)
                add_analysis_history(name=history_name_csv_tab1, num_comments=num_relevant, time_range=time_range, analyzed_date=datetime.now().strftime("%d/%m/%Y"), detail_data=df_to_save_hist_tab1.astype(str).to_dict(orient="records"))
                prod_name_mgmt = history_name_csv_tab1; safe_csv_fn = generate_safe_filename(prod_name_mgmt)
                if not any(p['csv_file'] == safe_csv_fn for p in st.session_state.managed_products):
                    st.session_state.managed_products.append({"name": prod_name_mgmt, "link": "", "image": "https://via.placeholder.com/150?text=CSV", "csv_file": safe_csv_fn})
                    save_managed_products(st.session_state.managed_products, MANAGED_PRODUCTS_FILE)
                    try: df_to_save_hist_tab1.to_csv(os.path.join(COMMENTS_DIR, safe_csv_fn), sep="|", index=False, encoding="utf-8"); st.info(f"Kết quả cũng lưu vào '{safe_csv_fn}'.")
                    except Exception as e_save_mgmt: st.error(f"Lỗi lưu file CSV '{safe_csv_fn}': {e_save_mgmt}")
                st.success(f"Đã lưu '{history_name_csv_tab1}' vào lịch sử!"); del st.session_state['df_analyzed_for_history_tab1']
            else: st.warning("Vui lòng nhập tên cho lần phân tích.")

# --- TAB 2: Phân tích thủ công ---
with tab2:
    st.header(tab_names[1])
    user_comment_manual_tab2 = st.text_area("Nhập bình luận:", height=100, key="manual_comment_v6_fix")
    customer_name_manual_tab2 = st.text_input("Tên khách hàng:", value="Bạn", key="manual_customer_v6_fix")
    manual_rating_tab2_main = st.number_input("Nhập số sao (1-5):", 1, 5, 3, 1, key="manual_rating_v6_fix")
    if st.button("🔍 Phân tích", key="manual_analyze_v6_fix"):
        if user_comment_manual_tab2.strip():
            is_relevant_manual_tab2 = True; relevance_reason_tab2 = "✅ Liên quan."
            if st.session_state.spam_detector_fitted:
                is_relevant_manual_tab2 = st.session_state.spam_detector.check_comment_relevance(user_comment_manual_tab2, 0.05, 1)
                if not is_relevant_manual_tab2: relevance_reason_tab2 = "⚠️ Nghi ngờ ảo."
            st.markdown(f"**Tính liên quan:** {relevance_reason_tab2}"); st.markdown("---")
            svm_pred_manual = "N/A"; nb_pred_manual = "N/A"
            if is_relevant_manual_tab2:
                if st.session_state.svm_trained: svm_pred_manual = predict_with_svm(st.session_state.svm_pipeline, [user_comment_manual_tab2])[0]
                if st.session_state.nb_trained: nb_pred_manual = predict_with_naive_bayes(st.session_state.nb_pipeline, [user_comment_manual_tab2])[0]
            analysis_data_manual_tab2 = {}
            if is_relevant_manual_tab2:
                analysis_obj_manual_tab2 = get_final_sentiment_analysis(user_comment_manual_tab2, manual_rating_tab2_main, svm_pred_manual, nb_pred_manual)
                analysis_data_manual_tab2 = { "Ten_Khach_Hang": customer_name_manual_tab2, "Binh_Luan": user_comment_manual_tab2, "Rating": analysis_obj_manual_tab2['rating_value'], "Is_Relevant": True, "KQ_DanhGia": analysis_obj_manual_tab2["final_sentiment_label"], "comment_sentiment_label_rule": analysis_obj_manual_tab2["comment_sentiment_label_rule"], "rule_rating_combined_label": analysis_obj_manual_tab2["rule_rating_combined_label"], "svm_prediction_label": analysis_obj_manual_tab2["svm_prediction_label"], "nb_prediction_label": analysis_obj_manual_tab2["nb_prediction_label"], "Diem_BL": analysis_obj_manual_tab2["comment_sentiment_score"], "Tu_Khoa": ", ".join([f"{kw[0]}({kw[1]})" for kw in analysis_obj_manual_tab2["keywords_detected"]]) or "Không có", "Phan_Hoi_Goi_Y": suggest_response(analysis_obj_manual_tab2['final_sentiment_label'], customer_name_manual_tab2) }
            else: analysis_data_manual_tab2 = { "Ten_Khach_Hang": customer_name_manual_tab2, "Binh_Luan": user_comment_manual_tab2, "Rating": manual_rating_tab2_main, "Is_Relevant": False, "KQ_DanhGia": "Bỏ qua (Ảo)", "comment_sentiment_label_rule": "-", "rule_rating_combined_label": "-", "svm_prediction_label": "-", "nb_prediction_label": "-", "Diem_BL":0, "Tu_Khoa":"Không phân tích", "Phan_Hoi_Goi_Y": "Không cần phản hồi." }
            display_detailed_analysis_results(pd.DataFrame([analysis_data_manual_tab2]), "Kết quả phân tích thủ công")
        else: st.warning("⚠️ Vui lòng nhập bình luận.")

# --- TAB 4: Quản lý Sản phẩm ---
with tab4:
    st.header(tab_names[2])
    st.subheader("➕ Thêm sản phẩm mới")
    with st.form("add_prod_form_v6_fix", clear_on_submit=True):
        new_name = st.text_input("Tên sản phẩm:", key="add_prod_name_v6_fix")
        new_link = st.text_input("Link sản phẩm (URL):", key="add_prod_link_v6_fix")
        new_img = st.text_input("Link ảnh (URL):", key="add_prod_img_v6_fix")
        if st.form_submit_button("Thêm sản phẩm"):
            if new_name and new_link:
                safe_fn = generate_safe_filename(new_name); csv_fp = os.path.join(COMMENTS_DIR, safe_fn)
                if any(p['csv_file'] == safe_fn for p in st.session_state.managed_products): st.error(f"⚠️ Sản phẩm '{safe_fn}' đã tồn tại.")
                else:
                    st.session_state.managed_products.append({"name": new_name, "link": new_link, "image": new_img or "https://via.placeholder.com/150?text=No+Image", "csv_file": safe_fn}); save_managed_products(st.session_state.managed_products, MANAGED_PRODUCTS_FILE)
                    if not os.path.exists(csv_fp): pd.DataFrame(columns=["Ten_Khach_Hang", "Binh_Luan", "Rating", "Thoi_Gian_Dang", "Ten_San_Pham"]).to_csv(csv_fp, sep="|", index=False, encoding="utf-8")
                    st.success(f"✅ Đã thêm '{new_name}'."); st.rerun()
            else: st.error("⚠️ Tên và Link sản phẩm không được trống.")
    st.subheader("Danh sách sản phẩm")
    if not st.session_state.managed_products: st.info("Chưa có sản phẩm.")
    else:
        if st.button("🔄 Tải lại", key="reload_managed_v6_fix"): st.session_state.managed_products = load_managed_products(MANAGED_PRODUCTS_FILE); st.rerun()
        st.markdown("""<style>.product-card { border: 1px solid #e0e0e0; border-radius: 5px; padding: 10px; margin-bottom: 10px; } .product-info h5 { margin-bottom: 2px !important; } .product-caption { font-size: 0.8em; color: gray;}</style>""", unsafe_allow_html=True)
        for idx, prod_data in enumerate(list(st.session_state.managed_products)):
            csv_fn = prod_data.get("csv_file", "unknown.csv"); csv_fp = os.path.join(COMMENTS_DIR, csv_fn)
            st.markdown(f"<div class='product-card' id='prod-card-item-v6-fix-{idx}'>", unsafe_allow_html=True)
            col_img, col_info = st.columns([1, 3], gap="medium")
            with col_img: img_url = prod_data.get("image", "https://via.placeholder.com/100?text=No+Image"); st.image(img_url if (img_url.startswith("http")) else "https://via.placeholder.com/100?text=Invalid+URL", width=100)
            with col_info: st.markdown(f"<div class='product-info'><h5 style='margin-bottom:2px;'>{prod_data.get('name', 'N/A')}</h5><div class='product-caption'>File: {csv_fn}</div>", unsafe_allow_html=True); prod_link = prod_data.get("link", ""); st.markdown(f"<a href='{prod_link}' target='_blank'>🔗 Xem sản phẩm</a>" if prod_link else "", unsafe_allow_html=True); st.markdown("</div>", unsafe_allow_html=True)
            actions_cols = st.columns([1,1,1], gap="small")
            analyze_cb_key = f"analyze_managed_cb_v6_fix_{idx}"; expander_state_key = f"expander_state_v6_fix_{idx}"
            with actions_cols[0]:
                if os.path.exists(csv_fp):
                    cb_state = st.session_state.get(expander_state_key, False)
                    if st.checkbox("📊 Phân tích", value=cb_state, key=analyze_cb_key) != cb_state: st.session_state[expander_state_key] = not cb_state; st.rerun()
                else: st.caption("File CSV chưa có.")
            with actions_cols[1]:
                prod_link_crawl = prod_data.get("link", "")
                if prod_link_crawl and ("lazada.vn" in prod_link_crawl or "s.lazada.vn" in prod_link_crawl):
                    pages_key = f'crawl_pages_v6_fix_{idx}'; st.session_state.setdefault(pages_key, 2)
                    num_pages = st.number_input("Trang:", 1, 10, st.session_state[pages_key], 1, key=f"num_pages_crawl_v6_fix_{idx}", label_visibility="collapsed")
                    st.session_state[pages_key] = num_pages
                    if st.button(f"📥 Cào & Lưu (SP này)", key=f"crawl_managed_v6_fix_{idx}"):
                        from modules.web_crawler import crawl_lazada_comments_selenium
                        with st.spinner(f"Đang cào {num_pages} trang..."): crawled_list, _ = crawl_lazada_comments_selenium(prod_link_crawl, num_pages)
                        if crawled_list: pd.DataFrame(crawled_list).to_csv(csv_fp, sep="|", index=False, encoding="utf-8"); st.success(f"Đã cào {len(crawled_list)} bình luận vào {csv_fn}"); st.rerun()
                        else: st.warning(f"Không cào được bình luận.")
                else: st.caption("Link SP không phải Lazada.")
            with actions_cols[2]:
                del_key = f"del_managed_v6_fix_{idx}"; confirm_key = f"confirm_del_v6_fix_{idx}"
                if st.button("🗑️ Xóa", key=del_key, type="secondary"): st.session_state[confirm_key] = True; st.rerun()
                if st.session_state.get(confirm_key, False):
                    st.warning(f"Xóa '{prod_data.get('name', 'N/A')}' và file '{csv_fn}'?")
                    col_yes, col_no = st.columns(2)
                    with col_yes:
                        if st.button("✔️ Đồng ý", key=f"confirm_yes_v6_fix_{idx}", type="primary"):
                            st.session_state.managed_products = [p for p in st.session_state.managed_products if p['csv_file'] != csv_fn]; save_managed_products(st.session_state.managed_products, MANAGED_PRODUCTS_FILE)
                            if os.path.exists(csv_fp): os.remove(csv_fp)
                            st.success(f"Đã xóa '{prod_data.get('name', 'N/A')}'."); st.session_state[confirm_key] = False; st.rerun()
                    with col_no:
                        if st.button("✖️ Hủy", key=f"confirm_no_v6_fix_{idx}"): st.session_state[confirm_key] = False; st.rerun()
            if st.session_state.get(expander_state_key, False) and os.path.exists(csv_fp):
                with st.spinner(f"Đang phân tích {prod_data.get('name', 'N/A')}..."):
                    try:
                        df_orig = pd.read_csv(csv_fp, delimiter="|", encoding="utf-8")
                        # Xử lý cột Rating cho df_orig từ Tab Quản lý sản phẩm
                        if "Rating" in df_orig.columns:
                            df_orig["Rating"] = pd.to_numeric(df_orig["Rating"], errors='coerce').fillna(3).astype(int)
                        else:
                            df_orig["Rating"] = 3

                        df_analyzed = pd.DataFrame()
                        if df_orig.empty: st.warning(f"File {csv_fn} rỗng.")
                        elif not {"Binh_Luan", "Rating"}.issubset(df_orig.columns): st.error(f"File {csv_fn} thiếu 'Binh_Luan'/'Rating'.")
                        else:
                            if "Thoi_Gian_Dang" in df_orig.columns: df_orig["Ngay_Dang_Formatted"] = df_orig["Thoi_Gian_Dang"].apply(format_date_string)
                            analysis_list = []
                            comments_ml = df_orig["Binh_Luan"].astype(str).tolist()
                            svm_preds = ["N/A"] * len(comments_ml); nb_preds = ["N/A"] * len(comments_ml)
                            if st.session_state.svm_trained: svm_preds = predict_with_svm(st.session_state.svm_pipeline, comments_ml)
                            if st.session_state.nb_trained: nb_preds = predict_with_naive_bayes(st.session_state.nb_pipeline, comments_ml)
                            idx_map = {orig_idx: new_idx for new_idx, orig_idx in enumerate(df_orig.index.tolist())}
                            for orig_idx, row in df_orig.iterrows():
                                comment = str(row["Binh_Luan"]) if pd.notna(row["Binh_Luan"]) else ""
                                rating = row["Rating"] # Rating đã được xử lý thành int
                                is_relevant = True
                                if st.session_state.spam_detector_fitted and comment: is_relevant = st.session_state.spam_detector.check_comment_relevance(comment,0.05,2)
                                if not comment.strip(): is_relevant = False
                                ml_idx = idx_map.get(orig_idx, -1)
                                svm_pred = svm_preds[ml_idx] if ml_idx != -1 and ml_idx < len(svm_preds) else "N/A"
                                nb_pred = nb_preds[ml_idx] if ml_idx != -1 and ml_idx < len(nb_preds) else "N/A"
                                sa_data = {}
                                if is_relevant:
                                    analysis = get_final_sentiment_analysis(comment, rating, svm_pred, nb_pred)
                                    sa_data = { "KQ_DanhGia": analysis["final_sentiment_label"], "comment_sentiment_label_rule": analysis["comment_sentiment_label_rule"], "rule_rating_combined_label": analysis["rule_rating_combined_label"], "svm_prediction_label": analysis["svm_prediction_label"], "nb_prediction_label": analysis["nb_prediction_label"], "Diem_BL": analysis["comment_sentiment_score"], "Tu_Khoa": ", ".join([f"{kw[0]}({kw[1]})" for kw in analysis["keywords_detected"]]) or "Không có"}
                                else: sa_data = {"KQ_DanhGia": "Bỏ qua (Ảo)", "comment_sentiment_label_rule": "-", "rule_rating_combined_label": "-", "svm_prediction_label": "-", "nb_prediction_label": "-", "Diem_BL":0, "Tu_Khoa":"Không phân tích"}
                                current_row = {col: row.get(col) for col in df_orig.columns}
                                current_row["Is_Relevant"] = is_relevant; current_row.update(sa_data)
                                analysis_list.append(current_row)
                            df_analyzed = pd.DataFrame(analysis_list)
                            if not df_analyzed.empty: df_analyzed["Phan_Hoi_Goi_Y"] = df_analyzed.apply(lambda r: suggest_response(r["KQ_DanhGia"], r.get("Ten_Khach_Hang", "Khách")) if r["Is_Relevant"] else "Không cần", axis=1)
                        st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
                        display_detailed_analysis_results(df_analyzed, f"Kết quả cho: {prod_data.get('name', 'N/A')}")
                        if not df_analyzed.empty: st.download_button("📥 Tải KQ", df_analyzed.to_csv(index=False, sep="|").encode('utf-8'), f"analyzed_{csv_fn}", "text/csv", key=f"dl_an_managed_v6_fix_{idx}")
                    except Exception as e_an_m: st.error(f"Lỗi phân tích: {e_an_m}")
            st.markdown(f"</div>", unsafe_allow_html=True)

with tab5:
    st.header(tab_names[3])
    history = load_analysis_history()
    if not history: st.info("Chưa có lịch sử.")
    else:
        st.session_state.setdefault('show_detail_idx_v6_no_laz', None)
        cols_header = st.columns([3, 1, 2, 2, 1, 1]); headers = ["Tên/Sản phẩm", "Bình luận", "Khoảng TG", "Ngày PA", "Chi tiết", "Xóa"]
        for col, h in zip(cols_header, headers): col.markdown(f"**{h}**")
        for idx, item in enumerate(reversed(history)):
            actual_idx = len(history) - 1 - idx; row_key = f"hist_row_v6_no_laz_{actual_idx}"
            cols_item = st.columns([3, 1, 2, 2, 1, 1])
            cols_item[0].write(item['name']); cols_item[1].write(f"{item['num_comments']}"); cols_item[2].write(item['time_range']); cols_item[3].write(item['analyzed_date'])
            if cols_item[4].button("👁️", key=f"view_v6_no_laz_{row_key}"): st.session_state.show_detail_idx_v6_no_laz = row_key if st.session_state.show_detail_idx_v6_no_laz != row_key else None
            if cols_item[5].button("❌", key=f"del_v6_no_laz_{row_key}"): delete_analysis_history(actual_idx); st.session_state.show_detail_idx_v6_no_laz = None; st.rerun()
            if st.session_state.show_detail_idx_v6_no_laz == row_key:
                st.markdown("<div style='margin-bottom:16px;margin-top:-10px;border-left:4px solid #e0e0e0;padding-left:12px;'>", unsafe_allow_html=True)
                try:
                    df_detail = pd.DataFrame(item['detail_data'])
                    if 'Rating' in df_detail.columns:
                        df_detail['Rating'] = pd.to_numeric(df_detail['Rating'], errors='coerce').fillna(3).astype(int)

                    if "Thoi_Gian_Dang" in df_detail.columns and "Ngay_Dang_Formatted" not in df_detail.columns: df_detail["Ngay_Dang_Formatted"] = df_detail["Thoi_Gian_Dang"].apply(format_date_string)
                    if "KQ_DanhGia" not in df_detail.columns and "Nhan_Cam_Xuc" in df_detail.columns: df_detail["KQ_DanhGia"] = df_detail["Nhan_Cam_Xuc"]
                    elif "KQ_DanhGia" not in df_detail.columns: df_detail["KQ_DanhGia"] = "N/A"
                    display_detailed_analysis_results(df_detail, f"Chi tiết: {item['name']}")
                except Exception as e_df_hist: st.error(f"Lỗi hiển thị chi tiết: {e_df_hist}.")
                st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("---")
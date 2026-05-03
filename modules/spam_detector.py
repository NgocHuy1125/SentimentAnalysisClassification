from sklearn.feature_extraction.text import TfidfVectorizer
from .text_processor import preprocess_text_for_tfidf

class SpamDetector:
    def __init__(self, min_df=1, max_df=0.9, ngram_range=(1,1)):
        self.vectorizer = TfidfVectorizer(
            preprocessor=None,
            tokenizer=lambda text: preprocess_text_for_tfidf(text).split(),
            min_df=min_df, max_df=max_df, ngram_range=ngram_range,
        )
        self.is_fitted = False
        self.vocabulary_size = 0

    def fit(self, corpus_of_comments):
        if not corpus_of_comments:
            print("SpamDetector Cảnh báo: Corpus rỗng, không thể fit TfidfVectorizer.")
            return
        processed_corpus = [preprocess_text_for_tfidf(comment) for comment in corpus_of_comments if isinstance(comment, str) and comment.strip()]
        if not processed_corpus:
            print("SpamDetector Cảnh báo: Corpus rỗng sau tiền xử lý, không thể fit TfidfVectorizer.")
            return

        self.vectorizer.fit(processed_corpus)
        self.is_fitted = True
        self.vocabulary_size = len(self.vectorizer.vocabulary_)
        print(f"SpamDetector (TF-IDF) đã được fit với {self.vocabulary_size} từ trong từ vựng.")

    def _transform_single_comment(self, comment_text):
        processed_comment = preprocess_text_for_tfidf(comment_text)
        if not processed_comment.strip(): return None
        return self.vectorizer.transform([processed_comment])

    def get_tfidf_scores_for_comment(self, comment_text):
        if not self.is_fitted: return {}
        
        tfidf_matrix = self._transform_single_comment(comment_text)
        if tfidf_matrix is None or tfidf_matrix.shape[0] == 0: return {}

        feature_names = self.vectorizer.get_feature_names_out()
        word_scores = {}
        try:
            scores_for_this_comment = tfidf_matrix.toarray()[0]
            for col_idx, score in enumerate(scores_for_this_comment):
                if score > 0 and col_idx < len(feature_names):
                    word_scores[feature_names[col_idx]] = score
        except IndexError:
             print(f"SpamDetector Lỗi Index khi lấy TF-IDF scores cho: {comment_text[:50]}")
             return {}
        return word_scores

    def check_comment_relevance(self, comment_text,
                                tfidf_sum_threshold=0.05,
                                min_meaningful_words_threshold=2):
        if not self.is_fitted:
            return True

        word_scores = self.get_tfidf_scores_for_comment(comment_text)

        if not word_scores:
            return False

        sum_tfidf = sum(word_scores.values())
        num_meaningful_words = len(word_scores)
        
        result = sum_tfidf >= tfidf_sum_threshold and num_meaningful_words >= min_meaningful_words_threshold
        return result
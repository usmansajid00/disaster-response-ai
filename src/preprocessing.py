import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

# Ensure resources exist
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')

class TextCleaner(BaseEstimator, TransformerMixin):
    """
    Custom Transformer for cleaning text data within a Scikit-Learn pipeline.
    Inherits from BaseEstimator to be compatible with GridSearchCV.
    """
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        # Apply clean function to every tweet in the Series
        return X.apply(self._clean_text)

    def _clean_text(self, text):
        # 1. Lowercase
        text = str(text).lower()
        # 2. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # 3. Remove User @ references and '#' from hashtags
        text = re.sub(r'\@\w+|\#', '', text)
        # 4. Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        # 5. Tokenize & Lemmatize
        tokens = text.split()
        filtered_tokens = [
            self.lemmatizer.lemmatize(w) 
            for w in tokens 
            if w not in self.stop_words
        ]
        return " ".join(filtered_tokens)
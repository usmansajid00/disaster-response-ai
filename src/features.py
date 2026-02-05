import pandas as pd
import re
from sklearn.base import BaseEstimator, TransformerMixin

class MetaFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts statistical features from raw text to augment NLP vectors.
    Features: Word Count, Character Count, Hashtag Count, Mention Count.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        data = pd.DataFrame()
        
        # Feature 1: Word Count
        data['word_count'] = X.apply(lambda x: len(str(x).split()))
        
        # Feature 2: Unique Word Count
        data['unique_word_count'] = X.apply(lambda x: len(set(str(x).split())))
        
        # Feature 3: URL Count
        data['url_count'] = X.apply(lambda x: len(re.findall(r'http\S+', str(x))))
        
        # Feature 4: Mean Word Length
        data['mean_word_length'] = X.apply(
            lambda x: sum(len(w) for w in str(x).split()) / len(str(x).split()) 
            if len(str(x).split()) > 0 else 0
        )
        
        return data.values  # Return numpy array for the pipeline
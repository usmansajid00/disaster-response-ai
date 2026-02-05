# Software Design Document: Disaster Response Intelligence System (DRIS)

## 1. Executive Summary

The Disaster Response Intelligence System (DRIS) is an NLP-driven machine learning pipeline designed to automatically classify real-time social media streams (Twitter) during emergency events. The system filters noise by distinguishing between legitimate disaster reports (e.g., "Fire at the metro station") and metaphorical usage of disaster terminology (e.g., "This mixtape is on fire").

## 2. System Architecture

The system follows a modular micro-service pattern for the training pipeline:

### 2.1 Data Flow

1.  **Ingestion Layer:** Loads raw CSV data containing tweet text and keyword metadata.
2.  **Preprocessing Layer:**
    - _Text Normalization:_ Lowercasing, regex stripping of URLs/Handles.
    - _Linguistic Cleaning:_ Stopword removal and WordNet Lemmatization.
3.  **Feature Engineering Layer (Parallel Processing):**
    - _Branch A (Semantic):_ TF-IDF Vectorization (N-grams 1-2) to capture context.
    - _Branch B (Statistical):_ Custom extraction of meta-features:
      - Tweet Length
      - Number of Hashtags
      - Number of Mentions
      - Presence of URLs
4.  **Modeling Layer:**
    - Uses a `GradientBoostingClassifier` (ensemble method) for high predictive performance.
    - Optimized via `GridSearchCV` with 3-fold Cross-Validation.

## 3. Technical Stack

- **Runtime:** Python 3.9+
- **Core ML:** Scikit-Learn (Pipeline, ColumnTransformer, GradientBoosting)
- **NLP:** NLTK (Corpus management, Lemmatization)
- **Data Manipulation:** Pandas/Numpy
- **Serialization:** Joblib

## 4. Performance Metrics

Primary optimization metric is **F1-Score** (harmonic mean of precision and recall) rather than pure accuracy, as False Negatives in a disaster context are critical failures.

## 5. Future Scope

- Integration with Twitter Firehose API for real-time streaming.
- Deployment as a REST API using FastAPI.
- Containerization via Docker.

"""
Configuration settings for the IR system.
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
INDICES_DIR = os.path.join(PROJECT_DIR, 'indices')
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results')

# Data files
ARTICLES_CSV = os.path.join(PROJECT_DIR, 'Articles.csv')
TEST_QUERIES_JSON = os.path.join(DATA_DIR, 'test_queries.json')

# Index files
INVERTED_INDEX_FILE = os.path.join(INDICES_DIR, 'inverted_index.pkl')
TFIDF_INDEX_FILE = os.path.join(INDICES_DIR, 'tfidf_index.pkl')
BM25_INDEX_FILE = os.path.join(INDICES_DIR, 'bm25_index.pkl')
METADATA_FILE = os.path.join(INDICES_DIR, 'metadata.pkl')

# Preprocessing settings
PREPROCESSING = {
    'lowercase': True,
    'remove_punctuation': True,
    'remove_stopwords': True,
    'stemming': True,
    'min_word_length': 2,
    'remove_numbers': False,  # Keep numbers as they might be relevant in news
}

# Retrieval settings
RETRIEVAL = {
    'bm25_k1': 1.5,  # Term frequency saturation parameter
    'bm25_b': 0.75,  # Length normalization parameter
    'default_top_k': 10,
    'max_results': 100,
}

# Hybrid retrieval weights
HYBRID_WEIGHTS = {
    'boolean': 0.15,
    'tfidf': 0.35,
    'bm25': 0.50,
}

# Evaluation settings
EVALUATION = {
    'metrics': ['precision', 'recall', 'f1', 'map', 'ndcg'],
    'k_values': [5, 10, 20],
    'benchmark_queries': 100,
}

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

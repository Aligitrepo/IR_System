# Information Retrieval System

A complete, local Information Retrieval (IR) system implementing multiple retrieval strategies for searching through 2,692 news articles.

## 📊 Dataset

- **Source**: Articles.csv (2,692 documents, ~5MB)
- **Categories**: Sports (52%), Business (48%)
- **Fields**: Article, Date, Heading, NewsType

## 🎯 Features

### Retrieval Methods
1. **Boolean Retrieval** - Fast exact matching with AND/OR/NOT operations
2. **TF-IDF** - Classic vector space model with cosine similarity
3. **BM25** - State-of-the-art probabilistic ranking
4. **Hybrid** - Combines all methods with weighted fusion

### Key Capabilities
- ✅ Advanced text preprocessing (tokenization, stemming, stopword removal)
- ✅ Multiple indexing strategies (inverted index, TF-IDF, BM25)
- ✅ Comprehensive evaluation metrics (P@K, R@K, F1, MAP, NDCG)
- ✅ Performance benchmarking (query time, memory usage, throughput)
- ✅ Interactive CLI and batch processing
- ✅ Fully local - no cloud dependencies

## 🚀 Quick Start

### Installation

```bash
# Clone or download the repository
cd assign_3

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

### Build Indices

```bash
# Build all indices from scratch (takes ~2-3 minutes)
python main.py --build
```

This will:
- Load and preprocess 2,692 documents
- Build inverted index, TF-IDF index, and BM25 index
- Save indices to `indices/` directory (~25 MB)

### Search

#### Single Query
```bash
# Search using hybrid method (default)
python main.py --query "hong kong stock market"

# Use specific retrieval method
python main.py --query "cricket match" --method bm25 --top-k 5
```

#### Interactive Mode
```bash
python main.py --interactive
```

Commands in interactive mode:
- Enter any query to search
- `method <name>` - Change retrieval method (boolean/tfidf/bm25/hybrid)
- `top <k>` - Change number of results
- `help` - Show help
- `quit` - Exit

### Evaluation

```bash
# Run comprehensive evaluation
python main.py --evaluate

# Run performance benchmark
python main.py --benchmark
```

## 📁 Project Structure

```
assign_3/
├── Articles.csv                 # Dataset
├── main.py                      # Main application
├── requirements.txt             # Dependencies
├── generate_test_queries.py     # Test query generator
├── explore_data.py             # Data exploration script
│
├── src/                        # Source code
│   ├── config.py               # Configuration settings
│   ├── preprocessing.py        # Text preprocessing
│   ├── indexing.py            # Index building (Boolean, TF-IDF, BM25)
│   ├── retrieval.py           # Retrieval engines
│   ├── evaluation.py          # Evaluation metrics
│   ├── query_interface.py     # Interactive CLI
│   ├── visualization.py       # Result visualization
│   └── utils.py               # Utility functions
│
├── data/                       # Data files
│   └── test_queries.json      # Test queries for evaluation
│
├── indices/                    # Saved indices (generated)
│   ├── inverted_index.pkl
│   ├── tfidf_index.pkl
│   ├── bm25_index.pkl
│   └── metadata.pkl
│
├── results/                    # Evaluation results (generated)
│   └── evaluation_report.json
│
└── docs/                       # Documentation
    └── technical_report.md     # Technical report
```

## 🔧 Configuration

Edit `src/config.py` to customize:

### Preprocessing
```python
PREPROCESSING = {
    'lowercase': True,
    'remove_punctuation': True,
    'remove_stopwords': True,
    'stemming': True,
    'min_word_length': 2,
    'remove_numbers': False,
}
```

### Retrieval
```python
RETRIEVAL = {
    'bm25_k1': 1.5,      # Term frequency saturation
    'bm25_b': 0.75,      # Length normalization
    'default_top_k': 10,
}
```

### Hybrid Weights
```python
HYBRID_WEIGHTS = {
    'boolean': 0.15,
    'tfidf': 0.35,
    'bm25': 0.50,
}
```

## 📈 Performance

Based on benchmarking with 100 queries:

| Metric | Value |
|--------|-------|
| Average Query Time | ~25 ms |
| Median Query Time | ~23 ms |
| Throughput | ~39 queries/second |
| Memory Usage | ~325 MB |
| Index Size | ~25 MB |

## 🧪 Evaluation Results

Method comparison on test queries:

| Method | MAP | Avg Query Time (ms) |
|--------|-----|---------------------|
| Boolean | 0.1014 | 9.34 |
| TF-IDF | 0.4227 | 11.87 |
| **BM25** | **0.7389** | **4.77** |
| Hybrid | 0.4776 | 18.92 |

**BM25 is the best performer** with 74% average precision and fastest query time!

## 🛠️ Advanced Usage

### Batch Processing

Create a file with queries (one per line) and process them:

```python
from src.query_interface import batch_search
from main import load_system

system = load_system()
batch_search(system, 'queries.txt', 'results.json', method='hybrid')
```

### Programmatic Access

```python
from main import load_system

# Load the system
system = load_system()

# Search
results = system.search("cricket match", method='hybrid', top_k=10)

# Access results
for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Heading: {result['heading']}")
    print(f"Type: {result['type']}")
    print()
```

### Custom Evaluation

```python
from main import load_system

system = load_system()

# Define test queries
test_queries = [
    {
        'query': 'hong kong stocks',
        'relevant_docs': [0, 15, 23]  # Known relevant doc IDs
    }
]

# Run evaluation
report = system.run_evaluation(test_queries, 'my_results.json')
print(f"MAP: {report['method_comparison']['hybrid']['mean_average_precision']:.4f}")
```

## 📚 Dependencies

- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **nltk** - Natural language processing
- **scikit-learn** - TF-IDF and metrics
- **rank-bm25** - BM25 implementation
- **matplotlib, seaborn** - Visualization
- **tqdm** - Progress bars
- **psutil** - Performance monitoring

## 🔍 System Architecture

The system follows a modular pipeline architecture:

1. **Data Loading** → Load Articles.csv
2. **Preprocessing** → Tokenization, stemming, stopword removal
3. **Indexing** → Build inverted index, TF-IDF, BM25
4. **Query Processing** → Preprocess query
5. **Retrieval** → Search using selected method(s)
6. **Ranking** → Score and rank results
7. **Presentation** → Format and display results

## 📝 Technical Details

### Preprocessing Pipeline
- Lowercasing for case-insensitive matching
- Tokenization using NLTK word_tokenize
- Stopword removal (English stopwords)
- Porter Stemmer for word normalization
- Punctuation handling and cleanup

### Indexing
- **Inverted Index**: `{term: {doc_id: [positions]}}`
- **TF-IDF**: Sparse document-term matrix with sklearn
- **BM25**: Optimized with k1=1.5, b=0.75

### Retrieval
- **Boolean**: Set operations (AND/OR/NOT)
- **TF-IDF**: Cosine similarity ranking
- **BM25**: Probabilistic scoring
- **Hybrid**: Weighted score fusion with normalization

## 🎓 Academic Use

This system was developed for an Information Retrieval course assignment. Key features for academic evaluation:

- ✅ Fully reproducible
- ✅ Well-documented code
- ✅ Comprehensive evaluation
- ✅ Multiple retrieval strategies
- ✅ Performance benchmarking
- ✅ No cloud dependencies

## 📄 License

This project is for academic purposes.

## 👤 Author

Created for IR Assignment 3

## 🙏 Acknowledgments

- NLTK for NLP tools
- scikit-learn for TF-IDF
- rank-bm25 library for BM25 implementation
- Course materials and lectures

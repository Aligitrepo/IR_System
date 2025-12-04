"""
Indexing module for the IR system.
Implements inverted index, TF-IDF, and BM25 indexing.
"""
import math
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi

from config import RETRIEVAL, INVERTED_INDEX_FILE, TFIDF_INDEX_FILE, BM25_INDEX_FILE, METADATA_FILE
from utils import setup_logging, save_pickle, load_pickle, timer

logger = setup_logging(__name__)


class InvertedIndex:
    """Inverted index for Boolean retrieval."""
    
    def __init__(self):
        """Initialize the inverted index."""
        self.index = defaultdict(lambda: defaultdict(list))  # {term: {doc_id: [positions]}}
        self.doc_count = 0
        self.term_doc_freq = defaultdict(int)  # Document frequency for each term
    
    @timer
    def build(self, documents: List[dict]) -> None:
        """
        Build inverted index from documents.
        
        Args:
            documents: List of preprocessed documents
        """
        logger.info(f"Building inverted index for {len(documents)} documents...")
        
        for doc in documents:
            doc_id = doc['doc_id']
            tokens = doc['tokens']
            
            # Track term positions
            for position, term in enumerate(tokens):
                self.index[term][doc_id].append(position)
            
            # Update document frequency
            unique_terms = set(tokens)
            for term in unique_terms:
                self.term_doc_freq[term] += 1
        
        self.doc_count = len(documents)
        logger.info(f"Inverted index built: {len(self.index)} unique terms")
    
    def get_postings(self, term: str) -> Dict[int, List[int]]:
        """
        Get posting list for a term.
        
        Args:
            term: Search term
        
        Returns:
            Dictionary mapping doc_id to position list
        """
        return dict(self.index.get(term, {}))
    
    def get_doc_frequency(self, term: str) -> int:
        """Get document frequency for a term."""
        return self.term_doc_freq.get(term, 0)
    
    def search_term(self, term: str) -> Set[int]:
        """
        Search for documents containing a term.
        
        Args:
            term: Search term
        
        Returns:
            Set of document IDs
        """
        return set(self.index.get(term, {}).keys())
    
    def search_and(self, terms: List[str]) -> Set[int]:
        """Boolean AND search."""
        if not terms:
            return set()
        
        result = self.search_term(terms[0])
        for term in terms[1:]:
            result &= self.search_term(term)
        return result
    
    def search_or(self, terms: List[str]) -> Set[int]:
        """Boolean OR search."""
        result = set()
        for term in terms:
            result |= self.search_term(term)
        return result
    
    def search_not(self, include_terms: List[str], exclude_terms: List[str]) -> Set[int]:
        """Boolean NOT search."""
        include = self.search_or(include_terms) if include_terms else set(range(self.doc_count))
        exclude = self.search_or(exclude_terms) if exclude_terms else set()
        return include - exclude
    
    def search_phrase(self, terms: List[str]) -> Set[int]:
        """
        Phrase search - terms must appear consecutively.
        
        Args:
            terms: List of terms in order
        
        Returns:
            Set of document IDs containing the phrase
        """
        if not terms:
            return set()
        
        # Get documents containing all terms
        candidate_docs = self.search_and(terms)
        
        # Check for consecutive positions
        result = set()
        for doc_id in candidate_docs:
            # Get positions for first term
            first_positions = self.index[terms[0]][doc_id]
            
            for start_pos in first_positions:
                # Check if subsequent terms appear at consecutive positions
                match = True
                for i, term in enumerate(terms[1:], 1):
                    expected_pos = start_pos + i
                    if expected_pos not in self.index[term][doc_id]:
                        match = False
                        break
                
                if match:
                    result.add(doc_id)
                    break
        
        return result
    
    def save(self, filepath: str = INVERTED_INDEX_FILE) -> None:
        """Save index to file."""
        data = {
            'index': dict(self.index),
            'doc_count': self.doc_count,
            'term_doc_freq': dict(self.term_doc_freq),
        }
        save_pickle(data, filepath)
    
    def load(self, filepath: str = INVERTED_INDEX_FILE) -> None:
        """Load index from file."""
        data = load_pickle(filepath)
        self.index = defaultdict(lambda: defaultdict(list), data['index'])
        self.doc_count = data['doc_count']
        self.term_doc_freq = defaultdict(int, data['term_doc_freq'])


class TFIDFIndex:
    """TF-IDF index using scikit-learn."""
    
    def __init__(self):
        """Initialize TF-IDF index."""
        self.vectorizer = None
        self.tfidf_matrix = None
        self.feature_names = None
        self.doc_count = 0
    
    @timer
    def build(self, documents: List[dict]) -> None:
        """
        Build TF-IDF index from documents.
        
        Args:
            documents: List of preprocessed documents
        """
        logger.info(f"Building TF-IDF index for {len(documents)} documents...")
        
        # Convert tokens back to strings for TfidfVectorizer
        corpus = [' '.join(doc['tokens']) for doc in documents]
        
        # Create TF-IDF matrix
        self.vectorizer = TfidfVectorizer(
            lowercase=False,  # Already preprocessed
            token_pattern=r'(?u)\b\w+\b',
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.doc_count = len(documents)
        
        logger.info(f"TF-IDF index built: {self.tfidf_matrix.shape}")
    
    def transform_query(self, query_tokens: List[str]) -> np.ndarray:
        """
        Transform query to TF-IDF vector.
        
        Args:
            query_tokens: Preprocessed query tokens
        
        Returns:
            TF-IDF vector
        """
        query_str = ' '.join(query_tokens)
        return self.vectorizer.transform([query_str])
    
    def save(self, filepath: str = TFIDF_INDEX_FILE) -> None:
        """Save index to file."""
        data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'feature_names': self.feature_names,
            'doc_count': self.doc_count,
        }
        save_pickle(data, filepath)
    
    def load(self, filepath: str = TFIDF_INDEX_FILE) -> None:
        """Load index from file."""
        data = load_pickle(filepath)
        self.vectorizer = data['vectorizer']
        self.tfidf_matrix = data['tfidf_matrix']
        self.feature_names = data['feature_names']
        self.doc_count = data['doc_count']


class BM25Index:
    """BM25 index using rank-bm25 library."""
    
    def __init__(self, k1: float = None, b: float = None):
        """
        Initialize BM25 index.
        
        Args:
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1 or RETRIEVAL['bm25_k1']
        self.b = b or RETRIEVAL['bm25_b']
        self.bm25 = None
        self.corpus = None
        self.doc_count = 0
    
    @timer
    def build(self, documents: List[dict]) -> None:
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of preprocessed documents
        """
        logger.info(f"Building BM25 index for {len(documents)} documents...")
        
        # Extract tokenized corpus
        self.corpus = [doc['tokens'] for doc in documents]
        
        # Create BM25 index
        self.bm25 = BM25Okapi(self.corpus, k1=self.k1, b=self.b)
        self.doc_count = len(documents)
        
        logger.info(f"BM25 index built for {self.doc_count} documents")
    
    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        """
        Get BM25 scores for a query.
        
        Args:
            query_tokens: Preprocessed query tokens
        
        Returns:
            Array of BM25 scores for each document
        """
        return self.bm25.get_scores(query_tokens)
    
    def save(self, filepath: str = BM25_INDEX_FILE) -> None:
        """Save index to file."""
        data = {
            'bm25': self.bm25,
            'corpus': self.corpus,
            'doc_count': self.doc_count,
            'k1': self.k1,
            'b': self.b,
        }
        save_pickle(data, filepath)
    
    def load(self, filepath: str = BM25_INDEX_FILE) -> None:
        """Load index from file."""
        data = load_pickle(filepath)
        self.bm25 = data['bm25']
        self.corpus = data['corpus']
        self.doc_count = data['doc_count']
        self.k1 = data['k1']
        self.b = data['b']


class IndexManager:
    """Manages all indices and metadata."""
    
    def __init__(self):
        """Initialize index manager."""
        self.inverted_index = InvertedIndex()
        self.tfidf_index = TFIDFIndex()
        self.bm25_index = BM25Index()
        self.documents = []  # Store original documents
        self.metadata = {}
    
    @timer
    def build_all(self, documents: List[dict]) -> None:
        """
        Build all indices.
        
        Args:
            documents: List of preprocessed documents
        """
        logger.info("Building all indices...")
        
        self.documents = documents
        
        # Build indices
        self.inverted_index.build(documents)
        self.tfidf_index.build(documents)
        self.bm25_index.build(documents)
        
        # Store metadata
        self.metadata = {
            'doc_count': len(documents),
            'vocab_size': len(self.inverted_index.index),
            'avg_doc_length': np.mean([doc['token_count'] for doc in documents]),
        }
        
        logger.info(f"All indices built. Metadata: {self.metadata}")
    
    def save_all(self) -> None:
        """Save all indices to disk."""
        logger.info("Saving all indices...")
        self.inverted_index.save()
        self.tfidf_index.save()
        self.bm25_index.save()
        save_pickle({'documents': self.documents, 'metadata': self.metadata}, METADATA_FILE)
        logger.info("All indices saved")
    
    def load_all(self) -> None:
        """Load all indices from disk."""
        logger.info("Loading all indices...")
        self.inverted_index.load()
        self.tfidf_index.load()
        self.bm25_index.load()
        data = load_pickle(METADATA_FILE)
        self.documents = data['documents']
        self.metadata = data['metadata']
        logger.info("All indices loaded")
    
    def get_document(self, doc_id: int) -> dict:
        """Get document by ID."""
        return self.documents[doc_id]


if __name__ == "__main__":
    # Test indexing
    from preprocessing import TextPreprocessor
    
    preprocessor = TextPreprocessor()
    
    # Sample documents
    docs = [
        {'doc_id': 0, 'Article': 'Hong Kong stocks opened lower today.', 'Heading': 'Stock Market News'},
        {'doc_id': 1, 'Article': 'Cricket match between Pakistan and India.', 'Heading': 'Sports Update'},
    ]
    
    # Preprocess
    processed_docs = [preprocessor.preprocess_document(doc) for doc in docs]
    
    # Build indices
    manager = IndexManager()
    manager.build_all(processed_docs)
    
    print(f"Metadata: {manager.metadata}")

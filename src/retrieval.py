"""
Retrieval module for the IR system.
Implements Boolean, TF-IDF, BM25, and hybrid retrieval.
"""
from typing import List, Dict, Set, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import RETRIEVAL, HYBRID_WEIGHTS
from indexing import IndexManager
from preprocessing import TextPreprocessor
from utils import setup_logging, timer

logger = setup_logging(__name__)


class BaseRetriever:
    """Base class for all retrievers."""
    
    def __init__(self, index_manager: IndexManager, preprocessor: TextPreprocessor):
        """
        Initialize retriever.
        
        Args:
            index_manager: Index manager instance
            preprocessor: Text preprocessor instance
        """
        self.index_manager = index_manager
        self.preprocessor = preprocessor
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search for documents matching the query.
        
        Args:
            query: Search query
            top_k: Number of top results to return
        
        Returns:
            List of result dictionaries
        """
        raise NotImplementedError


class BooleanRetriever(BaseRetriever):
    """Boolean retrieval using inverted index."""
    
    @timer
    def search(self, query: str, top_k: int = 10, mode: str = 'AND') -> List[Dict]:
        """
        Boolean search.
        
        Args:
            query: Search query
            top_k: Number of results
            mode: 'AND', 'OR', or 'PHRASE'
        
        Returns:
            List of matching documents
        """
        # Preprocess query
        query_tokens = self.preprocessor.preprocess_query(query)
        
        if not query_tokens:
            return []
        
        # Get matching document IDs
        if mode == 'AND':
            doc_ids = self.index_manager.inverted_index.search_and(query_tokens)
        elif mode == 'OR':
            doc_ids = self.index_manager.inverted_index.search_or(query_tokens)
        elif mode == 'PHRASE':
            doc_ids = self.index_manager.inverted_index.search_phrase(query_tokens)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Convert to list and limit results
        doc_ids = list(doc_ids)[:top_k]
        
        # Format results (Boolean search returns binary scores)
        results = []
        for doc_id in doc_ids:
            doc = self.index_manager.get_document(doc_id)
            results.append({
                'doc_id': doc_id,
                'score': 1.0,  # Binary relevance
                'content': doc['original_article'],
                'heading': doc['original_heading'],
                'date': doc['date'],
                'type': doc['news_type'],
            })
        
        return results


class TFIDFRetriever(BaseRetriever):
    """TF-IDF retrieval with cosine similarity."""
    
    @timer
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        TF-IDF search with cosine similarity.
        
        Args:
            query: Search query
            top_k: Number of top results
        
        Returns:
            List of ranked documents
        """
        # Preprocess query
        query_tokens = self.preprocessor.preprocess_query(query)
        
        if not query_tokens:
            return []
        
        # Transform query to TF-IDF vector
        query_vector = self.index_manager.tfidf_index.transform_query(query_tokens)
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_vector, self.index_manager.tfidf_index.tfidf_matrix)
        scores = similarities[0]
        
        # Get top-k documents
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Format results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include documents with non-zero similarity
                doc = self.index_manager.get_document(idx)
                results.append({
                    'doc_id': idx,
                    'score': float(scores[idx]),
                    'content': doc['original_article'],
                    'heading': doc['original_heading'],
                    'date': doc['date'],
                    'type': doc['news_type'],
                })
        
        return results


class BM25Retriever(BaseRetriever):
    """BM25 retrieval."""
    
    @timer
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        BM25 search.
        
        Args:
            query: Search query
            top_k: Number of top results
        
        Returns:
            List of ranked documents
        """
        # Preprocess query
        query_tokens = self.preprocessor.preprocess_query(query)
        
        if not query_tokens:
            return []
        
        # Get BM25 scores
        scores = self.index_manager.bm25_index.get_scores(query_tokens)
        
        # Get top-k documents
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Format results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include documents with positive scores
                doc = self.index_manager.get_document(idx)
                results.append({
                    'doc_id': idx,
                    'score': float(scores[idx]),
                    'content': doc['original_article'],
                    'heading': doc['original_heading'],
                    'date': doc['date'],
                    'type': doc['news_type'],
                })
        
        return results


class HybridRetriever(BaseRetriever):
    """Hybrid retrieval combining multiple methods."""
    
    def __init__(self, index_manager: IndexManager, preprocessor: TextPreprocessor, 
                 weights: Dict[str, float] = None):
        """
        Initialize hybrid retriever.
        
        Args:
            index_manager: Index manager instance
            preprocessor: Text preprocessor instance
            weights: Dictionary of weights for each method
        """
        super().__init__(index_manager, preprocessor)
        self.weights = weights or HYBRID_WEIGHTS
        
        # Initialize individual retrievers
        self.boolean_retriever = BooleanRetriever(index_manager, preprocessor)
        self.tfidf_retriever = TFIDFRetriever(index_manager, preprocessor)
        self.bm25_retriever = BM25Retriever(index_manager, preprocessor)
    
    def _normalize_scores(self, results: List[Dict]) -> List[Dict]:
        """
        Normalize scores to [0, 1] range.
        
        Args:
            results: List of results with scores
        
        Returns:
            Results with normalized scores
        """
        if not results:
            return results
        
        scores = [r['score'] for r in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            # All scores are the same
            for r in results:
                r['normalized_score'] = 1.0
        else:
            for r in results:
                r['normalized_score'] = (r['score'] - min_score) / (max_score - min_score)
        
        return results
    
    @timer
    def search(self, query: str, top_k: int = 10, max_candidates: int = 100) -> List[Dict]:
        """
        Hybrid search combining multiple retrieval methods.
        
        Args:
            query: Search query
            top_k: Number of top results
            max_candidates: Maximum candidates to retrieve from each method
        
        Returns:
            List of ranked documents
        """
        # Get results from each retriever
        boolean_results = self.boolean_retriever.search(query, top_k=max_candidates, mode='OR')
        tfidf_results = self.tfidf_retriever.search(query, top_k=max_candidates)
        bm25_results = self.bm25_retriever.search(query, top_k=max_candidates)
        
        # Normalize scores
        boolean_results = self._normalize_scores(boolean_results)
        tfidf_results = self._normalize_scores(tfidf_results)
        bm25_results = self._normalize_scores(bm25_results)
        
        # Combine scores
        combined_scores = {}
        
        # Add Boolean scores
        for result in boolean_results:
            doc_id = result['doc_id']
            combined_scores[doc_id] = {
                'score': result['normalized_score'] * self.weights['boolean'],
                'doc': result,
            }
        
        # Add TF-IDF scores
        for result in tfidf_results:
            doc_id = result['doc_id']
            if doc_id in combined_scores:
                combined_scores[doc_id]['score'] += result['normalized_score'] * self.weights['tfidf']
            else:
                combined_scores[doc_id] = {
                    'score': result['normalized_score'] * self.weights['tfidf'],
                    'doc': result,
                }
        
        # Add BM25 scores
        for result in bm25_results:
            doc_id = result['doc_id']
            if doc_id in combined_scores:
                combined_scores[doc_id]['score'] += result['normalized_score'] * self.weights['bm25']
            else:
                combined_scores[doc_id] = {
                    'score': result['normalized_score'] * self.weights['bm25'],
                    'doc': result,
                }
        
        # Sort by combined score
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1]['score'], reverse=True)
        
        # Format final results
        final_results = []
        for doc_id, data in sorted_results[:top_k]:
            result = data['doc'].copy()
            result['score'] = data['score']
            final_results.append(result)
        
        return final_results


class RetrievalEngine:
    """Main retrieval engine managing all retrieval methods."""
    
    def __init__(self, index_manager: IndexManager = None, preprocessor: TextPreprocessor = None):
        """
        Initialize retrieval engine.
        
        Args:
            index_manager: Index manager instance (will create if None)
            preprocessor: Text preprocessor instance (will create if None)
        """
        self.index_manager = index_manager or IndexManager()
        self.preprocessor = preprocessor or TextPreprocessor()
        
        # Initialize retrievers
        self.boolean_retriever = BooleanRetriever(self.index_manager, self.preprocessor)
        self.tfidf_retriever = TFIDFRetriever(self.index_manager, self.preprocessor)
        self.bm25_retriever = BM25Retriever(self.index_manager, self.preprocessor)
        self.hybrid_retriever = HybridRetriever(self.index_manager, self.preprocessor)
        
        logger.info("RetrievalEngine initialized")
    
    def search(self, query: str, method: str = 'hybrid', top_k: int = None) -> List[Dict]:
        """
        Search using specified method.
        
        Args:
            query: Search query
            method: 'boolean', 'tfidf', 'bm25', or 'hybrid'
            top_k: Number of results (uses default if None)
        
        Returns:
            List of ranked documents
        """
        top_k = top_k or RETRIEVAL['default_top_k']
        
        if method == 'boolean':
            return self.boolean_retriever.search(query, top_k)
        elif method == 'tfidf':
            return self.tfidf_retriever.search(query, top_k)
        elif method == 'bm25':
            return self.bm25_retriever.search(query, top_k)
        elif method == 'hybrid':
            return self.hybrid_retriever.search(query, top_k)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def load_indices(self) -> None:
        """Load pre-built indices from disk."""
        self.index_manager.load_all()
        logger.info("Indices loaded successfully")


if __name__ == "__main__":
    # Test retrieval
    from preprocessing import TextPreprocessor
    import pandas as pd
    
    # Load data
    df = pd.read_csv('../Articles.csv', encoding='latin-1')
    df['doc_id'] = range(len(df))
    
    # Preprocess
    preprocessor = TextPreprocessor()
    docs = [preprocessor.preprocess_document(row.to_dict()) for _, row in df.head(100).iterrows()]
    
    # Build indices
    index_manager = IndexManager()
    index_manager.build_all(docs)
    
    # Test retrieval
    engine = RetrievalEngine(index_manager, preprocessor)
    
    query = "hong kong stock market"
    results = engine.search(query, method='hybrid', top_k=5)
    
    print(f"\nQuery: {query}")
    print(f"Found {len(results)} results\n")
    
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Heading: {result['heading']}")
        print(f"   Type: {result['type']}\n")

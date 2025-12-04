"""
Evaluation module for the IR system.
Implements precision, recall, F1, MAP, NDCG, and performance metrics.
"""
import time
import psutil
import os
from typing import List, Dict, Set, Tuple
import numpy as np
from collections import defaultdict

from config import EVALUATION
from utils import setup_logging, save_json

logger = setup_logging(__name__)


class EvaluationMetrics:
    """Calculate IR evaluation metrics."""
    
    @staticmethod
    def precision_at_k(retrieved: List[int], relevant: Set[int], k: int) -> float:
        """
        Calculate Precision@K.
        
        Args:
            retrieved: List of retrieved document IDs (in rank order)
            relevant: Set of relevant document IDs
            k: Cutoff rank
        
        Returns:
            Precision@K score
        """
        if k == 0 or not retrieved:
            return 0.0
        
        retrieved_at_k = retrieved[:k]
        relevant_retrieved = len(set(retrieved_at_k) & relevant)
        
        return relevant_retrieved / k
    
    @staticmethod
    def recall_at_k(retrieved: List[int], relevant: Set[int], k: int) -> float:
        """
        Calculate Recall@K.
        
        Args:
            retrieved: List of retrieved document IDs (in rank order)
            relevant: Set of relevant document IDs
            k: Cutoff rank
        
        Returns:
            Recall@K score
        """
        if not relevant or not retrieved:
            return 0.0
        
        retrieved_at_k = retrieved[:k]
        relevant_retrieved = len(set(retrieved_at_k) & relevant)
        
        return relevant_retrieved / len(relevant)
    
    @staticmethod
    def f1_score(precision: float, recall: float) -> float:
        """
        Calculate F1 score.
        
        Args:
            precision: Precision value
            recall: Recall value
        
        Returns:
            F1 score
        """
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def average_precision(retrieved: List[int], relevant: Set[int]) -> float:
        """
        Calculate Average Precision (AP).
        
        Args:
            retrieved: List of retrieved document IDs (in rank order)
            relevant: Set of relevant document IDs
        
        Returns:
            Average Precision score
        """
        if not relevant or not retrieved:
            return 0.0
        
        score = 0.0
        num_relevant = 0
        
        for i, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                num_relevant += 1
                precision_at_i = num_relevant / i
                score += precision_at_i
        
        return score / len(relevant) if relevant else 0.0
    
    @staticmethod
    def mean_average_precision(results: List[Tuple[List[int], Set[int]]]) -> float:
        """
        Calculate Mean Average Precision (MAP).
        
        Args:
            results: List of (retrieved, relevant) tuples for multiple queries
        
        Returns:
            MAP score
        """
        if not results:
            return 0.0
        
        ap_scores = [EvaluationMetrics.average_precision(ret, rel) for ret, rel in results]
        return np.mean(ap_scores)
    
    @staticmethod
    def dcg_at_k(retrieved: List[int], relevance_scores: Dict[int, float], k: int) -> float:
        """
        Calculate Discounted Cumulative Gain at K.
        
        Args:
            retrieved: List of retrieved document IDs (in rank order)
            relevance_scores: Dictionary mapping doc_id to relevance score
            k: Cutoff rank
        
        Returns:
            DCG@K score
        """
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k], 1):
            relevance = relevance_scores.get(doc_id, 0.0)
            dcg += relevance / np.log2(i + 1)
        
        return dcg
    
    @staticmethod
    def ndcg_at_k(retrieved: List[int], relevance_scores: Dict[int, float], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain at K.
        
        Args:
            retrieved: List of retrieved document IDs (in rank order)
            relevance_scores: Dictionary mapping doc_id to relevance score
            k: Cutoff rank
        
        Returns:
            NDCG@K score
        """
        dcg = EvaluationMetrics.dcg_at_k(retrieved, relevance_scores, k)
        
        # Calculate ideal DCG
        ideal_retrieved = sorted(relevance_scores.keys(), 
                                key=lambda x: relevance_scores[x], 
                                reverse=True)
        idcg = EvaluationMetrics.dcg_at_k(ideal_retrieved, relevance_scores, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg


class PerformanceMetrics:
    """Measure system performance metrics."""
    
    @staticmethod
    def measure_query_time(func, *args, **kwargs) -> Tuple[float, any]:
        """
        Measure query execution time.
        
        Args:
            func: Function to measure
            *args, **kwargs: Function arguments
        
        Returns:
            Tuple of (execution_time_ms, function_result)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        execution_time_ms = (end_time - start_time) * 1000
        return execution_time_ms, result
    
    @staticmethod
    def get_memory_usage() -> float:
        """
        Get current memory usage in MB.
        
        Returns:
            Memory usage in MB
        """
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    
    @staticmethod
    def get_index_size(index_dir: str) -> float:
        """
        Get total size of index files in MB.
        
        Args:
            index_dir: Directory containing index files
        
        Returns:
            Total size in MB
        """
        total_size = 0
        for filename in os.listdir(index_dir):
            filepath = os.path.join(index_dir, filename)
            if os.path.isfile(filepath):
                total_size += os.path.getsize(filepath)
        
        return total_size / (1024 * 1024)


class Evaluator:
    """Main evaluation class for the IR system."""
    
    def __init__(self, retrieval_engine):
        """
        Initialize evaluator.
        
        Args:
            retrieval_engine: RetrievalEngine instance
        """
        self.engine = retrieval_engine
        self.metrics = EvaluationMetrics()
        self.perf_metrics = PerformanceMetrics()
    
    def evaluate_query(self, query: str, relevant_docs: Set[int], 
                      method: str = 'hybrid', k_values: List[int] = None) -> Dict:
        """
        Evaluate a single query.
        
        Args:
            query: Search query
            relevant_docs: Set of relevant document IDs
            method: Retrieval method to use
            k_values: List of k values for evaluation
        
        Returns:
            Dictionary of evaluation results
        """
        k_values = k_values or EVALUATION['k_values']
        
        # Measure query time
        query_time_ms, results = self.perf_metrics.measure_query_time(
            self.engine.search, query, method=method, top_k=max(k_values)
        )
        
        # Extract retrieved document IDs
        retrieved = [r['doc_id'] for r in results]
        
        # Calculate metrics for each k
        metrics_by_k = {}
        for k in k_values:
            precision = self.metrics.precision_at_k(retrieved, relevant_docs, k)
            recall = self.metrics.recall_at_k(retrieved, relevant_docs, k)
            f1 = self.metrics.f1_score(precision, recall)
            
            metrics_by_k[f'P@{k}'] = precision
            metrics_by_k[f'R@{k}'] = recall
            metrics_by_k[f'F1@{k}'] = f1
        
        # Calculate AP
        ap = self.metrics.average_precision(retrieved, relevant_docs)
        
        return {
            'query': query,
            'method': method,
            'query_time_ms': query_time_ms,
            'num_results': len(results),
            'metrics': metrics_by_k,
            'average_precision': ap,
        }
    
    def evaluate_queries(self, test_queries: List[Dict], method: str = 'hybrid') -> Dict:
        """
        Evaluate multiple queries.
        
        Args:
            test_queries: List of query dictionaries with 'query' and 'relevant_docs'
            method: Retrieval method to use
        
        Returns:
            Dictionary of aggregated results
        """
        logger.info(f"Evaluating {len(test_queries)} queries using {method} method...")
        
        all_results = []
        ap_scores = []
        query_times = []
        
        for test_query in test_queries:
            query = test_query['query']
            relevant_docs = set(test_query['relevant_docs'])
            
            result = self.evaluate_query(query, relevant_docs, method)
            all_results.append(result)
            ap_scores.append(result['average_precision'])
            query_times.append(result['query_time_ms'])
        
        # Aggregate metrics
        aggregated = {
            'method': method,
            'num_queries': len(test_queries),
            'mean_average_precision': np.mean(ap_scores),
            'avg_query_time_ms': np.mean(query_times),
            'median_query_time_ms': np.median(query_times),
            'max_query_time_ms': np.max(query_times),
            'min_query_time_ms': np.min(query_times),
        }
        
        # Aggregate metrics by k
        k_values = EVALUATION['k_values']
        for k in k_values:
            precisions = [r['metrics'][f'P@{k}'] for r in all_results]
            recalls = [r['metrics'][f'R@{k}'] for r in all_results]
            f1s = [r['metrics'][f'F1@{k}'] for r in all_results]
            
            aggregated[f'avg_P@{k}'] = np.mean(precisions)
            aggregated[f'avg_R@{k}'] = np.mean(recalls)
            aggregated[f'avg_F1@{k}'] = np.mean(f1s)
        
        return {
            'aggregated': aggregated,
            'individual_results': all_results,
        }
    
    def compare_methods(self, test_queries: List[Dict], 
                       methods: List[str] = None) -> Dict:
        """
        Compare different retrieval methods.
        
        Args:
            test_queries: List of test queries
            methods: List of methods to compare
        
        Returns:
            Dictionary of comparison results
        """
        methods = methods or ['boolean', 'tfidf', 'bm25', 'hybrid']
        
        logger.info(f"Comparing methods: {methods}")
        
        comparison = {}
        for method in methods:
            results = self.evaluate_queries(test_queries, method)
            comparison[method] = results['aggregated']
        
        return comparison
    
    def benchmark_performance(self, num_queries: int = 100) -> Dict:
        """
        Benchmark system performance.
        
        Args:
            num_queries: Number of random queries to test
        
        Returns:
            Performance metrics
        """
        logger.info(f"Benchmarking performance with {num_queries} queries...")
        
        # Get sample queries from document headings
        sample_docs = np.random.choice(
            self.engine.index_manager.documents, 
            size=min(num_queries, len(self.engine.index_manager.documents)),
            replace=False
        )
        
        queries = [doc['original_heading'] for doc in sample_docs]
        
        # Measure query times
        query_times = []
        for query in queries:
            query_time_ms, _ = self.perf_metrics.measure_query_time(
                self.engine.search, query, method='hybrid', top_k=10
            )
            query_times.append(query_time_ms)
        
        # Get system metrics
        from config import INDICES_DIR
        memory_usage = self.perf_metrics.get_memory_usage()
        
        try:
            index_size = self.perf_metrics.get_index_size(INDICES_DIR)
        except:
            index_size = 0.0
        
        return {
            'num_queries': num_queries,
            'avg_query_time_ms': np.mean(query_times),
            'median_query_time_ms': np.median(query_times),
            'min_query_time_ms': np.min(query_times),
            'max_query_time_ms': np.max(query_times),
            'std_query_time_ms': np.std(query_times),
            'throughput_qps': 1000 / np.mean(query_times),
            'memory_usage_mb': memory_usage,
            'index_size_mb': index_size,
        }
    
    def generate_report(self, test_queries: List[Dict], output_file: str = None) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            test_queries: List of test queries
            output_file: Path to save report (optional)
        
        Returns:
            Complete evaluation report
        """
        logger.info("Generating evaluation report...")
        
        # Compare methods
        comparison = self.compare_methods(test_queries)
        
        # Benchmark performance
        performance = self.benchmark_performance()
        
        # Create report
        report = {
            'dataset_info': {
                'num_documents': self.engine.index_manager.metadata['doc_count'],
                'vocab_size': self.engine.index_manager.metadata['vocab_size'],
                'avg_doc_length': self.engine.index_manager.metadata['avg_doc_length'],
            },
            'method_comparison': comparison,
            'performance_metrics': performance,
            'test_queries_count': len(test_queries),
        }
        
        # Save report
        if output_file:
            save_json(report, output_file)
        
        logger.info("Evaluation report generated")
        return report


if __name__ == "__main__":
    # Test evaluation
    print("Evaluation module loaded successfully")

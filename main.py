"""
Main application for the IR system.
Handles data loading, index building, and orchestrates all components.
"""
import os
import sys
import pandas as pd
from typing import List, Dict
from tqdm import tqdm

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import ARTICLES_CSV, INDICES_DIR
from preprocessing import TextPreprocessor
from indexing import IndexManager
from retrieval import RetrievalEngine
from evaluation import Evaluator
from utils import setup_logging, timer, save_json

logger = setup_logging('Main')


class IRSystem:
    """Main IR System class."""
    
    def __init__(self):
        """Initialize the IR system."""
        self.preprocessor = TextPreprocessor()
        self.index_manager = IndexManager()
        self.retrieval_engine = None
        self.evaluator = None
        
        logger.info("IR System initialized")
    
    @timer
    def load_data(self, filepath: str = ARTICLES_CSV) -> pd.DataFrame:
        """
        Load articles from CSV file.
        
        Args:
            filepath: Path to CSV file
        
        Returns:
            DataFrame with articles
        """
        logger.info(f"Loading data from {filepath}...")
        
        df = pd.read_csv(filepath, encoding='latin-1')
        df['doc_id'] = range(len(df))
        
        logger.info(f"Loaded {len(df)} documents")
        logger.info(f"Categories: {df['NewsType'].value_counts().to_dict()}")
        
        return df
    
    @timer
    def preprocess_documents(self, df: pd.DataFrame) -> List[Dict]:
        """
        Preprocess all documents.
        
        Args:
            df: DataFrame with articles
        
        Returns:
            List of preprocessed documents
        """
        logger.info("Preprocessing documents...")
        
        documents = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing"):
            doc = self.preprocessor.preprocess_document(row.to_dict())
            documents.append(doc)
        
        logger.info(f"Preprocessed {len(documents)} documents")
        return documents
    
    @timer
    def build_indices(self, documents: List[Dict]) -> None:
        """
        Build all indices.
        
        Args:
            documents: List of preprocessed documents
        """
        logger.info("Building indices...")
        
        # Create indices directory
        os.makedirs(INDICES_DIR, exist_ok=True)
        
        # Build all indices
        self.index_manager.build_all(documents)
        
        # Save indices
        self.index_manager.save_all()
        
        logger.info("Indices built and saved")
    
    def load_indices(self) -> None:
        """Load pre-built indices from disk."""
        logger.info("Loading indices...")
        self.index_manager.load_all()
        logger.info("Indices loaded")
    
    def initialize_retrieval(self) -> None:
        """Initialize retrieval engine and evaluator."""
        self.retrieval_engine = RetrievalEngine(self.index_manager, self.preprocessor)
        self.evaluator = Evaluator(self.retrieval_engine)
        logger.info("Retrieval engine and evaluator initialized")
    
    def search(self, query: str, method: str = 'hybrid', top_k: int = 10) -> List[Dict]:
        """
        Search for documents.
        
        Args:
            query: Search query
            method: Retrieval method
            top_k: Number of results
        
        Returns:
            List of results
        """
        if not self.retrieval_engine:
            raise RuntimeError("Retrieval engine not initialized. Load indices first.")
        
        return self.retrieval_engine.search(query, method, top_k)
    
    def run_evaluation(self, test_queries: List[Dict], output_file: str = None) -> Dict:
        """
        Run evaluation on test queries.
        
        Args:
            test_queries: List of test queries
            output_file: Path to save results
        
        Returns:
            Evaluation report
        """
        if not self.evaluator:
            raise RuntimeError("Evaluator not initialized. Load indices first.")
        
        return self.evaluator.generate_report(test_queries, output_file)


def build_system():
    """Build the IR system from scratch."""
    logger.info("=" * 80)
    logger.info("BUILDING IR SYSTEM")
    logger.info("=" * 80)
    
    system = IRSystem()
    
    # Load data
    df = system.load_data()
    
    # Preprocess
    documents = system.preprocess_documents(df)
    
    # Build indices
    system.build_indices(documents)
    
    logger.info("=" * 80)
    logger.info("SYSTEM BUILD COMPLETE")
    logger.info("=" * 80)
    
    return system


def load_system():
    """Load pre-built IR system."""
    logger.info("=" * 80)
    logger.info("LOADING IR SYSTEM")
    logger.info("=" * 80)
    
    system = IRSystem()
    
    # Load indices
    system.load_indices()
    
    # Initialize retrieval
    system.initialize_retrieval()
    
    logger.info("=" * 80)
    logger.info("SYSTEM LOADED")
    logger.info("=" * 80)
    
    return system


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Information Retrieval System')
    parser.add_argument('--build', action='store_true', help='Build indices from scratch')
    parser.add_argument('--interactive', action='store_true', help='Run interactive search')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation')
    parser.add_argument('--benchmark', action='store_true', help='Run performance benchmark')
    parser.add_argument('--query', type=str, help='Single query to search')
    parser.add_argument('--method', type=str, default='hybrid', 
                       choices=['boolean', 'tfidf', 'bm25', 'hybrid'],
                       help='Retrieval method')
    parser.add_argument('--top-k', type=int, default=10, help='Number of results')
    
    args = parser.parse_args()
    
    # Build indices if requested
    if args.build:
        system = build_system()
        system.initialize_retrieval()
    else:
        # Check if indices exist
        if not os.path.exists(INDICES_DIR) or not os.listdir(INDICES_DIR):
            logger.error("Indices not found. Please run with --build first.")
            return
        
        system = load_system()
    
    # Handle different modes
    if args.interactive:
        from query_interface import interactive_search
        interactive_search(system)
    
    elif args.evaluate:
        from utils import load_json
        from config import TEST_QUERIES_JSON, RESULTS_DIR
        
        # Load test queries
        test_data = load_json(TEST_QUERIES_JSON)
        test_queries = test_data['queries']
        
        # Run evaluation
        os.makedirs(RESULTS_DIR, exist_ok=True)
        output_file = os.path.join(RESULTS_DIR, 'evaluation_report.json')
        
        report = system.run_evaluation(test_queries, output_file)
        
        # Print summary
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)
        print(f"\nDataset: {report['dataset_info']['num_documents']} documents")
        print(f"Vocabulary: {report['dataset_info']['vocab_size']} unique terms")
        print(f"\nMethod Comparison:")
        for method, metrics in report['method_comparison'].items():
            print(f"\n{method.upper()}:")
            print(f"  MAP: {metrics['mean_average_precision']:.4f}")
            print(f"  Avg Query Time: {metrics['avg_query_time_ms']:.2f} ms")
        
        print(f"\nFull report saved to: {output_file}")
    
    elif args.benchmark:
        performance = system.evaluator.benchmark_performance()
        
        print("\n" + "=" * 80)
        print("PERFORMANCE BENCHMARK")
        print("=" * 80)
        print(f"\nQueries tested: {performance['num_queries']}")
        print(f"Average query time: {performance['avg_query_time_ms']:.2f} ms")
        print(f"Median query time: {performance['median_query_time_ms']:.2f} ms")
        print(f"Throughput: {performance['throughput_qps']:.2f} queries/second")
        print(f"Memory usage: {performance['memory_usage_mb']:.2f} MB")
        print(f"Index size: {performance['index_size_mb']:.2f} MB")
    
    elif args.query:
        from utils import format_results
        
        # Search
        results = system.search(args.query, method=args.method, top_k=args.top_k)
        
        # Display results
        query_tokens = system.preprocessor.preprocess_query(args.query)
        formatted = format_results(results, query_tokens, max_results=args.top_k)
        print(formatted)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

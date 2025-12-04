"""
Interactive query interface for the IR system.
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from utils import format_results, setup_logging

logger = setup_logging('QueryInterface')


def print_banner():
    """Print welcome banner."""
    print("\n" + "=" * 80)
    print(" " * 20 + "INFORMATION RETRIEVAL SYSTEM")
    print("=" * 80)
    print("\nCommands:")
    print("  - Enter a query to search")
    print("  - 'method <name>' to change retrieval method (boolean/tfidf/bm25/hybrid)")
    print("  - 'top <k>' to change number of results")
    print("  - 'help' for this message")
    print("  - 'quit' or 'exit' to quit")
    print("=" * 80 + "\n")


def interactive_search(ir_system):
    """
    Run interactive search interface.
    
    Args:
        ir_system: IRSystem instance
    """
    print_banner()
    
    # Default settings
    method = 'hybrid'
    top_k = 10
    
    print(f"Current settings: method={method}, top_k={top_k}\n")
    
    while True:
        try:
            # Get user input
            user_input = input("Query> ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            elif user_input.lower() == 'help':
                print_banner()
                print(f"Current settings: method={method}, top_k={top_k}\n")
                continue
            
            elif user_input.lower().startswith('method '):
                new_method = user_input.split()[1].lower()
                if new_method in ['boolean', 'tfidf', 'bm25', 'hybrid']:
                    method = new_method
                    print(f"Method changed to: {method}\n")
                else:
                    print(f"Invalid method. Choose from: boolean, tfidf, bm25, hybrid\n")
                continue
            
            elif user_input.lower().startswith('top '):
                try:
                    new_top_k = int(user_input.split()[1])
                    if new_top_k > 0:
                        top_k = new_top_k
                        print(f"Top-k changed to: {top_k}\n")
                    else:
                        print("Top-k must be positive\n")
                except ValueError:
                    print("Invalid number\n")
                continue
            
            # Execute search
            query = user_input
            
            print(f"\nSearching for: '{query}' using {method} method...")
            
            results = ir_system.search(query, method=method, top_k=top_k)
            
            # Display results
            query_tokens = ir_system.preprocessor.preprocess_query(query)
            formatted = format_results(results, query_tokens, max_results=top_k)
            print(formatted)
            print()
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"\nError: {e}\n")


def batch_search(ir_system, queries_file: str, output_file: str, method: str = 'hybrid'):
    """
    Run batch search from file.
    
    Args:
        ir_system: IRSystem instance
        queries_file: Path to file with queries (one per line)
        output_file: Path to save results
        method: Retrieval method
    """
    from utils import save_json
    
    logger.info(f"Running batch search from {queries_file}")
    
    # Read queries
    with open(queries_file, 'r', encoding='utf-8') as f:
        queries = [line.strip() for line in f if line.strip()]
    
    # Search each query
    all_results = []
    for i, query in enumerate(queries, 1):
        print(f"Processing query {i}/{len(queries)}: {query}")
        
        results = ir_system.search(query, method=method, top_k=10)
        
        all_results.append({
            'query': query,
            'method': method,
            'num_results': len(results),
            'results': results,
        })
    
    # Save results
    save_json(all_results, output_file)
    logger.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    print("Query interface module")

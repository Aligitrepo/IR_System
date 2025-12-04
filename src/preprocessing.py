"""
Text preprocessing module for the IR system.
Handles tokenization, normalization, stopword removal, and stemming.
"""
import re
import string
from typing import List, Set
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from config import PREPROCESSING
from utils import setup_logging

logger = setup_logging(__name__)


class TextPreprocessor:
    """Handles all text preprocessing operations."""
    
    def __init__(self, config: dict = None):
        """
        Initialize the preprocessor.
        
        Args:
            config: Preprocessing configuration dictionary
        """
        self.config = config or PREPROCESSING
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Initialize components
        self.stemmer = PorterStemmer() if self.config['stemming'] else None
        self.stop_words = set(stopwords.words('english')) if self.config['remove_stopwords'] else set()
        
        logger.info("TextPreprocessor initialized")
    
    def _download_nltk_data(self):
        """Download required NLTK datasets."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            logger.info("Downloading NLTK punkt tokenizer...")
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            logger.info("Downloading NLTK stopwords...")
            nltk.download('stopwords', quiet=True)
    
    def preprocess(self, text: str, keep_original: bool = False) -> List[str]:
        """
        Preprocess text according to configuration.
        
        Args:
            text: Input text
            keep_original: If True, also return original tokens
        
        Returns:
            List of processed tokens
        """
        if not text or not isinstance(text, str):
            return []
        
        # Lowercase
        if self.config['lowercase']:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Process tokens
        processed_tokens = []
        for token in tokens:
            # Remove punctuation
            if self.config['remove_punctuation']:
                token = token.translate(str.maketrans('', '', string.punctuation))
            
            # Skip empty tokens
            if not token:
                continue
            
            # Remove numbers (optional)
            if self.config['remove_numbers'] and token.isdigit():
                continue
            
            # Check minimum length
            if len(token) < self.config['min_word_length']:
                continue
            
            # Remove stopwords
            if self.config['remove_stopwords'] and token.lower() in self.stop_words:
                continue
            
            # Stemming
            if self.config['stemming'] and self.stemmer:
                token = self.stemmer.stem(token)
            
            processed_tokens.append(token)
        
        return processed_tokens
    
    def preprocess_query(self, query: str) -> List[str]:
        """
        Preprocess a search query.
        Same as preprocess but optimized for queries.
        
        Args:
            query: Search query string
        
        Returns:
            List of processed query terms
        """
        return self.preprocess(query)
    
    def preprocess_document(self, doc: dict) -> dict:
        """
        Preprocess a document dictionary.
        
        Args:
            doc: Document dictionary with 'Article', 'Heading', etc.
        
        Returns:
            Dictionary with processed fields and original content
        """
        # Combine heading and article for better retrieval
        combined_text = f"{doc.get('Heading', '')} {doc.get('Article', '')}"
        
        # Preprocess
        tokens = self.preprocess(combined_text)
        
        return {
            'doc_id': doc.get('doc_id'),
            'tokens': tokens,
            'original_article': doc.get('Article', ''),
            'original_heading': doc.get('Heading', ''),
            'date': doc.get('Date', ''),
            'news_type': doc.get('NewsType', ''),
            'token_count': len(tokens),
        }
    
    def get_vocabulary(self, documents: List[dict]) -> Set[str]:
        """
        Extract vocabulary from a list of documents.
        
        Args:
            documents: List of preprocessed documents
        
        Returns:
            Set of unique terms
        """
        vocab = set()
        for doc in documents:
            vocab.update(doc['tokens'])
        return vocab


def preprocess_text_simple(text: str) -> List[str]:
    """
    Simple preprocessing function for quick use.
    
    Args:
        text: Input text
    
    Returns:
        List of processed tokens
    """
    preprocessor = TextPreprocessor()
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    # Test the preprocessor
    preprocessor = TextPreprocessor()
    
    test_text = "Hong Kong stocks opened 0.66% lower! The market is experiencing volatility."
    tokens = preprocessor.preprocess(test_text)
    
    print(f"Original: {test_text}")
    print(f"Tokens: {tokens}")
    print(f"Token count: {len(tokens)}")

"""
Inference module for hate speech classification
Loads trained model and runs predictions on new text
"""

import re
import time
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HateSpeechClassifier:
    """
    Hate speech classifier for inference
    """
    
    def __init__(
        self,
        model=None,
        vectorizer=None,
        model_path: Optional[str] = None,
        vectorizer_path: Optional[str] = None
    ):
        """
        Initialize classifier
        
        Args:
            model: Trained model (optional if loading from path)
            vectorizer: Fitted vectorizer (optional if loading from path)
            model_path: Path to saved model pickle file
            vectorizer_path: Path to saved vectorizer pickle file
        """
        self.model = model
        self.vectorizer = vectorizer
        self.class_names = {
            0: 'Hate Speech',
            1: 'Offensive Language',
            2: 'Neither'
        }
        
        # Load from file if paths provided
        if model_path and vectorizer_path:
            self.load_from_files(model_path, vectorizer_path)
        elif model_path or vectorizer_path:
            raise ValueError("Both model_path and vectorizer_path must be provided")
        
        # Validate model is loaded
        if self.model is None or self.vectorizer is None:
            logger.warning("Model or vectorizer not loaded. Use load_from_files() or pass objects to constructor.")
    
    def load_from_files(self, model_path: str, vectorizer_path: str):
        """
        Load model and vectorizer from pickle files
        
        Args:
            model_path: Path to model pickle file
            vectorizer_path: Path to vectorizer pickle file
        """
        import pickle
        
        logger.info(f"Loading model from: {model_path}")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        logger.info(f"Loading vectorizer from: {vectorizer_path}")
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        logger.info("Model and vectorizer loaded successfully")
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for classification
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def predict_single(
        self,
        text: str,
        return_probabilities: bool = True
    ) -> Dict[str, Any]:
        """
        Predict class for a single text
        
        Args:
            text: Input text
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Preprocess
        cleaned = self.preprocess_text(text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([cleaned])
        
        # Predict
        prediction = self.model.predict(vectorized)[0]
        
        result = {
            'original_text': text,
            'cleaned_text': cleaned,
            'predicted_class': int(prediction),
            'predicted_label': self.class_names[prediction],
            'inference_time_ms': (time.time() - start_time) * 1000
        }
        
        # Add probabilities if requested
        if return_probabilities:
            probabilities = self.model.predict_proba(vectorized)[0]
            result['probabilities'] = {
                self.class_names[i]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            result['confidence'] = float(max(probabilities))
        
        return result
    
    def predict_batch(
        self,
        texts: List[str],
        return_probabilities: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Predict classes for a batch of texts
        
        Args:
            texts: List of input texts
            return_probabilities: Whether to return class probabilities
            
        Returns:
            List of prediction dictionaries
        """
        start_time = time.time()
        
        # Preprocess all texts
        cleaned_texts = [self.preprocess_text(text) for text in texts]
        
        # Vectorize all at once (more efficient)
        vectorized = self.vectorizer.transform(cleaned_texts)
        
        # Predict all at once
        predictions = self.model.predict(vectorized)
        
        results = []
        
        if return_probabilities:
            probabilities_batch = self.model.predict_proba(vectorized)
        
        preprocessing_time = time.time() - start_time
        
        for i, (text, cleaned, pred) in enumerate(zip(texts, cleaned_texts, predictions)):
            result = {
                'original_text': text,
                'cleaned_text': cleaned,
                'predicted_class': int(pred),
                'predicted_label': self.class_names[pred]
            }
            
            if return_probabilities:
                probs = probabilities_batch[i]
                result['probabilities'] = {
                    self.class_names[j]: float(prob)
                    for j, prob in enumerate(probs)
                }
                result['confidence'] = float(max(probs))
            
            results.append(result)
        
        total_time = time.time() - start_time
        batch_stats = {
            'batch_size': len(texts),
            'total_time_ms': total_time * 1000,
            'avg_time_per_sample_ms': (total_time / len(texts)) * 1000 if texts else 0
        }
        
        return results, batch_stats
    
    def predict_from_kinesis_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict from a Kinesis record format
        
        Args:
            record: Record from Kinesis (should have 'cleaned_tweet' or 'original_tweet' field)
            
        Returns:
            Prediction result with original record data
        """
        # Extract text from record
        text = record.get('cleaned_tweet') or record.get('original_tweet') or record.get('tweet', '')
        
        if not text:
            return {
                'error': 'No text found in record',
                'record': record
            }
        
        # Get prediction
        prediction = self.predict_single(text)
        
        # Add original record data
        prediction['tweet_id'] = record.get('tweet_id', '')
        prediction['original_class'] = record.get('class', None)
        prediction['producer_timestamp'] = record.get('producer_timestamp', '')
        
        return prediction


def load_classifier(
    model_path: Optional[str] = None,
    vectorizer_path: Optional[str] = None,
    model_name: str = 'logistic_regression'
) -> HateSpeechClassifier:
    """
    Convenience function to load a classifier
    
    Args:
        model_path: Path to model file (optional)
        vectorizer_path: Path to vectorizer file (optional)
        model_name: Model name to load if paths not provided
        
    Returns:
        HateSpeechClassifier instance
    """
    if model_path and vectorizer_path:
        return HateSpeechClassifier(
            model_path=model_path,
            vectorizer_path=vectorizer_path
        )
    else:
        # Try to load using ModelManager
        from .model_utils import ModelManager
        
        manager = ModelManager()
        model, vectorizer, metadata = manager.load_model(model_name=model_name)
        
        logger.info(f"Loaded model with metadata: {metadata.get('model_type', 'N/A')}")
        
        return HateSpeechClassifier(model=model, vectorizer=vectorizer)


# Example usage
if __name__ == '__main__':
    print("Hate Speech Classifier - Inference Module")
    print("=" * 60)
    print("\nExample usage:")
    print("""
    from src.models.inference import HateSpeechClassifier, load_classifier
    
    # Method 1: Load from specific files
    classifier = HateSpeechClassifier(
        model_path='models/saved/hate_speech_classifier_model.pkl',
        vectorizer_path='models/saved/hate_speech_classifier_vectorizer.pkl'
    )
    
    # Method 2: Load latest model using ModelManager
    classifier = load_classifier(model_name='logistic_regression')
    
    # Predict single text
    result = classifier.predict_single("This is a test tweet")
    print(result)
    
    # Predict batch
    texts = ["Text 1", "Text 2", "Text 3"]
    results, stats = classifier.predict_batch(texts)
    print(f"Batch processed in {stats['total_time_ms']:.2f}ms")
    
    # Predict from Kinesis record
    record = {
        'tweet_id': '123',
        'cleaned_tweet': 'test tweet',
        'class': 1
    }
    result = classifier.predict_from_kinesis_record(record)
    print(result)
    """)

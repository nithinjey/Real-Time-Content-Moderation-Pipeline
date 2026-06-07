"""
Lightweight inference module for Lambda deployment
Contains only the essential HateSpeechClassifier without dependencies on project structure
"""

import re
import time
import pickle
from typing import Dict, Any


class HateSpeechClassifier:
    """
    Lightweight hate speech classifier for Lambda
    """
    
    def __init__(self, model_path: str, vectorizer_path: str):
        """
        Initialize classifier with model files
        
        Args:
            model_path: Path to pickled model
            vectorizer_path: Path to pickled vectorizer
        """
        # Load model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load vectorizer
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        # Class names
        self.class_names = {
            0: 'Hate Speech',
            1: 'Offensive Language',
            2: 'Neither'
        }
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text (must match training preprocessing)
        """
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+|#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = ' '.join(text.split())
        return text
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """
        Predict class for single text
        """
        start_time = time.time()
        
        # Preprocess
        cleaned = self.preprocess_text(text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([cleaned])
        
        # Predict
        prediction = self.model.predict(vectorized)[0]
        probabilities = self.model.predict_proba(vectorized)[0]
        
        return {
            'original_text': text,
            'cleaned_text': cleaned,
            'predicted_class': int(prediction),
            'predicted_label': self.class_names[prediction],
            'confidence': float(max(probabilities)),
            'probabilities': {
                self.class_names[i]: float(prob)
                for i, prob in enumerate(probabilities)
            },
            'inference_time_ms': (time.time() - start_time) * 1000
        }
    
    def predict_from_kinesis_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict from Kinesis record
        """
        # Extract text
        text = record.get('cleaned_tweet') or record.get('original_tweet') or record.get('tweet', '')
        
        if not text:
            return {
                'error': 'No text found in record',
                'tweet_id': record.get('tweet_id', '')
            }
        
        # Get prediction
        prediction = self.predict_single(text)
        
        # Add metadata from record
        prediction['tweet_id'] = record.get('tweet_id', '')
        prediction['original_class'] = record.get('class')
        prediction['producer_timestamp'] = record.get('producer_timestamp', '')
        prediction['kinesis_sequence_number'] = record.get('kinesis_sequence_number', '')
        prediction['kinesis_partition_key'] = record.get('kinesis_partition_key', '')
        
        return prediction

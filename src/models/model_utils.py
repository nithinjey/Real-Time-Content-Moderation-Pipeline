"""
Model utilities for saving, loading, and managing trained models
"""

import pickle
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelManager:
    """
    Manager class for saving and loading trained models and vectorizers
    """
    
    def __init__(self, models_dir: str = "models/saved"):
        """
        Initialize ModelManager
        
        Args:
            models_dir: Directory to save/load models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ModelManager initialized with directory: {self.models_dir}")
    
    def save_model(
        self,
        model,
        vectorizer,
        model_name: str = "logistic_regression",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save trained model, vectorizer, and metadata
        
        Args:
            model: Trained scikit-learn model (e.g., LogisticRegression)
            vectorizer: Fitted TF-IDF vectorizer
            model_name: Name for the model (default: logistic_regression)
            metadata: Optional dictionary with model metadata
            
        Returns:
            str: Path to saved model directory
        """
        # Create timestamped directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = self.models_dir / f"{model_name}_{timestamp}"
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = model_dir / "model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to: {model_path}")
        
        # Save vectorizer
        vectorizer_path = model_dir / "vectorizer.pkl"
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(vectorizer, f)
        logger.info(f"Vectorizer saved to: {vectorizer_path}")
        
        # Save metadata
        if metadata is None:
            metadata = {}
        
        metadata.update({
            'model_name': model_name,
            'timestamp': timestamp,
            'model_type': type(model).__name__,
            'vectorizer_type': type(vectorizer).__name__,
            'saved_at': datetime.now().isoformat()
        })
        
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to: {metadata_path}")
        
        # Create a symlink to latest model
        latest_link = self.models_dir / f"{model_name}_latest"
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        
        try:
            latest_link.symlink_to(model_dir.name)
            logger.info(f"Created symlink: {latest_link} -> {model_dir.name}")
        except OSError as e:
            logger.warning(f"Could not create symlink: {e}")
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Model saved successfully!")
        logger.info(f"Directory: {model_dir}")
        logger.info(f"{'='*60}\n")
        
        return str(model_dir)
    
    def load_model(
        self,
        model_path: Optional[str] = None,
        model_name: str = "logistic_regression"
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """
        Load trained model, vectorizer, and metadata
        
        Args:
            model_path: Path to model directory (if None, loads latest)
            model_name: Name of the model to load (used if model_path is None)
            
        Returns:
            Tuple of (model, vectorizer, metadata)
        """
        if model_path is None:
            # Try to load from latest symlink
            latest_link = self.models_dir / f"{model_name}_latest"
            if latest_link.exists():
                model_dir = self.models_dir / latest_link.readlink()
            else:
                # Find the most recent model directory
                model_dirs = sorted(
                    [d for d in self.models_dir.glob(f"{model_name}_*") if d.is_dir()],
                    reverse=True
                )
                if not model_dirs:
                    raise FileNotFoundError(f"No saved models found for '{model_name}'")
                model_dir = model_dirs[0]
        else:
            model_dir = Path(model_path)
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        logger.info(f"Loading model from: {model_dir}")
        
        # Load model
        model_path = model_dir / "model.pkl"
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded: {type(model).__name__}")
        
        # Load vectorizer
        vectorizer_path = model_dir / "vectorizer.pkl"
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        logger.info(f"Vectorizer loaded: {type(vectorizer).__name__}")
        
        # Load metadata
        metadata_path = model_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            logger.info(f"Metadata loaded: {metadata.get('model_name', 'N/A')} from {metadata.get('timestamp', 'N/A')}")
        else:
            metadata = {}
            logger.warning("No metadata file found")
        
        logger.info("Model loaded successfully!\n")
        
        return model, vectorizer, metadata
    
    def list_models(self, model_name: Optional[str] = None) -> list:
        """
        List all saved models
        
        Args:
            model_name: Filter by model name (optional)
            
        Returns:
            List of model directories
        """
        if model_name:
            pattern = f"{model_name}_*"
        else:
            pattern = "*"
        
        model_dirs = sorted(
            [d for d in self.models_dir.glob(pattern) if d.is_dir()],
            reverse=True
        )
        
        logger.info(f"Found {len(model_dirs)} saved model(s)")
        for model_dir in model_dirs:
            metadata_path = model_dir / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                logger.info(f"  - {model_dir.name}: {metadata.get('model_type', 'N/A')} "
                          f"(saved: {metadata.get('timestamp', 'N/A')})")
            else:
                logger.info(f"  - {model_dir.name}")
        
        return [str(d) for d in model_dirs]
    
    def delete_model(self, model_path: str) -> bool:
        """
        Delete a saved model
        
        Args:
            model_path: Path to model directory
            
        Returns:
            bool: True if successful
        """
        model_dir = Path(model_path)
        if not model_dir.exists():
            logger.error(f"Model directory not found: {model_dir}")
            return False
        
        try:
            import shutil
            shutil.rmtree(model_dir)
            logger.info(f"Deleted model: {model_dir}")
            return True
        except Exception as e:
            logger.error(f"Error deleting model: {e}")
            return False


def save_model_simple(
    model,
    vectorizer,
    output_dir: str = "models/saved",
    model_name: str = "hate_speech_classifier"
) -> Dict[str, str]:
    """
    Simple function to save model and vectorizer
    
    Args:
        model: Trained model
        vectorizer: Fitted vectorizer
        output_dir: Directory to save files
        model_name: Base name for saved files
        
    Returns:
        Dictionary with paths to saved files
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = output_path / f"{model_name}_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save vectorizer
    vectorizer_path = output_path / f"{model_name}_vectorizer.pkl"
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"Model saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")
    
    return {
        'model_path': str(model_path),
        'vectorizer_path': str(vectorizer_path)
    }


def load_model_simple(
    model_path: str,
    vectorizer_path: str
) -> Tuple[Any, Any]:
    """
    Simple function to load model and vectorizer
    
    Args:
        model_path: Path to model pickle file
        vectorizer_path: Path to vectorizer pickle file
        
    Returns:
        Tuple of (model, vectorizer)
    """
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Load vectorizer
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    
    print(f"Model loaded from: {model_path}")
    print(f"Vectorizer loaded from: {vectorizer_path}")
    
    return model, vectorizer


# Example usage
if __name__ == '__main__':
    print("Model Utilities Module")
    print("=" * 60)
    print("\nExample usage:")
    print("""
    from src.models.model_utils import ModelManager
    
    # Initialize manager
    manager = ModelManager()
    
    # Save model
    manager.save_model(
        model=trained_classifier,
        vectorizer=fitted_vectorizer,
        model_name='logistic_regression',
        metadata={
            'accuracy': 0.85,
            'dataset_size': 24783,
            'features': 5000
        }
    )
    
    # Load latest model
    model, vectorizer, metadata = manager.load_model()
    
    # List all models
    manager.list_models()
    """)

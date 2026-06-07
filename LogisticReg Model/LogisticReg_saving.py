"""
Add these cells to hatespeech.ipynb to save your trained model
Copy and paste into new cells at the end of your notebook
"""

# ============================================================
# CELL 1: Import Model Utilities
# ============================================================
"""
Import the model saving utilities
"""
import sys
sys.path.append('..')
from src.models.model_utils import ModelManager, save_model_simple

# ============================================================
# CELL 2: Save Model (Simple Method)
# ============================================================
"""
Save the trained model and vectorizer (simple method)
"""
# Save using simple method
paths = save_model_simple(
    model=classifier,
    vectorizer=vectorizer,
    output_dir='models/saved',
    model_name='hate_speech_classifier'
)

print("\nModel saved successfully!")
print(f"Model path: {paths['model_path']}")
print(f"Vectorizer path: {paths['vectorizer_path']}")

# ============================================================
# CELL 3: Save Model (Advanced Method with Metadata)
# ============================================================
"""
Save model with metadata using ModelManager
"""
# Initialize manager
manager = ModelManager(models_dir='models/saved')

# Prepare metadata
metadata = {
    'accuracy': accuracy,
    'test_accuracy': float(accuracy),
    'dataset_size': len(df),
    'training_size': len(X_train),
    'test_size': len(X_test),
    'num_features': X_train_tfidf.shape[1],
    'class_distribution': df['class'].value_counts().to_dict(),
    'model_params': classifier.get_params(),
    'vectorizer_params': {
        'max_features': vectorizer.max_features,
        'ngram_range': vectorizer.ngram_range,
        'min_df': vectorizer.min_df,
        'max_df': vectorizer.max_df
    }
}

# Save model
model_dir = manager.save_model(
    model=classifier,
    vectorizer=vectorizer,
    model_name='logistic_regression',
    metadata=metadata
)

print(f"\nModel saved to: {model_dir}")

# ============================================================
# CELL 4: Test Loading the Model
# ============================================================
"""
Test loading the saved model
"""
# Load the model
loaded_model, loaded_vectorizer, loaded_metadata = manager.load_model(
    model_name='logistic_regression'
)

print("Model loaded successfully!")
print(f"Model type: {type(loaded_model).__name__}")
print(f"Vectorizer type: {type(loaded_vectorizer).__name__}")
print(f"\nMetadata:")
print(f"  Accuracy: {loaded_metadata.get('accuracy', 'N/A')}")
print(f"  Dataset size: {loaded_metadata.get('dataset_size', 'N/A')}")
print(f"  Features: {loaded_metadata.get('num_features', 'N/A')}")

# ============================================================
# CELL 5: Verify Model Works
# ============================================================
"""
Verify the loaded model produces the same predictions
"""
# Test on a few examples
test_texts = [
    "I love spending time with my friends!",
    "This is absolutely terrible",
    "You are so stupid"
]

print("\nTesting loaded model:")
print("=" * 60)

for text in test_texts:
    # Preprocess
    cleaned = preprocess_text(text)
    
    # Vectorize
    vectorized = loaded_vectorizer.transform([cleaned])
    
    # Predict
    prediction = loaded_model.predict(vectorized)[0]
    probabilities = loaded_model.predict_proba(vectorized)[0]
    
    print(f"\nText: {text}")
    print(f"Predicted Class: {class_names[prediction]}")
    print(f"Confidence: {max(probabilities):.4f}")

print("\n" + "=" * 60)
print("✓ Model verification complete!")

# ============================================================
# CELL 6: List All Saved Models
# ============================================================
"""
List all saved models
"""
print("Available models:")
print("=" * 60)
manager.list_models()

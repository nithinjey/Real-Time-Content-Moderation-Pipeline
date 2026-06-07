#!/usr/bin/env python3
"""
Test script for model saving and loading
Run this after training your model in hatespeech.ipynb
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

print("Model Save/Load Test Script")
print("=" * 60)

# Check if model files exist
model_path = project_root / "models/saved/hate_speech_classifier_model.pkl"
vectorizer_path = project_root / "models/saved/hate_speech_classifier_vectorizer.pkl"

if not model_path.exists() or not vectorizer_path.exists():
    print("\n❌ Model files not found!")
    print("\nPlease run hatespeech.ipynb first and add these cells at the end:")
    print("""
    from src.models.model_utils import save_model_simple
    
    paths = save_model_simple(
        model=classifier,
        vectorizer=vectorizer,
        output_dir='models/saved',
        model_name='hate_speech_classifier'
    )
    """)
    sys.exit(1)

print("\n✓ Model files found!")
print(f"  Model: {model_path}")
print(f"  Vectorizer: {vectorizer_path}")

# Load the classifier
print("\n" + "=" * 60)
print("Loading classifier...")
print("=" * 60)

from src.models import HateSpeechClassifier

classifier = HateSpeechClassifier(
    model_path=str(model_path),
    vectorizer_path=str(vectorizer_path)
)

print("✓ Classifier loaded successfully!")

# Test predictions
print("\n" + "=" * 60)
print("Testing Predictions")
print("=" * 60)

test_examples = [
    "I love spending time with my friends!",
    "This movie is absolutely terrible",
    "You are so stupid and worthless",
    "Have a great day!",
    "I hate everyone"
]

print("\nSingle Predictions:")
print("-" * 60)

for text in test_examples:
    result = classifier.predict_single(text)
    print(f"\nText: {text}")
    print(f"  Predicted: {result['predicted_label']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Inference time: {result['inference_time_ms']:.2f}ms")

# Test batch prediction
print("\n" + "=" * 60)
print("Batch Prediction Test")
print("=" * 60)

results, stats = classifier.predict_batch(test_examples)

print(f"\nProcessed {stats['batch_size']} texts")
print(f"Total time: {stats['total_time_ms']:.2f}ms")
print(f"Average per sample: {stats['avg_time_per_sample_ms']:.2f}ms")

print("\nBatch Results:")
print("-" * 60)
for result in results:
    print(f"{result['original_text'][:50]:50s} -> {result['predicted_label']}")

# Test Kinesis record format
print("\n" + "=" * 60)
print("Kinesis Record Format Test")
print("=" * 60)

kinesis_record = {
    'tweet_id': '12345',
    'original_tweet': 'This is a test tweet',
    'cleaned_tweet': 'this is a test tweet',
    'class': 2,
    'producer_timestamp': '2026-04-09T19:30:00'
}

result = classifier.predict_from_kinesis_record(kinesis_record)

print(f"\nInput record: {kinesis_record}")
print(f"\nPrediction result:")
print(f"  Tweet ID: {result['tweet_id']}")
print(f"  Predicted: {result['predicted_label']} (confidence: {result['confidence']:.4f})")
print(f"  Original class: {result['original_class']}")

print("\n" + "=" * 60)
print("✓ All tests passed!")
print("=" * 60)

print("\nNext steps:")
print("1. Model is ready for deployment")
print("2. Create Lambda/EC2 inference service (src/inference/)")
print("3. Integrate with Kinesis stream consumer")
print("4. Store results in DynamoDB")

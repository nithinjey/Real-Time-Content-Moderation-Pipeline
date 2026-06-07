# Model Management and Inference

This module provides utilities for saving, loading, and running inference with trained models.

## Files

- `model_utils.py` - Save and load trained models with metadata
- `inference.py` - Inference engine for hate speech classification
- `__init__.py` - Package initialization

## Quick Start

### 1. Save Your Trained Model

Add these cells to the end of `hatespeech.ipynb`:

```python
from src.models.model_utils import save_model_simple

# Save the trained model
paths = save_model_simple(
    model=classifier,
    vectorizer=vectorizer,
    output_dir='models/saved',
    model_name='hate_speech_classifier'
)

print(f"Model saved to: {paths['model_path']}")
print(f"Vectorizer saved to: {paths['vectorizer_path']}")
```

### 2. Load and Use the Model for Inference

```python
from src.models.inference import HateSpeechClassifier

# Load the classifier
classifier = HateSpeechClassifier(
    model_path='models/saved/hate_speech_classifier_model.pkl',
    vectorizer_path='models/saved/hate_speech_classifier_vectorizer.pkl'
)

# Predict single text
result = classifier.predict_single("This is a test tweet")
print(result)
```

## Usage Examples

### Saving Models

**Simple Method (Recommended for Quick Use):**

```python
from src.models import save_model_simple

paths = save_model_simple(
    model=trained_model,
    vectorizer=fitted_vectorizer,
    output_dir='models/saved',
    model_name='hate_speech_classifier'
)
```

**Advanced Method (With Metadata and Versioning):**

```python
from src.models import ModelManager

# Initialize manager
manager = ModelManager(models_dir='models/saved')

# Save with metadata
model_dir = manager.save_model(
    model=trained_model,
    vectorizer=fitted_vectorizer,
    model_name='logistic_regression',
    metadata={
        'accuracy': 0.85,
        'dataset_size': 24783,
        'num_features': 5000,
        'training_date': '2026-04-09'
    }
)
```

### Loading Models

**Load from Specific Files:**

```python
from src.models import HateSpeechClassifier

classifier = HateSpeechClassifier(
    model_path='models/saved/hate_speech_classifier_model.pkl',
    vectorizer_path='models/saved/hate_speech_classifier_vectorizer.pkl'
)
```

**Load Latest Model with ModelManager:**

```python
from src.models import ModelManager, HateSpeechClassifier

# Load latest model
manager = ModelManager()
model, vectorizer, metadata = manager.load_model(model_name='logistic_regression')

# Create classifier
classifier = HateSpeechClassifier(model=model, vectorizer=vectorizer)
```

**Convenience Function:**

```python
from src.models import load_classifier

# Automatically loads latest model
classifier = load_classifier(model_name='logistic_regression')
```

### Running Inference

**Single Prediction:**

```python
result = classifier.predict_single("I love this movie!")

print(result)
# Output:
# {
#     'original_text': 'I love this movie!',
#     'cleaned_text': 'i love this movie',
#     'predicted_class': 2,
#     'predicted_label': 'Neither',
#     'confidence': 0.9234,
#     'probabilities': {
#         'Hate Speech': 0.0123,
#         'Offensive Language': 0.0643,
#         'Neither': 0.9234
#     },
#     'inference_time_ms': 2.34
# }
```

**Batch Prediction (More Efficient):**

```python
texts = [
    "This is great!",
    "I hate this",
    "Neutral statement"
]

results, stats = classifier.predict_batch(texts)

print(f"Processed {stats['batch_size']} texts in {stats['total_time_ms']:.2f}ms")
print(f"Average: {stats['avg_time_per_sample_ms']:.2f}ms per text")

for result in results:
    print(f"{result['original_text']} -> {result['predicted_label']}")
```

**Predict from Kinesis Record:**

```python
# Record format from Kinesis stream
record = {
    'tweet_id': '12345',
    'cleaned_tweet': 'example tweet text',
    'class': 1,
    'producer_timestamp': '2026-04-09T19:30:00'
}

result = classifier.predict_from_kinesis_record(record)

print(result)
# Includes original record data plus predictions
```

## Model Management

### List All Saved Models

```python
from src.models import ModelManager

manager = ModelManager()
model_dirs = manager.list_models()

# Filter by name
model_dirs = manager.list_models(model_name='logistic_regression')
```

### Delete Old Models

```python
manager.delete_model('models/saved/logistic_regression_20260409_120000')
```

## File Structure

```
models/
└── saved/
    ├── hate_speech_classifier_model.pkl       # Simple method
    ├── hate_speech_classifier_vectorizer.pkl  # Simple method
    └── logistic_regression_20260409_193000/   # Advanced method (versioned)
        ├── model.pkl
        ├── vectorizer.pkl
        └── metadata.json
```

## Output Format

### Single Prediction Result

```json
{
  "original_text": "input text",
  "cleaned_text": "preprocessed text",
  "predicted_class": 1,
  "predicted_label": "Offensive Language",
  "confidence": 0.8765,
  "probabilities": {
    "Hate Speech": 0.0234,
    "Offensive Language": 0.8765,
    "Neither": 0.1001
  },
  "inference_time_ms": 2.34
}
```

### Batch Prediction Stats

```json
{
  "batch_size": 100,
  "total_time_ms": 234.56,
  "avg_time_per_sample_ms": 2.35
}
```

## Integration with Kinesis

The inference module is designed to work seamlessly with Kinesis records:

```python
# In your Lambda/EC2 inference service
from src.models import load_classifier

# Load model once (outside handler for Lambda)
classifier = load_classifier()

# Process Kinesis records
def process_records(kinesis_records):
    results = []
    for record in kinesis_records:
        # Parse Kinesis record
        data = json.loads(record['kinesis']['data'])
        
        # Run inference
        prediction = classifier.predict_from_kinesis_record(data)
        
        results.append(prediction)
    
    return results
```

## Performance Considerations

### Single vs Batch Prediction

- **Single**: Good for real-time, low-latency requirements
- **Batch**: More efficient for high-throughput scenarios

Batch processing is ~10-20x faster per sample due to:
- Vectorized operations in scikit-learn
- Single TF-IDF transformation for all texts
- Reduced Python overhead

### Typical Performance

With Logistic Regression + TF-IDF:
- Single prediction: ~2-5ms
- Batch of 100: ~50-100ms (~0.5-1ms per sample)
- Batch of 1000: ~300-500ms (~0.3-0.5ms per sample)

## Next Steps

After saving your model:
1. Test inference locally
2. Create Lambda/EC2 inference service
3. Integrate with Kinesis stream consumer
4. Store results in DynamoDB

See `src/inference/` for the next step (inference service).

## Troubleshooting

### Module Import Errors

Make sure you're running from the project root:
```bash
cd /path/to/final-proj
python -c "from src.models import load_classifier"
```

### Model Not Found

Check that models are saved:
```bash
ls -la models/saved/
```

### Pickle Version Mismatch

If you get pickle errors, ensure you're using the same Python version that trained the model.

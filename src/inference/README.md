# Inference Service for Hate Speech Detection

Complete inference pipeline for consuming Kinesis streams, running hate speech classification, and storing results in DynamoDB.

## Components

### 1. Lambda Function (`lambda_handler.py`)
- **Best for**: Auto-scaling, serverless, pay-per-use
- Triggered automatically by Kinesis stream
- Processes batches of records
- Writes results to DynamoDB
- No server management required

### 2. EC2 Service (`ec2_inference.py`)
- **Best for**: Long-running, consistent workload, more control
- Continuously polls Kinesis stream
- Processes records in batches
- More control over resources
- Runs on EC2 instance

### 3. DynamoDB Writer (`dynamo_writer.py`)
- Shared by both Lambda and EC2
- Batch writing for efficiency
- Query and statistics utilities

## Quick Start

### Step 1: Setup AWS Infrastructure

```bash
# Creates Kinesis stream, DynamoDB table, and IAM roles
./setup_aws.sh
```

This creates:
- **Kinesis Stream**: `hate-speech-detection-stream` (2 shards)
- **DynamoDB Table**: `hate-speech-results` (on-demand billing)
- **IAM Role**: `hate-speech-lambda-role` (for Lambda)

### Step 2: Train and Save Model

Run `hatespeech.ipynb` and add these cells to save the model:
```python
from src.models.model_utils import save_model_simple

paths = save_model_simple(
    model=classifier,
    vectorizer=vectorizer,
    output_dir='models/saved',
    model_name='hate_speech_classifier'
)
```

### Step 3: Deploy Inference Service

**Option A: Lambda (Recommended)**
```bash
./deploy_lambda.sh
```

**Option B: EC2**
```bash
# On your EC2 instance
python src/inference/ec2_inference.py \
    --stream-name hate-speech-detection-stream \
    --table-name hate-speech-results \
    --model-path models/saved/hate_speech_classifier_model.pkl \
    --vectorizer-path models/saved/hate_speech_classifier_vectorizer.pkl
```

### Step 4: Start Streaming Data

```bash
./start_producer.sh
```

### Step 5: Monitor Results

```bash
# View DynamoDB contents
aws dynamodb scan --table-name hate-speech-results --max-items 10

# View Lambda logs (if using Lambda)
aws logs tail /aws/lambda/hate-speech-inference --follow

# Get statistics
python -c "
from src.storage import DynamoDBWriter
writer = DynamoDBWriter('hate-speech-results')
print(writer.get_statistics())
"
```

## Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────────┐      ┌───────────────┐
│   Producer  │─────>│    Kinesis   │─────>│ Lambda/EC2      │─────>│   DynamoDB    │
│  (tweets)   │      │    Stream    │      │  (Inference)    │      │   (Results)   │
└─────────────┘      └──────────────┘      └─────────────────┘      └───────────────┘
```

## Lambda Deployment

### What Gets Deployed

The Lambda deployment package includes:
- `lambda_handler.py` - Main handler
- `model_inference.py` - Lightweight inference module
- `hate_speech_classifier_model.pkl` - Trained model
- `hate_speech_classifier_vectorizer.pkl` - TF-IDF vectorizer
- Dependencies: scikit-learn, numpy, pandas, boto3

### Configuration

Environment variables (set automatically):
```bash
MODEL_PATH=/opt/ml/model/hate_speech_classifier_model.pkl
VECTORIZER_PATH=/opt/ml/model/hate_speech_classifier_vectorizer.pkl
DYNAMODB_TABLE=hate-speech-results
INFERENCE_BATCH_SIZE=100
```

### Lambda Settings

- **Runtime**: Python 3.9
- **Memory**: 512 MB (adjustable)
- **Timeout**: 300 seconds (5 minutes)
- **Trigger**: Kinesis stream (batch size 100)
- **Concurrency**: Auto-scaling

### Testing Lambda

```bash
# Invoke manually
aws lambda invoke \
    --function-name hate-speech-inference \
    --payload '{}' \
    response.json

# View logs
aws logs tail /aws/lambda/hate-speech-inference --follow
```

## EC2 Deployment

### Prerequisites

On your EC2 instance:
```bash
# Install dependencies
pip install -r requirements.txt

# Copy model files
scp models/saved/*.pkl ec2-user@your-instance:/path/to/models/

# Copy source code
scp -r src/ ec2-user@your-instance:/path/to/
```

### Running the Service

```bash
python src/inference/ec2_inference.py \
    --stream-name hate-speech-detection-stream \
    --table-name hate-speech-results \
    --model-path models/saved/hate_speech_classifier_model.pkl \
    --vectorizer-path models/saved/hate_speech_classifier_vectorizer.pkl \
    --region us-east-1 \
    --batch-size 100 \
    --max-records 1000 \
    --poll-interval 1.0
```

### Command-Line Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--stream-name` | Yes | - | Kinesis stream name |
| `--table-name` | Yes | - | DynamoDB table name |
| `--model-path` | No | - | Path to model file |
| `--vectorizer-path` | No | - | Path to vectorizer file |
| `--model-name` | No | logistic_regression | Model name (if using ModelManager) |
| `--region` | No | us-east-1 | AWS region |
| `--batch-size` | No | 100 | Inference batch size |
| `--max-records` | No | 1000 | Max records per Kinesis fetch |
| `--poll-interval` | No | 1.0 | Polling interval in seconds |

### Running as a Service (systemd)

Create `/etc/systemd/system/hate-speech-inference.service`:
```ini
[Unit]
Description=Hate Speech Inference Service
After=network.target

[Service]
Type=simple
User=ec2-user
WorkingDirectory=/home/ec2-user/final-proj
ExecStart=/usr/bin/python3 src/inference/ec2_inference.py --stream-name hate-speech-detection-stream --table-name hate-speech-results --model-path models/saved/hate_speech_classifier_model.pkl --vectorizer-path models/saved/hate_speech_classifier_vectorizer.pkl
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl enable hate-speech-inference
sudo systemctl start hate-speech-inference
sudo systemctl status hate-speech-inference
```

## DynamoDB Schema

### Table Structure

- **Partition Key**: `tweet_id` (String)
- **Sort Key**: `timestamp` (String, ISO 8601 format)
- **Billing Mode**: Pay-per-request

### Item Structure

```json
{
  "tweet_id": "12345",
  "timestamp": "2026-04-09T19:30:00.123456",
  "predicted_class": 1,
  "predicted_label": "Offensive Language",
  "confidence": 0.8765,
  "probabilities": {
    "Hate Speech": 0.0234,
    "Offensive Language": 0.8765,
    "Neither": 0.1001
  },
  "original_text": "example tweet text",
  "cleaned_text": "example tweet text",
  "inference_time_ms": 2.34,
  "producer_timestamp": "2026-04-09T19:29:58.000000",
  "kinesis_sequence_number": "49590338...",
  "original_class": 2
}
```

## Querying Results

### Using AWS CLI

```bash
# Scan all results
aws dynamodb scan --table-name hate-speech-results

# Query specific tweet
aws dynamodb query \
    --table-name hate-speech-results \
    --key-condition-expression "tweet_id = :id" \
    --expression-attribute-values '{":id":{"S":"12345"}}'

# Count items
aws dynamodb scan --table-name hate-speech-results --select COUNT
```

### Using Python

```python
from src.storage import DynamoDBWriter

writer = DynamoDBWriter('hate-speech-results')

# Query by tweet ID
results = writer.query_by_tweet_id('12345')

# Get hate speech predictions
hate_speech = writer.scan_by_class(predicted_class=0, limit=100)

# Get statistics
stats = writer.get_statistics()
print(f"Total predictions: {stats['total_predictions']}")
print(f"Class distribution: {stats['class_distribution']}")
print(f"Average confidence: {stats['avg_confidence']:.4f}")
```

## Performance Metrics

### Lambda Performance

Typical metrics (with Logistic Regression):
- **Cold start**: ~2-3 seconds
- **Warm invocation**: ~100-500ms for batch of 100
- **Inference per record**: ~1-3ms
- **DynamoDB write per record**: ~2-5ms
- **Total per record**: ~5-10ms (batched)

### EC2 Performance

- **Throughput**: 100-500 records/second (depends on instance type)
- **Latency**: 5-15ms per record (end-to-end)
- **Batch efficiency**: 10-20x faster than single predictions

## Cost Estimates (AWS Free Tier)

### Lambda
- **Compute**: ~$0.20 per 1M requests
- **Kinesis**: $0.015 per shard-hour
- **DynamoDB**: Free up to 25 GB

### EC2 (t2.micro)
- **Instance**: ~$8.50/month (outside free tier)
- **Kinesis**: Same as above
- **DynamoDB**: Same as above

## Troubleshooting

### Lambda Issues

**Error: Function timeout**
- Increase timeout in `deploy_lambda.sh`
- Reduce batch size

**Error: Out of memory**
- Increase memory allocation
- Check model size

**Error: No permissions**
- Check IAM role has Kinesis and DynamoDB permissions

### EC2 Issues

**Service won't start**
- Check AWS credentials
- Verify model files exist
- Check Kinesis stream name

**Slow performance**
- Increase batch size
- Use larger instance type
- Check network latency

**High costs**
- Use Lambda instead (auto-scaling)
- Reduce polling frequency
- Use spot instances

## Monitoring

### CloudWatch Metrics (Lambda)

- `Invocations` - Number of Lambda invocations
- `Duration` - Execution time
- `Errors` - Number of errors
- `IteratorAge` - Kinesis stream lag

### Custom Metrics

Both Lambda and EC2 log:
- Records processed
- Inference time
- DynamoDB write time
- Success/failure counts

## Next Steps

1. ✅ Infrastructure setup
2. ✅ Model deployment
3. ✅ Inference service running
4. **Analyze results** - Query DynamoDB for statistics
5. **Optimize performance** - Tune batch sizes, measure latency
6. **Scale testing** - Test with high throughput
7. **Final report** - Document findings

## Complete Workflow Example

```bash
# 1. Setup AWS
./setup_aws.sh

# 2. Train model (in Jupyter)
# Run hatespeech.ipynb and save model

# 3. Deploy Lambda
./deploy_lambda.sh

# 4. Start streaming
./start_producer.sh hate-speech-detection-stream 10 1000

# 5. Monitor (in another terminal)
aws logs tail /aws/lambda/hate-speech-inference --follow

# 6. View results
aws dynamodb scan --table-name hate-speech-results --max-items 10
```

That's it! Your end-to-end pipeline is now running.

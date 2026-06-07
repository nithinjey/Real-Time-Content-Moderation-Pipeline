# AWS Kinesis Configuration Example
# Copy this to config.py and fill in your values

# AWS Configuration
AWS_REGION = 'us-east-1'
KINESIS_STREAM_NAME = 'hate-speech-detection-stream'

# Optional: AWS credentials (leave None to use default credentials from ~/.aws/credentials or IAM role)
AWS_ACCESS_KEY_ID = None
AWS_SECRET_ACCESS_KEY = None

# Streaming Configuration
DEFAULT_RATE = 10.0  # records per second
BATCH_SIZE = 100     # records per batch
MAX_RECORDS = None   # None = all records

# Data Paths
INPUT_CSV = 'labeled_data.csv'
PREPROCESSED_CSV = 'data/processed/preprocessed_tweets.csv'
STREAM_JSONL = 'data/processed/stream_data.jsonl'

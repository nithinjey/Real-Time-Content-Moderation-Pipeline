
echo "================================================"
echo "Kinesis Producer Quick Start"
echo "================================================"
echo ""

if ! command -v aws &> /dev/null; then
    echo "Warning: AWS CLI not found. Install it or configure credentials manually."
else
    echo "Checking AWS credentials..."
    if aws sts get-caller-identity &> /dev/null; then
        echo "✓ AWS credentials are configured"
    else
        echo "✗ AWS credentials not configured. Run: aws configure"
        exit 1
    fi
fi

echo ""

STREAM_NAME=${1:-"hate-speech-detection-stream"}
RATE=${2:-10}
MAX_RECORDS=${3:-1000}

echo "Configuration:"
echo "  Stream Name: $STREAM_NAME"
echo "  Rate: $RATE records/second"
echo "  Max Records: $MAX_RECORDS"
echo ""

echo "Step 1: Preparing data for streaming..."
if [ ! -f "data/processed/stream_data.jsonl" ]; then
    python src/streaming/prepare_data.py
    if [ $? -ne 0 ]; then
        echo "Error preparing data. Exiting."
        exit 1
    fi
else
    echo "✓ Data already prepared (data/processed/stream_data.jsonl exists)"
fi

echo ""

echo "Step 2: Verifying Kinesis stream..."
python src/streaming/kinesis_producer.py \
    --stream-name "$STREAM_NAME" \
    --input-file data/processed/stream_data.jsonl \
    --verify-only

if [ $? -ne 0 ]; then
    echo ""
    echo "Stream verification failed. Create stream with:"
    echo "  aws kinesis create-stream --stream-name $STREAM_NAME --shard-count 2"
    exit 1
fi

echo ""

echo "Step 3: Starting data stream..."
echo "Press Ctrl+C to stop"
echo ""

python src/streaming/kinesis_producer.py \
    --stream-name "$STREAM_NAME" \
    --input-file data/processed/stream_data.jsonl \
    --rate "$RATE" \
    --max-records "$MAX_RECORDS" \
    --batch-size 100

echo ""
echo "================================================"
echo "Streaming complete!"
echo "================================================"

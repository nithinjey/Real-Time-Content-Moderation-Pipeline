import json
import torch
import boto3
import base64
import time
import logging
from decimal import Decimal
from datetime import datetime
from transformers import DistilBertTokenizer

logger = logging.getLogger()
logger.setLevel(logging.INFO)

dynamodb = boto3.resource('dynamodb')
table = dynamodb.Table('hate-speech-results')

MODEL = None
TOKENIZER = None
CONFIG = None

def convert_floats(obj):
    """Recursively convert all floats to Decimal for DynamoDB compatibility"""
    if isinstance(obj, float):
        return Decimal(str(obj))
    elif isinstance(obj, dict):
        return {k: convert_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats(i) for i in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_floats(i) for i in obj)
    return obj

def load_model():
    global MODEL, TOKENIZER, CONFIG

    if MODEL is None:
        logger.info("Loading model...")
        MODEL = torch.jit.load('hate_speech_model.pt', map_location='cpu')
        MODEL.eval()
        logger.info("Model loaded successfully")

    if TOKENIZER is None:
        logger.info("Loading tokenizer...")
        TOKENIZER = DistilBertTokenizer.from_pretrained('./tokenizer')
        logger.info("Tokenizer loaded successfully")

    if CONFIG is None:
        logger.info("Loading config...")
        with open('model_config.json', 'r') as f:
            CONFIG = json.load(f)
        logger.info("Config loaded successfully")

def preprocess_tweet(text):
    encoding = TOKENIZER.encode_plus(
        text,
        add_special_tokens=True,
        max_length=CONFIG['max_length'],
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )
    return encoding['input_ids'], encoding['attention_mask']

def predict(text):
    inference_start = time.time()

    input_ids, attention_mask = preprocess_tweet(text)

    with torch.no_grad():
        outputs = MODEL(input_ids, attention_mask)
        prediction = torch.argmax(outputs, dim=1).item()
        probabilities = torch.softmax(outputs, dim=1)[0].tolist()

    inference_time_ms = (time.time() - inference_start) * 1000

    return {
        'class_id': prediction,
        'class_name': CONFIG['class_names'][str(prediction)],
        'probabilities': {
            'hate_speech': probabilities[0],
            'offensive_language': probabilities[1],
            'neither': probabilities[2]
        },
        'inference_time_ms': inference_time_ms
    }

def handler(event, context):
    load_model()

    lambda_start = time.time()
    processed_count = 0
    failed_count = 0

    with table.batch_writer() as batch:
        for record in event['Records']:
            try:
                payload = base64.b64decode(record['kinesis']['data']).decode('utf-8')
                tweet_data = json.loads(payload)

                tweet_text = tweet_data.get('text', '')
                tweet_id = str(tweet_data.get('id', record['kinesis']['sequenceNumber']))

                result = predict(tweet_text)

                lambda_processing_time_ms = (time.time() - lambda_start) * 1000

                item = {
                    'tweet_id': tweet_id,
                    'timestamp': datetime.utcnow().isoformat(),
                    'text': tweet_text,
                    'predicted_label': result['class_name'],
                    'predicted_class': result['class_id'],
                    'confidence_hate_speech': Decimal(str(result['probabilities']['hate_speech'])),
                    'confidence_offensive': Decimal(str(result['probabilities']['offensive_language'])),
                    'confidence_neither': Decimal(str(result['probabilities']['neither'])),
                    'inference_time_ms': Decimal(str(result['inference_time_ms'])),
                    'lambda_processing_time_ms': Decimal(str(lambda_processing_time_ms)),
                    # Kinesis metadata
                    'kinesis_sequence_number': record['kinesis']['sequenceNumber'],
                    'kinesis_partition_key': record['kinesis']['partitionKey'],
                    # Cast arrival timestamp to string to avoid float issue
                    'kinesis_approximate_arrival': str(record['kinesis']['approximateArrivalTimestamp']),
                    'producer_timestamp': tweet_data.get('producer_timestamp', ''),
                }

                if 'user' in tweet_data:
                    item['user_id'] = str(tweet_data['user'].get('id', ''))
                if 'created_at' in tweet_data:
                    item['created_at'] = tweet_data['created_at']

                # Final safety net for any remaining floats
                item = convert_floats(item)
                batch.put_item(Item=item)
                processed_count += 1

            except Exception as e:
                logger.error(f"Error processing record: {str(e)}", exc_info=True)
                failed_count += 1
                continue

    logger.info(f"Processed: {processed_count}, Failed: {failed_count}")

    return {
        'statusCode': 200,
        'body': json.dumps({
            'processed': processed_count,
            'failed': failed_count,
            'total_processing_time_ms': (time.time() - lambda_start) * 1000
        })
    }
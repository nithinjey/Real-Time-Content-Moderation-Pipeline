"""
AWS Lambda function for real-time hate speech classification
Consumes records from Kinesis stream, runs inference, and writes to DynamoDB
"""
from decimal import Decimal
import json
import os
import base64
import time
import logging
from datetime import datetime
from typing import List, Dict, Any
import boto3

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Initialize AWS clients (reused across invocations)
dynamodb = boto3.resource('dynamodb')
kinesis = boto3.client('kinesis')

# Global variables for model (loaded once per container)
classifier = None
table = None

def convert_floats(obj):
    """Recursively convert all floats to Decimal for DynamoDB compatibility"""
    from decimal import Decimal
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
    """
    Load the trained model and vectorizer
    This is called once per Lambda container initialization
    """
    global classifier
    
    if classifier is not None:
        return classifier
    
    logger.info("Loading model...")
    
    # Import model utilities
    import sys
    sys.path.append('/opt/python')  # Lambda layer path
    sys.path.append(os.path.dirname(__file__))
    
    from model_inference import HateSpeechClassifier
    
    # Model files should be in Lambda layer or deployment package
    model_path = os.environ.get('MODEL_PATH', '/opt/ml/model/hate_speech_classifier_model.pkl')
    vectorizer_path = os.environ.get('VECTORIZER_PATH', '/opt/ml/model/hate_speech_classifier_vectorizer.pkl')
    
    logger.info(f"Loading model from: {model_path}")
    logger.info(f"Loading vectorizer from: {vectorizer_path}")
    
    classifier = HateSpeechClassifier(
        model_path=model_path,
        vectorizer_path=vectorizer_path
    )
    
    logger.info("Model loaded successfully")
    return classifier


def get_dynamodb_table():
    """
    Get DynamoDB table (reused across invocations)
    """
    global table
    
    if table is not None:
        return table
    
    table_name = os.environ.get('DYNAMODB_TABLE', 'hate-speech-results')
    logger.info(f"Connecting to DynamoDB table: {table_name}")
    
    table = dynamodb.Table(table_name)
    return table


def parse_kinesis_records(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Parse records from Kinesis event
    
    Args:
        event: Lambda event from Kinesis
        
    Returns:
        List of parsed records
    """
    records = []
    
    for record in event['Records']:
        # Decode Kinesis data
        payload = base64.b64decode(record['kinesis']['data']).decode('utf-8')
        data = json.loads(payload)
        
        # Add Kinesis metadata
        data['kinesis_sequence_number'] = record['kinesis']['sequenceNumber']
        data['kinesis_partition_key'] = record['kinesis']['partitionKey']
        data['kinesis_approximate_arrival'] = record['kinesis']['approximateArrivalTimestamp']
        
        records.append(data)
    
    return records


def run_inference(classifier, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Run inference on batch of records
    
    Args:
        classifier: Loaded HateSpeechClassifier
        records: List of records from Kinesis
        
    Returns:
        List of prediction results
    """
    inference_start = time.time()
    
    results = []
    
    # Process in batches for efficiency
    batch_size = int(os.environ.get('INFERENCE_BATCH_SIZE', '100'))
    
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        
        # Run batch inference
        batch_results = []
        for record in batch:
            try:
                prediction = classifier.predict_from_kinesis_record(record)
                
                # Add timing information
                prediction['lambda_processing_start'] = inference_start
                prediction['lambda_processing_time_ms'] = (time.time() - inference_start) * 1000
                
                batch_results.append(prediction)
                
            except Exception as e:
                logger.error(f"Error processing record: {e}", exc_info=True)
                batch_results.append({
                    'error': str(e),
                    'record': record,
                    'tweet_id': record.get('tweet_id', 'unknown')
                })
        
        results.extend(batch_results)
    
    inference_time = (time.time() - inference_start) * 1000
    logger.info(f"Inference completed: {len(results)} records in {inference_time:.2f}ms")
    
    return results


def write_to_dynamodb(table, results: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Write prediction results to DynamoDB
    
    Args:
        table: DynamoDB table resource
        results: List of prediction results
        
    Returns:
        Dictionary with success/failure counts
    """
    write_start = time.time()
    success_count = 0
    failure_count = 0
    
    # Write in batches (DynamoDB supports up to 25 items per batch)
    batch_size = 25
    
    for i in range(0, len(results), batch_size):
        batch = results[i:i + batch_size]
        
        try:
            with table.batch_writer() as writer:
                for result in batch:
                    # Skip error results
                    if 'error' in result:
                        failure_count += 1
                        continue
                    
                    
                    item = {
                        'tweet_id': str(result.get('tweet_id', '')),
                        'timestamp': datetime.utcnow().isoformat(),
                        'predicted_class': int(result['predicted_class']),
                        'predicted_label': result['predicted_label'],
                        'confidence': Decimal(str(result['confidence'])),
                        'original_text': result.get('original_text', ''),
                        'cleaned_text': result.get('cleaned_text', ''),
                        'inference_time_ms': Decimal(str(result.get('inference_time_ms', 0))),
                        'lambda_processing_time_ms': Decimal(str(result.get('lambda_processing_time_ms', 0))),
                        'producer_timestamp': result.get('producer_timestamp', ''),
                        'kinesis_sequence_number': result.get('kinesis_sequence_number', ''),
                        'original_class': result.get('original_class', None)
                    }

                    if 'probabilities' in result:
                        item['probabilities'] = convert_floats(result['probabilities'])

                    item = convert_floats(item)
                    writer.put_item(Item=item)
                    success_count += 1
                    
        except Exception as e:
            logger.error(f"Error writing batch to DynamoDB: {e}", exc_info=True)
            failure_count += len(batch)
    
    write_time = (time.time() - write_start) * 1000
    logger.info(f"DynamoDB write completed: {success_count} success, {failure_count} failed in {write_time:.2f}ms")
    
    return {
        'success': success_count,
        'failed': failure_count,
        'write_time_ms': write_time
    }


def lambda_handler(event, context):
    """
    Main Lambda handler function
    Triggered by Kinesis stream
    
    Args:
        event: Lambda event from Kinesis
        context: Lambda context
        
    Returns:
        Response with processing statistics
    """
    start_time = time.time()
    
    logger.info(f"Lambda invoked with {len(event.get('Records', []))} records")
    
    try:
        # Load model (cached after first invocation)
        classifier = load_model()
        
        # Get DynamoDB table (cached)
        table = get_dynamodb_table()
        
        # Parse Kinesis records
        records = parse_kinesis_records(event)
        logger.info(f"Parsed {len(records)} records from Kinesis")
        
        # Run inference
        results = run_inference(classifier, records)
        
        # Write to DynamoDB
        write_stats = write_to_dynamodb(table, results)
        
        # Calculate total processing time
        total_time = (time.time() - start_time) * 1000
        
        # Prepare response
        response = {
            'statusCode': 200,
            'records_processed': len(records),
            'predictions_successful': write_stats['success'],
            'predictions_failed': write_stats['failed'],
            'total_processing_time_ms': total_time,
            'dynamodb_write_time_ms': write_stats['write_time_ms'],
            'avg_time_per_record_ms': total_time / len(records) if records else 0
        }
        
        logger.info(f"Processing complete: {json.dumps(response)}")
        
        return response
        
    except Exception as e:
        logger.error(f"Error in lambda_handler: {e}", exc_info=True)
        
        return {
            'statusCode': 500,
            'error': str(e),
            'records_attempted': len(event.get('Records', []))
        }


# For local testing
if __name__ == '__main__':
    # Test event
    test_event = {
        'Records': [
            {
                'kinesis': {
                    'data': base64.b64encode(json.dumps({
                        'tweet_id': '12345',
                        'original_tweet': 'This is a test tweet',
                        'cleaned_tweet': 'this is a test tweet',
                        'class': 2,
                        'producer_timestamp': datetime.utcnow().isoformat()
                    }).encode('utf-8')).decode('utf-8'),
                    'sequenceNumber': '123',
                    'partitionKey': '0',
                    'approximateArrivalTimestamp': time.time()
                }
            }
        ]
    }
    
    # Mock context
    class Context:
        function_name = 'test-function'
        memory_limit_in_mb = 512
        invoked_function_arn = 'arn:aws:lambda:us-east-1:123456789012:function:test'
        aws_request_id = 'test-request-id'
    
    result = lambda_handler(test_event, Context())
    print(json.dumps(result, indent=2))

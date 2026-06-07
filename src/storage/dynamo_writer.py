"""
DynamoDB writer utilities for storing hate speech classification results
"""

import boto3
from boto3.dynamodb.conditions import Key, Attr
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DynamoDBWriter:
    """
    Writer class for DynamoDB operations
    """
    
    def __init__(
        self,
        table_name: str,
        region_name: str = 'us-east-1',
        create_if_not_exists: bool = False
    ):
        """
        Initialize DynamoDB writer
        
        Args:
            table_name: Name of the DynamoDB table
            region_name: AWS region
            create_if_not_exists: Create table if it doesn't exist
        """
        self.table_name = table_name
        self.region_name = region_name
        
        # Initialize clients
        self.dynamodb = boto3.resource('dynamodb', region_name=region_name)
        self.dynamodb_client = boto3.client('dynamodb', region_name=region_name)
        
        # Get or create table
        if create_if_not_exists:
            self.table = self._get_or_create_table()
        else:
            self.table = self.dynamodb.Table(table_name)
        
        logger.info(f"DynamoDBWriter initialized for table: {table_name}")
    
    def _get_or_create_table(self):
        """
        Get existing table or create if it doesn't exist
        """
        try:
            table = self.dynamodb.Table(self.table_name)
            table.load()
            logger.info(f"Table '{self.table_name}' exists")
            return table
        except self.dynamodb_client.exceptions.ResourceNotFoundException:
            logger.info(f"Table '{self.table_name}' not found, creating...")
            return self._create_table()
    
    def _create_table(self):
        """
        Create DynamoDB table with appropriate schema
        """
        table = self.dynamodb.create_table(
            TableName=self.table_name,
            KeySchema=[
                {
                    'AttributeName': 'tweet_id',
                    'KeyType': 'HASH'  # Partition key
                },
                {
                    'AttributeName': 'timestamp',
                    'KeyType': 'RANGE'  # Sort key
                }
            ],
            AttributeDefinitions=[
                {
                    'AttributeName': 'tweet_id',
                    'AttributeType': 'S'
                },
                {
                    'AttributeName': 'timestamp',
                    'AttributeType': 'S'
                }
            ],
            BillingMode='PAY_PER_REQUEST'  # On-demand billing
        )
        
        # Wait for table to be created
        table.wait_until_exists()
        logger.info(f"Table '{self.table_name}' created successfully")
        
        return table
    
    def write_result(self, result: Dict[str, Any]) -> bool:
        """
        Write a single prediction result to DynamoDB
        
        Args:
            result: Prediction result dictionary
            
        Returns:
            bool: True if successful
        """
        try:
            item = {
                'tweet_id': str(result.get('tweet_id', '')),
                'timestamp': result.get('timestamp', datetime.utcnow().isoformat()),
                'predicted_class': int(result['predicted_class']),
                'predicted_label': result['predicted_label'],
                'confidence': float(result['confidence']),
                'original_text': result.get('original_text', ''),
                'cleaned_text': result.get('cleaned_text', ''),
                'inference_time_ms': float(result.get('inference_time_ms', 0)),
                'producer_timestamp': result.get('producer_timestamp', ''),
                'kinesis_sequence_number': result.get('kinesis_sequence_number', ''),
                'original_class': result.get('original_class')
            }
            
            # Add probabilities if present
            if 'probabilities' in result:
                item['probabilities'] = result['probabilities']
            
            self.table.put_item(Item=item)
            return True
            
        except Exception as e:
            logger.error(f"Error writing to DynamoDB: {e}")
            return False
    
    def write_batch(self, results: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        Write a batch of results to DynamoDB
        
        Args:
            results: List of prediction results
            
        Returns:
            Dictionary with success and failure counts
        """
        success_count = 0
        failure_count = 0
        
        # DynamoDB batch write supports up to 25 items
        batch_size = 25
        
        for i in range(0, len(results), batch_size):
            batch = results[i:i + batch_size]
            
            try:
                with self.table.batch_writer() as writer:
                    for result in batch:
                        if 'error' in result:
                            failure_count += 1
                            continue
                        
                        item = {
                            'tweet_id': str(result.get('tweet_id', '')),
                            'timestamp': result.get('timestamp', datetime.utcnow().isoformat()),
                            'predicted_class': int(result['predicted_class']),
                            'predicted_label': result['predicted_label'],
                            'confidence': float(result['confidence']),
                            'original_text': result.get('original_text', ''),
                            'cleaned_text': result.get('cleaned_text', ''),
                            'inference_time_ms': float(result.get('inference_time_ms', 0)),
                            'producer_timestamp': result.get('producer_timestamp', ''),
                            'kinesis_sequence_number': result.get('kinesis_sequence_number', ''),
                            'original_class': result.get('original_class')
                        }
                        
                        if 'probabilities' in result:
                            item['probabilities'] = result['probabilities']
                        
                        writer.put_item(Item=item)
                        success_count += 1
                        
            except Exception as e:
                logger.error(f"Error writing batch to DynamoDB: {e}")
                failure_count += len(batch)
        
        logger.info(f"Batch write complete: {success_count} success, {failure_count} failed")
        
        return {
            'success': success_count,
            'failed': failure_count
        }
    
    def query_by_tweet_id(self, tweet_id: str) -> List[Dict[str, Any]]:
        """
        Query results by tweet ID
        
        Args:
            tweet_id: Tweet ID to query
            
        Returns:
            List of matching results
        """
        try:
            response = self.table.query(
                KeyConditionExpression=Key('tweet_id').eq(tweet_id)
            )
            return response['Items']
        except Exception as e:
            logger.error(f"Error querying DynamoDB: {e}")
            return []
    
    def scan_by_class(self, predicted_class: int, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Scan table for results with specific predicted class
        
        Args:
            predicted_class: Class to filter (0, 1, or 2)
            limit: Maximum number of results
            
        Returns:
            List of matching results
        """
        try:
            response = self.table.scan(
                FilterExpression=Attr('predicted_class').eq(predicted_class),
                Limit=limit
            )
            return response['Items']
        except Exception as e:
            logger.error(f"Error scanning DynamoDB: {e}")
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about stored results
        
        Returns:
            Dictionary with statistics
        """
        try:
            # Scan entire table (expensive for large tables!)
            response = self.table.scan()
            items = response['Items']
            
            # Continue scanning if there are more items
            while 'LastEvaluatedKey' in response:
                response = self.table.scan(ExclusiveStartKey=response['LastEvaluatedKey'])
                items.extend(response['Items'])
            
            # Calculate statistics
            total_count = len(items)
            
            class_counts = {}
            confidence_sum = 0
            inference_time_sum = 0
            
            for item in items:
                pred_class = item.get('predicted_class')
                class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
                confidence_sum += item.get('confidence', 0)
                inference_time_sum += item.get('inference_time_ms', 0)
            
            stats = {
                'total_predictions': total_count,
                'class_distribution': class_counts,
                'avg_confidence': confidence_sum / total_count if total_count > 0 else 0,
                'avg_inference_time_ms': inference_time_sum / total_count if total_count > 0 else 0
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {}


# Convenience functions
def create_table(table_name: str, region_name: str = 'us-east-1') -> bool:
    """
    Create DynamoDB table for hate speech results
    
    Args:
        table_name: Name of the table
        region_name: AWS region
        
    Returns:
        bool: True if successful
    """
    try:
        writer = DynamoDBWriter(
            table_name=table_name,
            region_name=region_name,
            create_if_not_exists=True
        )
        return True
    except Exception as e:
        logger.error(f"Error creating table: {e}")
        return False


# Example usage
if __name__ == '__main__':
    print("DynamoDB Writer Module")
    print("=" * 60)
    print("\nExample usage:")
    print("""
    from src.storage.dynamo_writer import DynamoDBWriter
    
    # Initialize writer
    writer = DynamoDBWriter(
        table_name='hate-speech-results',
        region_name='us-east-1'
    )
    
    # Write single result
    result = {
        'tweet_id': '12345',
        'predicted_class': 1,
        'predicted_label': 'Offensive Language',
        'confidence': 0.8765,
        'original_text': 'test tweet',
        'cleaned_text': 'test tweet',
        'inference_time_ms': 2.34
    }
    writer.write_result(result)
    
    # Write batch
    results = [result1, result2, result3]
    stats = writer.write_batch(results)
    
    # Query
    items = writer.query_by_tweet_id('12345')
    
    # Get statistics
    stats = writer.get_statistics()
    print(stats)
    """)

#!/usr/bin/env python3

"""
Kinesis Producer for Hate Speech Detection Pipeline
Sends preprocessed tweets to AWS Kinesis stream for real-time inference
"""
import hashlib
import json
import time
import boto3
import pandas as pd
import argparse
import sys
from datetime import datetime
from typing import Optional, Dict, Any
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class KinesisProducer:
    def __init__(
        self,
        stream_name: str,
        region_name: str = 'us-east-1',
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None
    ):
        """
        Initialize Kinesis producer
        
        Args:
            stream_name: Name of the Kinesis stream
            region_name: AWS region (default: us-east-1)
            aws_access_key_id: AWS access key (optional, uses default credentials if not provided)
            aws_secret_access_key: AWS secret key (optional)
        """
        self.stream_name = stream_name
        self.region_name = region_name
        
        # Initialize Kinesis client
        if aws_access_key_id and aws_secret_access_key:
            self.kinesis_client = boto3.client(
                'kinesis',
                region_name=region_name,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key
            )
        else:
            # Use default credentials (from ~/.aws/credentials or IAM role)
            self.kinesis_client = boto3.client('kinesis', region_name=region_name)
        
        self.records_sent = 0
        self.records_failed = 0
        
        logger.info(f"Initialized Kinesis producer for stream: {stream_name}")
    
    def verify_stream(self) -> bool:
        """
        Verify that the Kinesis stream exists and is active
        
        Returns:
            bool: True if stream is active, False otherwise
        """
        try:
            response = self.kinesis_client.describe_stream(StreamName=self.stream_name)
            status = response['StreamDescription']['StreamStatus'] 
            logger.info(f"Stream '{self.stream_name}' status: {status}")
            return status == 'ACTIVE'
        except Exception as e:
            logger.error(f"Error verifying stream: {e}")
            return False
    
    def send_record(
        self,
        data: Dict[str, Any],
        partition_key: Optional[str] = None
    ) -> bool:
        """
        Send a single record to Kinesis
        
        Args:
            data: Dictionary containing the data to send
            partition_key: Partition key for the record (default: timestamp-based)
            
        Returns:
            bool: True if successful, False otherwise
        """
        if partition_key is None:
            partition_key = str(int(time.time() * 1000000))
        
        try:
            response = self.kinesis_client.put_record(
                StreamName=self.stream_name,
                Data=json.dumps(data),
                PartitionKey=partition_key
            )
            
            self.records_sent += 1
            
            if self.records_sent % 100 == 0:
                logger.info(f"Sent {self.records_sent} records")
            
            return True
            
        except Exception as e:
            self.records_failed += 1
            logger.error(f"Error sending record: {e}")
            return False
    
    def send_batch(self, records: list) -> Dict[str, int]:
        """
        Send a batch of records to Kinesis (more efficient)
        
        Args:
            records: List of dictionaries containing data
            
        Returns:
            Dict with success and failure counts
        """
        if not records:
            return {'success': 0, 'failed': 0}
        
        # Prepare records for batch put
        put_records = []
        for i, record in enumerate(records):
            put_records.append({
                'Data': json.dumps(record),
                'PartitionKey': str(i % 10)  # Distribute across 10 partitions
            })
        
        # Kinesis supports up to 500 records per batch
        batch_size = 500
        success_count = 0
        failed_count = 0
        
        for i in range(0, len(put_records), batch_size):
            batch = put_records[i:i + batch_size]
            
            try:
                response = self.kinesis_client.put_records(
                    StreamName=self.stream_name,
                    Records=batch
                )
                
                # Check for failed records in the response
                failed_count += response['FailedRecordCount']
                success_count += len(batch) - response['FailedRecordCount']
                
                if response['FailedRecordCount'] > 0:
                    logger.warning(f"Batch had {response['FailedRecordCount']} failed records")
                
            except Exception as e:
                logger.error(f"Error sending batch: {e}")
                failed_count += len(batch)
        
        self.records_sent += success_count
        self.records_failed += failed_count
        
        return {'success': success_count, 'failed': failed_count}
    
    def stream_from_csv(
        self,
        csv_file: str,
        rate: float = 10.0,
        max_records: Optional[int] = None,
        use_batching: bool = True,
        batch_size: int = 100
    ) -> None:
        """
        Stream data from CSV file to Kinesis
        
        Args:
            csv_file: Path to CSV file
            rate: Records per second (default: 10)
            max_records: Maximum number of records to send (None = all)
            use_batching: Whether to use batch API (more efficient)
            batch_size: Size of batches when using batch API
        """
        logger.info(f"Loading data from {csv_file}")
        
        try:
            df = pd.read_csv(csv_file)
            logger.info(f"Loaded {len(df)} records")
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return
        
        # Limit records if specified
        if max_records:
            df = df.head(max_records)
            logger.info(f"Limited to {max_records} records")
        
        # Calculate delay between sends
        delay = 1.0 / rate if rate > 0 else 0
        
        start_time = time.time()
        
        if use_batching:
            # Send in batches
            for i in range(0, len(df), batch_size):
                batch_df = df.iloc[i:i + batch_size]
                records = batch_df.to_dict('records')
                
                # Add metadata
                # Add metadata
                for record in records:
                    record['producer_timestamp'] = datetime.utcnow().isoformat()
                    record['id'] = str(record.get('tweet_id', i))  # use existing tweet_idid'] = hashlib.md5(content.encode()).hexdigest()
                
                
                result = self.send_batch(records)
                logger.info(f"Batch {i//batch_size + 1}: Sent {result['success']} records, Failed {result['failed']}")
                
                # Rate limiting
                if delay > 0:
                    time.sleep(delay * batch_size)
        else:
            # Send individually
            for idx, row in df.iterrows():
                record = row.to_dict()
                record['producer_timestamp'] = datetime.utcnow().isoformat()
                
                # Use tweet index as partition key for distribution
                partition_key = str(record.get('Unnamed: 0', idx))
                
                self.send_record(record, partition_key)
                
                # Rate limiting
                if delay > 0:
                    time.sleep(delay)
        
        elapsed_time = time.time() - start_time
        actual_rate = self.records_sent / elapsed_time if elapsed_time > 0 else 0
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Streaming complete!")
        logger.info(f"Total records sent: {self.records_sent}")
        logger.info(f"Total records failed: {self.records_failed}")
        logger.info(f"Elapsed time: {elapsed_time:.2f} seconds")
        logger.info(f"Actual rate: {actual_rate:.2f} records/second")
        logger.info(f"{'='*60}")
    
    def stream_from_jsonl(
        self,
        jsonl_file: str,
        rate: float = 10.0,
        max_records: Optional[int] = None,
        use_batching: bool = True,
        batch_size: int = 100
    ) -> None:
        """
        Stream data from JSONL file to Kinesis
        
        Args:
            jsonl_file: Path to JSONL file
            rate: Records per second (default: 10)
            max_records: Maximum number of records to send (None = all)
            use_batching: Whether to use batch API
            batch_size: Size of batches when using batch API
        """
        logger.info(f"Loading data from {jsonl_file}")
        
        records = []
        try:
            with open(jsonl_file, 'r') as f:
                for i, line in enumerate(f):
                    if max_records and i >= max_records:
                        break
                    records.append(json.loads(line.strip()))
            
            logger.info(f"Loaded {len(records)} records")
        except Exception as e:
            logger.error(f"Error loading JSONL: {e}")
            return
        
        # Convert to DataFrame for consistent handling
        df = pd.DataFrame(records)
        self.stream_from_csv_dataframe(df, rate, use_batching, batch_size)
    
    def stream_from_csv_dataframe(
        self,
        df: pd.DataFrame,
        rate: float = 10.0,
        use_batching: bool = True,
        batch_size: int = 100
    ) -> None:
        """
        Stream data from pandas DataFrame to Kinesis
        """
        delay = 1.0 / rate if rate > 0 else 0
        start_time = time.time()
        
        if use_batching:
            for i in range(0, len(df), batch_size):
                batch_df = df.iloc[i:i + batch_size]
                records = batch_df.to_dict('records')
                for record in records:
                    record['producer_timestamp'] = datetime.utcnow().isoformat()
                    record['id'] = str(record.get('tweet_id', i))  # use existing tweet_idid'] = hashlib.md5(content.encode()).hexdigest()
                
                result = self.send_batch(records)
                
                if delay > 0:
                    time.sleep(delay * batch_size)
        
        elapsed_time = time.time() - start_time
        actual_rate = self.records_sent / elapsed_time if elapsed_time > 0 else 0
        
        logger.info(f"Streaming complete! Sent {self.records_sent} records at {actual_rate:.2f} records/sec")


def main():
    """
    Main entry point for command-line usage
    """
    parser = argparse.ArgumentParser(
        description='Stream tweet data to AWS Kinesis for hate speech detection'
    )
    
    parser.add_argument(
        '--stream-name',
        type=str,
        required=True,
        help='Name of the Kinesis stream'
    )
    
    parser.add_argument(
        '--input-file',
        type=str,
        required=True,
        help='Path to input CSV or JSONL file'
    )
    
    parser.add_argument(
        '--rate',
        type=float,
        default=10.0,
        help='Records per second (default: 10)'
    )
    
    parser.add_argument(
        '--max-records',
        type=int,
        default=None,
        help='Maximum number of records to send (default: all)'
    )
    
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region (default: us-east-1)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=100,
        help='Batch size for sending records (default: 100)'
    )
    
    parser.add_argument(
        '--no-batching',
        action='store_true',
        help='Disable batch API (send records individually)'
    )
    
    parser.add_argument(
        '--verify-only',
        action='store_true',
        help='Only verify stream exists and exit'
    )
    
    args = parser.parse_args()
    
    # Initialize producer
    producer = KinesisProducer(
        stream_name=args.stream_name,
        region_name=args.region
    )
    
    # Verify stream
    if not producer.verify_stream():
        logger.error("Stream verification failed. Exiting.")
        sys.exit(1)
    
    if args.verify_only:
        logger.info("Stream verification successful. Exiting.")
        sys.exit(0)
    
    # Determine file type and stream
    if args.input_file.endswith('.jsonl'):
        producer.stream_from_jsonl(
            args.input_file,
            rate=args.rate,
            max_records=args.max_records,
            use_batching=not args.no_batching,
            batch_size=args.batch_size
        )
    else:
        producer.stream_from_csv(
            args.input_file,
            rate=args.rate,
            max_records=args.max_records,
            use_batching=not args.no_batching,
            batch_size=args.batch_size
        )


if __name__ == '__main__':
    main()

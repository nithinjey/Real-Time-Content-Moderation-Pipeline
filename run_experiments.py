import subprocess
import time
import argparse
import boto3
import csv
from decimal import Decimal
from pathlib import Path
import sys

def export_dynamo_to_csv(table_name, output_file='experiment_results.csv', region='us-east-1'):
    dynamodb = boto3.resource('dynamodb', region_name=region)
    table = dynamodb.Table(table_name)
    
    fields = [
        'tweet_id', 'timestamp', 'inference_time_ms', 'lambda_processing_time_ms',
        'kinesis_approximate_arrival', 'producer_timestamp', 'kinesis_sequence_number',
    ]
    
    items = []
    resp = table.scan()
    items.extend(resp['Items'])
    while 'LastEvaluatedKey' in resp:
        resp = table.scan(ExclusiveStartKey=resp['LastEvaluatedKey'])
        items.extend(resp['Items'])
    
    print(f"  Fetched {len(items)} records")
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for item in items:
            row = {k: float(v) if isinstance(v, Decimal) else v for k, v in item.items()}
            writer.writerow(row)
    
    print(f"  Exported to {output_file}")

STREAM_NAME = "hate-speech-detection-stream"
INPUT_FILE = "data/processed/stream_data.jsonl"
RATE = 10
MAX_RECORDS = 1000
TABLE_NAME = "hate-speech-results"
REGION = "us-east-1"
OUTPUT_DIR = Path("experiments")


BATCH_SIZES = [1, 5, 10, 25, 50, 100, 200, 500]

def delete_and_recreate_table():
    print("  Deleting table...")
    subprocess.run(f"aws dynamodb delete-table --table-name {TABLE_NAME} --region {REGION}", shell=True, check=True)
    print("  Waiting for deletion...")
    subprocess.run(f"aws dynamodb wait table-not-exists --table-name {TABLE_NAME} --region {REGION}", shell=True, check=True)
    print("  Creating table...")
    subprocess.run(
        f"aws dynamodb create-table "
        f"--table-name {TABLE_NAME} "
        f"--attribute-definitions AttributeName=tweet_id,AttributeType=S "
        f"--key-schema AttributeName=tweet_id,KeyType=HASH "
        f"--billing-mode PAY_PER_REQUEST "
        f"--region {REGION}",
        shell=True, check=True
    )
    print("  Waiting for table to be ready...")
    subprocess.run(f"aws dynamodb wait table-exists --table-name {TABLE_NAME} --region {REGION}", shell=True, check=True)
    print("  Table ready.")

def run_producer(batch_size):
    subprocess.run(
        f'"{sys.executable}" src/streaming/kinesis_producer.py '
        f"--stream-name {STREAM_NAME} "
        f"--input-file {INPUT_FILE} "
        f"--rate {RATE} "
        f"--max-records {MAX_RECORDS} "
        f"--batch-size {batch_size}",
        shell=True, check=True
    )

def run_experiments(model_name):
    OUTPUT_DIR.mkdir(exist_ok=True)

    for batch_size in BATCH_SIZES:
        print(f"\n{'='*50}")
        print(f"Model: {model_name} | Batch size: {batch_size}")
        print(f"{'='*50}")

        delete_and_recreate_table()

        print("  Streaming records...")
        run_producer(batch_size)

        print("  Waiting for pipeline to flush...")
        time.sleep(5)

        output_path = OUTPUT_DIR / f"{model_name}_{batch_size}.csv"
        print(f"  Exporting to {output_path}...")
        export_dynamo_to_csv(TABLE_NAME, output_file=str(output_path), region=REGION)

        print(f"  Done — saved {output_path}")

    print(f"\nAll experiments complete. CSVs in ./{OUTPUT_DIR}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="e.g. 'neuralnet' or 'logistic'")
    args = parser.parse_args()

    run_experiments(args.model)
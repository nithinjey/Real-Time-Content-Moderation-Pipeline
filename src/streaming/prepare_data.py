import pandas as pd
import json
import re
from pathlib import Path

def preprocess_text(text):
    """
    Clean and preprocess tweet text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions and hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def prepare_streaming_data(
    input_csv='labeled_data.csv',
    output_csv='data/processed/preprocessed_tweets.csv',
    output_jsonl='data/processed/stream_data.jsonl'
):
    """
    Prepare data for streaming
    
    Args:
        input_csv: Path to raw labeled_data.csv
        output_csv: Path to save preprocessed CSV
        output_jsonl: Path to save JSONL format
    """
    print(f"Loading data from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print(f"Original dataset: {len(df)} records")
    print(f"Columns: {df.columns.tolist()}")
    
    # Preprocess tweets
    print("Preprocessing text...")
    df['cleaned_tweet'] = df['tweet'].apply(preprocess_text)
    
    # Remove empty tweets after preprocessing
    df = df[df['cleaned_tweet'].str.strip() != '']
    print(f"After removing empty tweets: {len(df)} records")
    
    # Create output directories if they don't exist
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    
    # Save preprocessed CSV
    print(f"Saving preprocessed CSV to {output_csv}...")
    df.to_csv(output_csv, index=False)
    
    # Save JSONL format (more efficient for streaming)
    print(f"Saving JSONL format to {output_jsonl}...")
    with open(output_jsonl, 'w') as f:
        for _, row in df.iterrows():
            record = {
                'tweet_id': row.get('Unnamed: 0', ''),
                'original_tweet': row['tweet'],
                'cleaned_tweet': row['cleaned_tweet'],
                'class': int(row['class']),
                'hate_speech_count': int(row['hate_speech']),
                'offensive_language_count': int(row['offensive_language']),
                'neither_count': int(row['neither']),
                'annotator_count': int(row['count'])
            }
            f.write(json.dumps(record) + '\n')
    
    print("\n" + "="*60)
    print("Data preparation complete!")
    print(f"Total records: {len(df)}")
    print(f"\nClass distribution:")
    print(df['class'].value_counts().sort_index())
    print(f"\nOutput files:")
    print(f"  - CSV: {output_csv}")
    print(f"  - JSONL: {output_jsonl}")
    print("="*60)


if __name__ == '__main__':
    prepare_streaming_data()

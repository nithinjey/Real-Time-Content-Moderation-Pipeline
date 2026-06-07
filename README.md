# Real-Time Content Moderation Pipeline

A distributed streaming ML inference system built on AWS. Ingests tweet-scale text via **Kinesis**, runs binary hate-speech classification using containerized models in **Lambda + ECR**, and stores results in **DynamoDB** in real time.

> **Key finding:** ~450ms of per-invocation overhead (DynamoDB writes + deserialization) is model-independent and sets a latency floor regardless of model choice. Switching from DistilBERT to logistic regression reduced inference time by ~50×, but only shaved ~20% off end-to-end latency.

---

## Architecture

![Pipeline architecture](architecture.svg)


**Services used:** Kinesis · Lambda · ECR · DynamoDB · CloudWatch  
**Region:** us-east-1

---

## Models

| Model | Framework | Inference time | P99 E2E latency | Notes |
|---|---|---|---|---|
| DistilBERT (fine-tuned) | PyTorch | ~202ms median, up to ~391ms | >79,000ms at batch=5 | Optimal batch size ~50 |
| Logistic Regression | scikit-learn | ~0.7ms median, up to ~8ms | <3,825ms all batch sizes | 288× faster inference than DistilBERT |

Both models classify tweets as **harmful (1)** or **non-harmful (0)** using the [Twitter Hate Speech & Offensive Language dataset](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset) (~25K labeled tweets).

---

## Key Findings

### 1. Batch size vs. latency (DistilBERT)
- **Batch size 1:** End-to-end latency spikes to ~40,000ms due to Lambda cold starts on every invocation
- **Batch size ~50:** Cold start cost amortized, Kinesis buffering delay not yet significant (Optimal Choice)
- **Batch size >50:** Latency climbs again as Kinesis buffering delay and per-invocation processing cost increases

### 2. DistilBERT vs. logistic regression
- Logistic regression P99 stayed under ~2,000ms at all batch sizes; DistilBERT P99 exceeded 80,000ms at small batch sizes
- DistilBERT costs ~50× more in Lambda compute per million messages ($3.51 vs $0.07 per 1M msgs)

### 3. The ~450ms fixed overhead floor
~450ms of Lambda processing time is non-inference, model-independent overhead (DynamoDB writes and payload deserialization). Optimizing this layer (e.g., async writes, batched DynamoDB puts) would yield more latency improvement than further model compression.

---

## Cost Analysis

Pricing based on AWS us-east-1 rates.

| Scale | Msgs/month | Kinesis | Lambda | DynamoDB | Total/mo |
|---|---|---|---|---|---|
| Experiment (baseline) | ~1K | $0.03 | $0.00 | $0.001 | ~$0.33 |
| 10× | ~300K | $11.16 | ~$0.50 | ~$0.19 | ~$12.65 |
| 100× | ~3M | $11.16 | ~$5.00 | ~$1.88 | ~$20.34 |
| Twitter-scale | ~150M | ~$223 | ~$1,200 | ~$94 | ~$1,667 |

**Notes:**
- Kinesis dominates at 10–100× due to the flat $0.015/shard-hr charge regardless of traffic
- Lambda is nearly free at small scales due to the permanent free tier (1M req + 400K GB-sec/mo)
- ECR storage is a flat ~$0.30/mo for both model images
- Twitter-scale Lambda cost assumes DistilBERT; switching to logistic regression reduces Lambda line to ~$25/mo

---

## Dataset

[Twitter Hate Speech and Offensive Language Dataset](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset)

~25K labeled tweets, binary classification: hate speech / offensive vs. non-offensive.

Preprocessing: lowercased, stopwords removed, URLs and mentions stripped. TF-IDF features for logistic regression; tokenized with DistilBERT tokenizer for the transformer model.

---

## Repo Structure

```
├── data/                               # Files Associated with Dataset
├── DistilBertModel/                    # Model Tokenizer, Config, DockerFile, Notebook
├── LogisticRegModel/                   # Model Files, Training, DockerFile
├── lambda_code/                        # Shared Lambda dependencies layer
├── src/                                # Dynamo + Streaming Handling, Misc. 
├── experiments/                        # Raw result CSVs (one per model × batch size)
├── architecture.svg                    # Pipeline architecture diagram
├── command_reference.txt               # AWS CLI commands reference
├── cross_experiment_analysis.png       # Static results plot
├── requirements.txt                    # Python dependencies
├── results.html                        # Interactive results dashboard
├── run_pipeline.sh                     # End-to-end pipeline runner
├── run_experiments.py                  # Batch size / latency sweep
└── run_analysis.py                     # Generates plots from experiment CSVs
```

---

## Setup & Reproduction

### Prerequisites
- AWS CLI configured (`aws configure`) with access to Kinesis, Lambda, DynamoDB, ECR
- Python 3.10+ with `pip install -r requirements.txt`
- Docker (for rebuilding model images)

### Running the pipeline

```bash
# 1. Create the Kinesis stream
aws kinesis create-stream --stream-name hate-speech-detection-stream --shard-count 1

# 2. Wait for ACTIVE status
aws kinesis describe-stream-summary --stream-name hate-speech-detection-stream

# 3. Attach Lambda trigger (see command_reference.txt for full commands)

# 4. Run
bash run_pipeline.sh

# 5. Clean up (Avoid uneccessary Kinesis charges)
aws kinesis delete-stream --stream-name hate-speech-detection-stream
```

### Reproducing experiments

```bash
python run_experiments.py --model_name distilbert   # or logistic
python analysis.py
```

Results are saved to `experiments/` as CSV files.

---

## Experiment Results

![Cross-experiment analysis](cross_experiment_analysis.png)

---

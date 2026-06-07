import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path
import re

def load_experiments(folder='experiments'):
    records = []
    for path in sorted(Path(folder).glob('*.csv')):
        # Parse model and batch size from filename
        match = re.match(r'(.+)_(\d+)\.csv', path.name)
        if not match:
            print(f"Skipping {path.name} — expected format model_batchsize.csv")
            continue
        model, batch_size = match.group(1), int(match.group(2))

        df = pd.read_csv(path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['producer_timestamp'] = pd.to_datetime(df['producer_timestamp'])
        df['kinesis_approximate_arrival'] = pd.to_numeric(df['kinesis_approximate_arrival'])
        df['kinesis_arrival_dt'] = pd.to_datetime(df['kinesis_approximate_arrival'], unit='s')

        df['producer_to_kinesis_ms'] = (df['kinesis_arrival_dt'] - df['producer_timestamp']).dt.total_seconds() * 1000
        df['kinesis_to_lambda_ms'] = (df['timestamp'] - df['kinesis_arrival_dt']).dt.total_seconds() * 1000
        df['end_to_end_ms'] = (df['timestamp'] - df['producer_timestamp']).dt.total_seconds() * 1000
        df['model'] = model
        df['batch_size'] = batch_size
        records.append(df)

    if not records:
        raise ValueError(f"No valid CSVs found in '{folder}'")

    return pd.concat(records, ignore_index=True)

def plot_experiments(folder='experiments'):
    df = load_experiments(folder)
    models = df['model'].unique()
    batch_sizes = sorted(df['batch_size'].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    model_colors = dict(zip(models, colors))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Cross-Experiment Latency Analysis', fontsize=14)

    ax = axes[0]
    metrics = {
        'End-to-End': 'end_to_end_ms',
        'Inference': 'inference_time_ms',
        'Lambda Total': 'lambda_processing_time_ms',
    }
    linestyles = ['-', '--', ':']
    for model, color in model_colors.items():
        mdf = df[df['model'] == model]
        for (label, col), ls in zip(metrics.items(), linestyles):
            stats = mdf.groupby('batch_size')[col].median()
            ax.plot(stats.index, stats.values, marker='o', linestyle=ls,
                    color=color, label=f'{model} — {label}')

    ax.set_title('Median Latency vs Batch Size')
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('ms')
    ax.set_xticks(batch_sizes)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    percentiles = [50, 95, 99]
    p_styles = ['-', '--', ':']
    for model, color in model_colors.items():
        mdf = df[df['model'] == model]
        for p, ls in zip(percentiles, p_styles):
            stats = mdf.groupby('batch_size')['end_to_end_ms'].quantile(p / 100)
            ax.plot(stats.index, stats.values, marker='s', linestyle=ls,
                    color=color, label=f'{model} P{p}')

    ax.set_title('End-to-End Latency Percentiles vs Batch Size')
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('ms')
    ax.set_xticks(batch_sizes)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    plot_data = [df[df['model'] == m]['inference_time_ms'].dropna().values for m in models]
    parts = ax.violinplot(plot_data, positions=range(len(models)), showmedians=True)
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=15)
    ax.set_title('Inference Time Distribution by Model')
    ax.set_ylabel('ms')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('cross_experiment_analysis.png', dpi=150)
    plt.show()
    print("Saved to cross_experiment_analysis.png")


plot_experiments('experiments')
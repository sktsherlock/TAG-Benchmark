"""
Universal script to load and analyze WebKB datasets (Texas, Wisconsin, Cornell)
Calculates key statistics including homophily ratio
"""

import csv
import argparse
from pathlib import Path
from collections import Counter


def load_dataset(dataset_name):
    """Load a WebKB dataset by name"""
    data_root = Path(f"data/webkb/{dataset_name}")
    csv_file = data_root / f"{dataset_name}.csv"
    txt_file = data_root / f"{dataset_name}.txt"

    if not csv_file.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_file}")

    # Load CSV data
    nodes = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes.append(row)

    # Load text data
    texts = []
    if txt_file.exists():
        with open(txt_file, 'r') as f:
            texts = [line.strip() for line in f]

    return nodes, texts


def calculate_homophily_ratio(nodes):
    """
    Calculate homophily ratio: fraction of edges connecting nodes with same label
    """
    same_label_edges = 0
    total_edges = 0

    for node in nodes:
        node_id = int(node['node_id'])
        node_label = int(node['label'])
        neighbors = eval(node['neighbor_ids']) if node['neighbor_ids'] else []

        for neighbor_id in neighbors:
            total_edges += 1

            # Find neighbor's label
            neighbor_node = next((n for n in nodes if int(n['node_id']) == neighbor_id), None)
            if neighbor_node:
                neighbor_label = int(neighbor_node['label'])
                if node_label == neighbor_label:
                    same_label_edges += 1

    homophily_ratio = same_label_edges / total_edges if total_edges > 0 else 0
    return homophily_ratio, same_label_edges, total_edges


def analyze_dataset(dataset_name):
    """Analyze a WebKB dataset and return statistics"""
    print(f"\n{'='*80}")
    print(f"ANALYZING {dataset_name.upper()} DATASET")
    print(f"{'='*80}")

    # Load dataset
    nodes, texts = load_dataset(dataset_name)
    print(f"\n✓ Loaded {len(nodes)} nodes")

    # Basic statistics
    stats = {
        'dataset': dataset_name,
        'num_nodes': len(nodes),
        'num_texts': len(texts)
    }

    # Count edges
    total_edges = 0
    neighbor_counts = []
    for node in nodes:
        neighbors = eval(node['neighbor_ids']) if node['neighbor_ids'] else []
        neighbor_counts.append(len(neighbors))
        total_edges += len(neighbors)

    stats['num_edges'] = total_edges
    stats['avg_degree'] = total_edges / len(nodes) if len(nodes) > 0 else 0

    # Label distribution
    label_counts = Counter(int(node['label']) for node in nodes)
    stats['num_labels'] = len(label_counts)
    stats['label_distribution'] = dict(label_counts)

    # Category distribution
    category_counts = Counter(node['category'] for node in nodes)
    stats['category_distribution'] = dict(category_counts)

    # Text statistics
    text_lengths = [int(node['len']) for node in nodes]
    text_lengths_sorted = sorted(text_lengths)
    n = len(text_lengths)

    stats['text_min'] = min(text_lengths)
    stats['text_max'] = max(text_lengths)
    stats['text_mean'] = sum(text_lengths) / len(text_lengths)
    stats['text_median'] = text_lengths_sorted[n // 2]

    # Graph statistics
    stats['nodes_with_neighbors'] = sum(1 for c in neighbor_counts if c > 0)
    stats['isolated_nodes'] = sum(1 for c in neighbor_counts if c == 0)
    stats['min_degree'] = min(neighbor_counts)
    stats['max_degree'] = max(neighbor_counts)
    stats['mean_degree'] = sum(neighbor_counts) / len(neighbor_counts)

    # Homophily ratio
    homophily_ratio, same_label_edges, total_edges = calculate_homophily_ratio(nodes)
    stats['homophily_ratio'] = homophily_ratio
    stats['same_label_edges'] = same_label_edges
    stats['total_edges'] = total_edges

    return stats


def print_statistics(stats):
    """Pretty print dataset statistics"""
    print(f"\n{'─'*80}")
    print("DATASET STATISTICS")
    print(f"{'─'*80}")

    print(f"\n📊 BASIC INFO:")
    print(f"   Dataset: {stats['dataset']}")
    print(f"   Number of nodes: {stats['num_nodes']}")
    print(f"   Number of edges: {stats['num_edges']}")
    print(f"   Average degree: {stats['avg_degree']:.2f}")
    print(f"   Number of labels: {stats['num_labels']}")

    print(f"\n🔗 HOMOPHILY:")
    print(f"   Homophily ratio: {stats['homophily_ratio']:.4f}")
    print(f"   Same-label edges: {stats['same_label_edges']}")
    print(f"   Total edges: {stats['total_edges']}")
    print(f"   Different-label edges: {stats['total_edges'] - stats['same_label_edges']}")

    print(f"\n🏷️  LABEL DISTRIBUTION:")
    label_names = {0: 'course', 1: 'project', 2: 'student', 3: 'faculty', 4: 'unknown'}
    for label_id in sorted(stats['label_distribution'].keys()):
        count = stats['label_distribution'][label_id]
        label_name = label_names.get(label_id, f'label_{label_id}')
        percentage = (count / stats['num_nodes']) * 100
        print(f"   Label {label_id} ({label_name:8s}): {count:4d} nodes ({percentage:5.1f}%)")

    print(f"\n📁 CATEGORY DISTRIBUTION:")
    for category, count in sorted(stats['category_distribution'].items(), key=lambda x: -x[1]):
        percentage = (count / stats['num_nodes']) * 100
        print(f"   {category:10s}: {count:4d} nodes ({percentage:5.1f}%)")

    print(f"\n📝 TEXT STATISTICS:")
    print(f"   Min length: {stats['text_min']:,} characters")
    print(f"   Max length: {stats['text_max']:,} characters")
    print(f"   Mean length: {stats['text_mean']:,.1f} characters")
    print(f"   Median length: {stats['text_median']:,.1f} characters")

    print(f"\n🕸️  GRAPH STRUCTURE:")
    print(f"   Nodes with neighbors: {stats['nodes_with_neighbors']} ({stats['nodes_with_neighbors']/stats['num_nodes']*100:.1f}%)")
    print(f"   Isolated nodes: {stats['isolated_nodes']} ({stats['isolated_nodes']/stats['num_nodes']*100:.1f}%)")
    print(f"   Min degree: {stats['min_degree']}")
    print(f"   Max degree: {stats['max_degree']}")
    print(f"   Mean degree: {stats['mean_degree']:.2f}")


def compare_datasets(all_stats):
    """Compare statistics across multiple datasets"""
    print(f"\n\n{'='*80}")
    print("DATASET COMPARISON")
    print(f"{'='*80}")

    # Create comparison table
    datasets = [s['dataset'] for s in all_stats]

    print(f"\n{'Metric':<30} {datasets[0]:>12} {datasets[1]:>12} {datasets[2]:>12}")
    print("─" * 80)

    metrics = [
        ('Nodes', 'num_nodes', '{}'),
        ('Edges', 'num_edges', '{}'),
        ('Avg Degree', 'avg_degree', '{:.2f}'),
        ('Homophily Ratio', 'homophily_ratio', '{:.4f}'),
        ('# Labels', 'num_labels', '{}'),
        ('Isolated Nodes', 'isolated_nodes', '{}'),
        ('Isolated %', lambda s: s['isolated_nodes']/s['num_nodes']*100, '{:.1f}%'),
        ('Max Degree', 'max_degree', '{}'),
        ('Mean Text Length', 'text_mean', '{:.0f}'),
        ('Median Text Length', 'text_median', '{:.0f}'),
    ]

    for metric_name, metric_key, fmt in metrics:
        values = []
        for s in all_stats:
            if callable(metric_key):
                val = metric_key(s)
            else:
                val = s[metric_key]
            values.append(fmt.format(val))

        print(f"{metric_name:<30} {values[0]:>12} {values[1]:>12} {values[2]:>12}")

    print("\n" + "─" * 80)
    print("LABEL DISTRIBUTION COMPARISON")
    print("─" * 80)

    label_names = {0: 'course', 1: 'project', 2: 'student', 3: 'faculty', 4: 'unknown'}
    all_labels = set()
    for s in all_stats:
        all_labels.update(s['label_distribution'].keys())

    print(f"\n{'Label':<15} {datasets[0]:>20} {datasets[1]:>20} {datasets[2]:>20}")
    print("─" * 80)

    for label_id in sorted(all_labels):
        label_name = label_names.get(label_id, f'label_{label_id}')
        values = []
        for s in all_stats:
            count = s['label_distribution'].get(label_id, 0)
            pct = (count / s['num_nodes']) * 100
            values.append(f"{count:4d} ({pct:5.1f}%)")

        print(f"{label_id} ({label_name:8s}) {values[0]:>20} {values[1]:>20} {values[2]:>20}")


def main():
    parser = argparse.ArgumentParser(description='Analyze WebKB datasets')
    parser.add_argument('--dataset', type=str, choices=['Texas', 'Wisconsin', 'Cornell', 'all'],
                        default='all', help='Dataset to analyze (default: all)')

    args = parser.parse_args()

    datasets_to_analyze = ['Texas', 'Wisconsin', 'Cornell'] if args.dataset == 'all' else [args.dataset]

    all_stats = []

    for dataset_name in datasets_to_analyze:
        try:
            stats = analyze_dataset(dataset_name)
            print_statistics(stats)
            all_stats.append(stats)
        except Exception as e:
            print(f"\n❌ Error analyzing {dataset_name}: {e}")

    # If analyzing all datasets, show comparison
    if len(all_stats) > 1:
        compare_datasets(all_stats)

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()

"""
Simple script to load and inspect the Texas dataset (no heavy dependencies)
"""

import csv
import json
from pathlib import Path
from collections import Counter

# Dataset paths
DATA_ROOT = Path("data/webkb/Texas")
CSV_FILE = DATA_ROOT / "Texas.csv"
TXT_FILE = DATA_ROOT / "Texas.txt"

print("=" * 80)
print("TEXAS DATASET INSPECTION")
print("=" * 80)

# 1. Load CSV data
print("\n[1] Loading CSV data...")
nodes = []
with open(CSV_FILE, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        nodes.append(row)
print(f"✓ Loaded {len(nodes)} nodes from CSV")

# 2. Load text data
print("\n[2] Loading text data...")
with open(TXT_FILE, 'r') as f:
    texts = [line.strip() for line in f]
print(f"✓ Loaded {len(texts)} text entries")

print("\n" + "=" * 80)
print("KEY INFORMATION SUMMARY")
print("=" * 80)

# Dataset size
print(f"\n📊 DATASET SIZE:")
print(f"   - Number of nodes: {len(nodes)}")

# Count edges
total_edges = 0
for node in nodes:
    neighbors = eval(node['neighbor_ids']) if node['neighbor_ids'] else []
    total_edges += len(neighbors)
print(f"   - Number of directed edges: {total_edges}")
print(f"   - Average out-degree: {total_edges / len(nodes):.2f}")

# Label distribution
print(f"\n🏷️  LABEL DISTRIBUTION:")
label_names = {0: 'course', 1: 'project', 2: 'student', 3: 'faculty', 4: 'unknown'}
label_counts = Counter(int(node['label']) for node in nodes)
for label_id in sorted(label_counts.keys()):
    count = label_counts[label_id]
    label_name = label_names.get(label_id, f'label_{label_id}')
    percentage = (count / len(nodes)) * 100
    print(f"   - Label {label_id} ({label_name}): {count} nodes ({percentage:.1f}%)")

# Category distribution
print(f"\n📁 CATEGORY DISTRIBUTION:")
category_counts = Counter(node['category'] for node in nodes)
for category, count in category_counts.most_common():
    percentage = (count / len(nodes)) * 100
    print(f"   - {category}: {count} nodes ({percentage:.1f}%)")

# Text statistics
print(f"\n📝 TEXT STATISTICS:")
text_lengths = [int(node['len']) for node in nodes]
text_lengths_sorted = sorted(text_lengths)
n = len(text_lengths)
print(f"   - Min text length: {min(text_lengths)} characters")
print(f"   - Max text length: {max(text_lengths)} characters")
print(f"   - Mean text length: {sum(text_lengths) / len(text_lengths):.1f} characters")
print(f"   - Median text length: {text_lengths_sorted[n // 2]:.1f} characters")

# Graph statistics
print(f"\n🕸️  GRAPH STRUCTURE:")
neighbor_counts = []
for node in nodes:
    neighbors = eval(node['neighbor_ids']) if node['neighbor_ids'] else []
    neighbor_counts.append(len(neighbors))

print(f"   - Nodes with neighbors: {sum(1 for c in neighbor_counts if c > 0)}")
print(f"   - Nodes without neighbors: {sum(1 for c in neighbor_counts if c == 0)}")
print(f"   - Min degree: {min(neighbor_counts)}")
print(f"   - Max degree: {max(neighbor_counts)}")
print(f"   - Mean degree: {sum(neighbor_counts) / len(neighbor_counts):.2f}")

print("\n" + "=" * 80)
print("NODE-LEVEL TEXT EXAMPLES")
print("=" * 80)

# Show examples from different labels
print("\n📖 Examples from each category:\n")

for label_id in sorted(set(int(node['label']) for node in nodes)):
    label_name = label_names.get(label_id, f'label_{label_id}')

    # Find first node with this label
    sample = None
    for node in nodes:
        if int(node['label']) == label_id:
            sample = node
            break

    if sample is None:
        continue

    print(f"\n{'─' * 80}")
    print(f"EXAMPLE - Label {label_id}: {label_name.upper()}")
    print(f"{'─' * 80}")
    print(f"Node ID: {sample['node_id']}")
    print(f"Category: {sample['category']}")
    print(f"URL: {sample['url']}")
    print(f"Text length: {sample['len']} characters")

    # Parse neighbors
    neighbors = eval(sample['neighbor_ids']) if sample['neighbor_ids'] else []
    print(f"Number of neighbors: {len(neighbors)}")
    if len(neighbors) > 0:
        print(f"Neighbor IDs (first 10): {neighbors[:10]}")

    # Show text content (truncated)
    text_content = sample['raw_text']
    print(f"\nText content (first 500 chars):")
    print("-" * 80)
    if len(text_content) > 500:
        print(text_content[:500] + "...")
    else:
        print(text_content)
    print("-" * 80)

print("\n" + "=" * 80)
print("SAMPLE GRAPH EDGES")
print("=" * 80)

# Show sample edges
print(f"\nFirst 20 edges:")
edge_count = 0
for node in nodes:
    node_id = int(node['node_id'])
    node_cat = node['category']
    neighbors = eval(node['neighbor_ids']) if node['neighbor_ids'] else []

    for neighbor_id in neighbors:
        if edge_count >= 20:
            break

        # Find neighbor category
        neighbor_node = next((n for n in nodes if int(n['node_id']) == neighbor_id), None)
        neighbor_cat = neighbor_node['category'] if neighbor_node else 'unknown'

        print(f"   Edge {edge_count}: {node_id} ({node_cat}) → {neighbor_id} ({neighbor_cat})")
        edge_count += 1

    if edge_count >= 20:
        break

print("\n" + "=" * 80)
print("DETAILED TEXT EXAMPLES (Node-Level Text)")
print("=" * 80)

# Show more detailed examples
print("\n📄 Detailed text examples for different node types:\n")

examples_to_show = []
for label_id in sorted(set(int(node['label']) for node in nodes)):
    for node in nodes:
        if int(node['label']) == label_id:
            examples_to_show.append(node)
            break

for i, sample in enumerate(examples_to_show):
    label_id = int(sample['label'])
    label_name = label_names.get(label_id, f'label_{label_id}')
    node_id = int(sample['node_id'])

    print(f"\n{'═' * 80}")
    print(f"NODE {node_id} - {label_name.upper()} (Label {label_id})")
    print(f"{'═' * 80}")

    print(f"\nBasic Information:")
    print(f"  • URL: {sample['url']}")
    print(f"  • Category: {sample['category']}")
    print(f"  • Text length: {sample['len']} characters")

    neighbors = eval(sample['neighbor_ids']) if sample['neighbor_ids'] else []
    print(f"  • Neighbors: {len(neighbors)} connected nodes")

    print(f"\nFull Text Content:")
    print("─" * 80)
    # Show from the TXT file (cleaner format)
    if node_id < len(texts):
        text = texts[node_id]
        print(text)
    else:
        # Fallback to CSV raw_text
        print(sample['raw_text'])
    print("─" * 80)

print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)

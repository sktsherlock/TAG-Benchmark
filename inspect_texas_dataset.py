"""
Script to load and inspect the Texas dataset from TAG-Benchmark
"""

import pandas as pd
import numpy as np
import dgl
import torch
import json
from pathlib import Path

# Dataset paths
DATA_ROOT = Path("data/webkb/Texas")
CSV_FILE = DATA_ROOT / "Texas.csv"
TXT_FILE = DATA_ROOT / "Texas.txt"
PT_FILE = DATA_ROOT / "Texas.pt"

print("=" * 80)
print("TEXAS DATASET INSPECTION")
print("=" * 80)

# 1. Load CSV data
print("\n[1] Loading CSV data...")
df = pd.read_csv(CSV_FILE)
print(f"✓ Loaded {len(df)} nodes from CSV")

# 2. Load text data
print("\n[2] Loading text data...")
with open(TXT_FILE, 'r') as f:
    texts = [line.strip() for line in f]
print(f"✓ Loaded {len(texts)} text entries")

# 3. Load DGL graph
print("\n[3] Loading DGL graph structure...")
graphs, _ = dgl.load_graphs(str(PT_FILE))
g = graphs[0]
print(f"✓ Loaded graph with {g.num_nodes()} nodes and {g.num_edges()} edges")

print("\n" + "=" * 80)
print("KEY INFORMATION SUMMARY")
print("=" * 80)

# Dataset size
print(f"\n📊 DATASET SIZE:")
print(f"   - Number of nodes: {len(df)}")
print(f"   - Number of edges: {g.num_edges()}")
print(f"   - Average degree: {g.num_edges() / g.num_nodes():.2f}")

# Label distribution
print(f"\n🏷️  LABEL DISTRIBUTION:")
label_names = {0: 'course', 1: 'project', 2: 'student', 3: 'faculty', 4: 'unknown'}
label_counts = df['label'].value_counts().sort_index()
for label_id, count in label_counts.items():
    label_name = label_names.get(label_id, f'label_{label_id}')
    percentage = (count / len(df)) * 100
    print(f"   - Label {label_id} ({label_name}): {count} nodes ({percentage:.1f}%)")

# Category distribution
print(f"\n📁 CATEGORY DISTRIBUTION:")
category_counts = df['category'].value_counts()
for category, count in category_counts.items():
    percentage = (count / len(df)) * 100
    print(f"   - {category}: {count} nodes ({percentage:.1f}%)")

# Text statistics
print(f"\n📝 TEXT STATISTICS:")
text_lengths = df['len']
print(f"   - Min text length: {text_lengths.min()} characters")
print(f"   - Max text length: {text_lengths.max()} characters")
print(f"   - Mean text length: {text_lengths.mean():.1f} characters")
print(f"   - Median text length: {text_lengths.median():.1f} characters")

# Graph statistics
print(f"\n🕸️  GRAPH STRUCTURE:")
in_degrees = g.in_degrees().numpy()
out_degrees = g.out_degrees().numpy()
print(f"   - Min degree: {min(in_degrees.min(), out_degrees.min())}")
print(f"   - Max degree: {max(in_degrees.max(), out_degrees.max())}")
print(f"   - Mean degree: {(in_degrees.mean() + out_degrees.mean()) / 2:.2f}")

# Parse neighbor information from CSV
print(f"\n🔗 NEIGHBOR INFORMATION (from CSV):")
neighbor_counts = df['neighbor_ids'].apply(lambda x: len(eval(x)) if isinstance(x, str) else 0)
print(f"   - Nodes with neighbors: {(neighbor_counts > 0).sum()}")
print(f"   - Nodes without neighbors: {(neighbor_counts == 0).sum()}")
print(f"   - Mean neighbors per node: {neighbor_counts.mean():.2f}")
print(f"   - Max neighbors: {neighbor_counts.max()}")

# Graph properties in DGL
print(f"\n⚙️  DGL GRAPH PROPERTIES:")
print(f"   - Node data keys: {list(g.ndata.keys())}")
if 'label' in g.ndata:
    print(f"   - Labels in graph: {g.ndata['label'].unique().tolist()}")
if 'feat' in g.ndata:
    print(f"   - Feature shape: {g.ndata['feat'].shape}")

print("\n" + "=" * 80)
print("NODE-LEVEL TEXT EXAMPLES")
print("=" * 80)

# Show examples from different labels
print("\n📖 Examples from each category:\n")

for label_id in sorted(df['label'].unique()):
    label_name = label_names.get(label_id, f'label_{label_id}')
    sample = df[df['label'] == label_id].iloc[0]

    print(f"\n{'─' * 80}")
    print(f"EXAMPLE - Label {label_id}: {label_name.upper()}")
    print(f"{'─' * 80}")
    print(f"Node ID: {sample['node_id']}")
    print(f"Category: {sample['category']}")
    print(f"URL: {sample['url']}")
    print(f"Text length: {sample['len']} characters")

    # Parse neighbors
    neighbors = eval(sample['neighbor_ids']) if isinstance(sample['neighbor_ids'], str) else []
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
src, dst = g.edges()
print(f"\nFirst 20 edges:")
for i in range(min(20, len(src))):
    src_label = df.loc[df['node_id'] == src[i].item(), 'category'].values
    dst_label = df.loc[df['node_id'] == dst[i].item(), 'category'].values
    src_cat = src_label[0] if len(src_label) > 0 else 'unknown'
    dst_cat = dst_label[0] if len(dst_label) > 0 else 'unknown'
    print(f"   Edge {i}: {src[i].item()} ({src_cat}) → {dst[i].item()} ({dst_cat})")

print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)

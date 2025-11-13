# WebKB Datasets - Texas, Wisconsin, Cornell

## Overview

Three text-attributed graph datasets from university CS department webpages (WebKB collection). Each node represents a webpage with text content, classified into categories: course, project, student, faculty, or unknown.

## Quick Start

```bash
# Analyze all datasets
python3 analyze_webkb_datasets.py --dataset all

# Analyze single dataset
python3 analyze_webkb_datasets.py --dataset Texas
```

## Dataset Comparison

| Metric | Texas | Wisconsin | Cornell |
|--------|-------|-----------|---------|
| **Nodes** | 187 | 265 | 191 |
| **Edges** | 328 | 530 | 293 |
| **Avg Degree** | 1.75 | 2.00 | 1.53 |
| **Homophily Ratio** | 0.116 | **0.204** | 0.126 |
| **Isolated Nodes** | 39.6% | 31.3% | **48.7%** |
| **Mean Text Length** | 1,488 | 2,110 | 2,040 |

## Key Characteristics

### Texas
- **Smallest dataset** (187 nodes)
- **Student-dominated**: 55% student pages
- **Low homophily** (11.6%): heterophilic graph
- Hub structure: homepage with 104 connections

### Wisconsin
- **Largest dataset** (265 nodes, 530 edges)
- **Faculty-dominated**: 46% faculty pages
- **Highest homophily** (20.4%): most label-consistent connections
- **Longest text**: mean 2,110 characters
- Best connected: only 31% isolated nodes

### Cornell
- **Course-dominated**: 43.5% course pages
- **Most sparse**: 48.7% isolated nodes
- **Most unknown labels**: 16.8% unclassified
- **Lowest homophily** variation from Texas

## Homophily Analysis

All three datasets exhibit **heterophilic** characteristics (homophily < 25%), meaning nodes frequently connect to different categories:

- **Wisconsin** (20.4%): Relatively higher, faculty pages link to similar pages
- **Cornell** (12.6%): Very low, course pages link across categories
- **Texas** (11.6%): Lowest, student pages link to diverse content

This makes these datasets valuable for testing GNN models on heterophilic graphs.

## Label Distribution

| Label | Texas | Wisconsin | Cornell |
|-------|-------|-----------|---------|
| **Course** | 18.2% | 8.3% | **43.5%** |
| **Project** | 9.6% | 13.2% | 8.9% |
| **Student** | **55.1%** | 28.7% | 22.0% |
| **Faculty** | 16.6% | **46.0%** | 8.9% |
| **Unknown** | 0.5% | 3.8% | 16.8% |

**Key Issue**: All datasets are **class imbalanced** with different majority classes.

## Data Location

```
data/webkb/{Texas,Wisconsin,Cornell}/
├── {dataset}.csv  - Node data with text and labels
├── {dataset}.txt  - Raw text content
└── {dataset}.pt   - DGL graph structure
```

## Use Cases

- **Heterophilic GNN research**: Low homophily ratios
- **Text-attributed graphs (TAG)**: Rich text + graph structure
- **Class imbalance handling**: Different distributions per dataset
- **Transfer learning**: Cross-dataset generalization

## Loading Methods

```python
# Simple CSV loading
import csv
nodes = list(csv.DictReader(open('data/webkb/Texas/Texas.csv')))

# DGL graph loading
import dgl
g = dgl.load_graphs('data/webkb/Texas/Texas.pt')[0][0]

# Using TAG-Benchmark loaders
from LMs.utils.data.preprocess import load_webkb_graph_structure_only
```

**Configuration**: See `LMs/utils/settings.py` for dataset metadata.

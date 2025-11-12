# Texas Dataset Review - TAG-Benchmark

## Overview

This document provides a comprehensive review of how to load the Texas dataset in the TAG-Benchmark repository, key information about the dataset, and examples of node-level text.

---

## 1. How to Load the Texas Dataset

### Dataset Location
The Texas dataset is located at: `data/webkb/Texas/`

It consists of three main files:
- **Texas.csv** - Structured data with node information and graph structure
- **Texas.txt** - Raw text content (one line per node)
- **Texas.pt** - Pre-processed DGL graph with PyTorch

### Loading Methods

#### Method 1: Direct CSV/Text Loading (Simple)

```python
import csv
from pathlib import Path

# Load CSV data
csv_file = Path("data/webkb/Texas/Texas.csv")
nodes = []
with open(csv_file, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        nodes.append(row)

# Load text data
txt_file = Path("data/webkb/Texas/Texas.txt")
with open(txt_file, 'r') as f:
    texts = [line.strip() for line in f]
```

#### Method 2: Using TAG-Benchmark's Built-in Loader

```python
from LMs.utils.data.datasets import Sequence
from LMs.utils.settings import DATA_INFO
from LMs.utils.data.preprocess import load_webkb_graph_structure_only

# Configuration
class Config:
    dataset = 'Texas'
    data = type('obj', (object,), {
        'data_root': 'data/webkb/Texas/',
        'data_name': 'Texas'
    })
    train_ratio = 0.6
    val_ratio = 0.2

cf = Config()

# Load graph structure
g, labels, split_idx = load_webkb_graph_structure_only(cf)

# Initialize sequence dataset
seq = Sequence(cf)
```

#### Method 3: Using DGL Directly

```python
import dgl

# Load the pre-processed graph
graphs, _ = dgl.load_graphs('data/webkb/Texas/Texas.pt')
g = graphs[0]

# Access graph properties
num_nodes = g.num_nodes()  # 187
num_edges = g.num_edges()  # 328 (directed)
labels = g.ndata['label']  # Node labels
```

### Key Configuration (from `LMs/utils/settings.py:64-194`)

```python
DATA_INFO = {
    'Texas': {
        'type': 'webkb',           # Dataset type
        'train_ratio': 0,          # Uses default split
        'n_labels': 5,             # 5 classification labels
        'n_nodes': 187,            # 187 nodes (web pages)
        'data_name': 'Texas',      # Data name identifier
        'max_length': 256,         # Max token length for text
        'data_root': 'data/webkb/Texas/',  # Data directory
    },
}
```

---

## 2. Key Information About the Texas Dataset

### Dataset Statistics

| Property | Value |
|----------|-------|
| **Number of nodes** | 187 |
| **Number of edges** | 328 (directed) |
| **Average degree** | 1.75 |
| **Task type** | Node classification |
| **Number of classes** | 5 |

### Label Distribution

The dataset classifies webpages from UT Austin's Computer Science department into 5 categories:

| Label ID | Category | Count | Percentage |
|----------|----------|-------|------------|
| 0 | course | 34 | 18.2% |
| 1 | project | 18 | 9.6% |
| 2 | student | 103 | 55.1% |
| 3 | faculty | 31 | 16.6% |
| 4 | unknown | 1 | 0.5% |

**Key Observation**: The dataset is imbalanced, with student pages (55.1%) being the majority class.

### Text Statistics

| Metric | Value |
|--------|-------|
| **Min text length** | 37 characters |
| **Max text length** | 14,323 characters |
| **Mean text length** | 1,487.5 characters |
| **Median text length** | 1,014 characters |

### Graph Structure Statistics

| Metric | Value |
|--------|-------|
| **Nodes with neighbors** | 113 (60.4%) |
| **Isolated nodes** | 74 (39.6%) |
| **Min degree** | 0 |
| **Max degree** | 104 |
| **Mean degree** | 1.75 |

**Key Observation**: The homepage (node 0) acts as a hub with 104 neighbors, while many nodes are isolated or have few connections.

### Data Fields (CSV Structure)

Each node in `Texas.csv` contains:
- **url**: The original webpage URL
- **raw_text**: Cleaned text content from the webpage
- **category**: Page category (course/project/student/faculty/staff)
- **node_id**: Unique identifier (0-186)
- **label**: Classification label (0-4)
- **len**: Length of text content in characters
- **neighbor_ids**: List of connected node IDs (graph edges)

---

## 3. Node-Level Text Examples

### Example 1: Course Page (Label 0)

**Node ID**: 0
**Category**: course
**URL**: http://www.cs.utexas.edu
**Text Length**: 509 characters
**Neighbors**: 104 (acts as central hub)

**Text Content**:
```
UTCS Home Page;General Information;; Faculty Recruiting 1996-97;; Department Overview;; Research Groups;; Related Programs;; Academic Information; (Admission Requirements, Course Descriptions, Catalogs);;; Department Publications;; Computing Facilities; Upcoming Events;; Public calendar;; Seminars (utcs.talks);; Visitor Schedules;Pages and People;; Classes;; Personal Pages;; Student Organizations;; Alumni Links;; Finding People;; Faculty/Staff Directory;The University;WWW Information;gripe@cs.utexas.edu;
```

**Characteristics**: This is the department homepage containing navigation links and general information. It has the highest degree centrality.

---

### Example 2: Project Page (Label 1)

**Node ID**: 1
**Category**: project
**URL**: http://www.cs.utexas.edu/users/ai-lab
**Text Length**: 1,314 characters
**Neighbors**: 8

**Text Content**:
```
UT Artificial Intelligence Laboratory;UT Artificial Intelligence Laboratory;The Artificial Intelligence Laboratory at;The University of Texas at Austin;has a distinguished history and a large number of excellent faculty and;graduate students.;U.S. News and World Report (3/18/96) ranked our AI program 5th in the nation.;The AI Lab is closely linked with the; UT Computer Science Department.; Faculty; Bob Boyer; --- Automated Theorem Proving; Robert L. Causey; --- Logic and philosophical foundations; Benjamin Kuipers; --- Qualitative Reasoning; Vladimir Lifschitz; --- Reasoning about Action; Risto Miikkulainen; --- Neural Networks; Dan Miranker --- Rule-Based Systems; Ray Mooney; --- Machine Learning; Gordon Novak ---; Automatic; Programming,; Physics; Problem-Solving.; Bruce Porter ---; Multi-Functional; Knowledge Bases; Emeritus Faculty; Woody Bledsoe (deceased Oct. 4, 1995) ---; Automated; Theorem Proving;I had a Dream (1984 AAAI Presidential; Address).; Robert F. Simmons --- In Memoriam; Postdocs; Peter Clark; Art Souther; Technical Reports and Software;FTP directories are currently available for:; AI Lab; Technical Reports;; Automated Theorem Proving Technical Reports; Kuipers; Miikkulainen; Mooney; Novak; Porter;Pointers to Other AI Labs and AI Funding Agencies;Contact: novak@cs.utexas.edu;
```

**Characteristics**: Research lab page with detailed information about faculty, research areas, and publications. Contains structured information about multiple people and topics.

---

### Example 3: Student Page (Label 2)

**Node ID**: 2
**Category**: student
**URL**: http://www.cs.utexas.edu/users/ajohn
**Text Length**: 656 characters
**Neighbors**: 1

**Text Content**:
```
Ajita John;Ajita John;PhD Candidate,;Parallel Programming Group,;Department of Computer Sciences,;University of Texas at Austin,;Hello !; My Research:;I am working on a system for automatic parallelization. The programming;framework is based on constraints, which are compiled to parallel;procedural programs.; My Advisor: Professor J.C. Browne;My Papers;My work uses the translation routines of the;CODE Parallel Programming System;If you want to contact me ...;POSTAL Computer Sciences C0500; TAY 2.124, U.T. Austin; Austin TX 78712 USA;VOICE +1 512.471.7316 (main office); +1 512.471.9735 (my office, TAYLOR 139);FAX +1 512.471.8885;ajohn@cs.utexas.edu;
```

**Characteristics**: Personal homepage with research interests, contact information, and academic details. Typical structure for graduate student pages.

---

### Example 4: Faculty Page (Label 3)

**Node ID**: 4
**Category**: faculty
**URL**: http://www.cs.utexas.edu/users/almstrum/welcome.html
**Text Length**: 2,032 characters
**Neighbors**: 1

**Text Content** (truncated):
```
Vicki L. Almstrum @ UTCS Home Page;Vicki L. Almstrum;About Me;I am an educator and a computer scientist. I am very interested in;understanding how people learn what they learn. I am particularly interested;in the learning of mathematical logic and formal methods. My doctoral;research was on the topic of Limitations in the Understanding of Mathematical;Logic by Novice Computer Science Students.;I am a lecturer at the University of Texas at Austin. In addition, I;spent the fall semester of 1995 teaching in Uppsala Sweden. My;home page;there is a link into that university.;Other interests include encouraging others to excel in mathematics and computer;science, gardening, travel, crafts such as sewing and woodworking, etc...
```

**Characteristics**: More detailed personal page with professional background, research interests, teaching information, and personal details. Faculty pages tend to be longer and more comprehensive than student pages.

---

### Example 5: Unknown/Staff Page (Label 4)

**Node ID**: 147
**Category**: staff
**URL**: http://www.cs.utexas.edu/users/souther
**Text Length**: 417 characters
**Neighbors**: 2

**Text Content**:
```
Art Souther;Art Souther;Research;Building KBs. Member of the;knowledge-based systems research group.;Contact Information; Email: souther@cs.utexas.edu; Work: (512) 471-9574; Mail:; Computer Science Department; University of Texas at Austin; Austin, Texas 78712;WWW Hotlist; Search for WWW site; Search for WWW page; Search for email address; Search for AI publication; Search for CS tech report;souther@cs.utexas.edu;
```

**Characteristics**: Brief profile page with basic contact information and research affiliation. This represents the edge case (only 1 node in this category).

---

## Graph Edge Examples

Sample edges showing connections between different page types:

```
Edge: 0 (course) → 1 (project)     # Homepage links to AI Lab
Edge: 0 (course) → 2 (student)     # Homepage links to student page
Edge: 0 (course) → 3 (course)      # Homepage links to course page
Edge: 0 (course) → 6 (student)     # Homepage links to another student
Edge: 0 (course) → 8 (faculty)     # Homepage links to faculty page
```

**Observation**: The homepage (node 0) serves as a central hub connecting to various page types, creating a star-like topology with many isolated components.

---

## Dataset Characteristics Summary

### Strengths
1. **Real-world data**: Actual webpages from an academic institution
2. **Rich text content**: Varies from 37 to 14,323 characters
3. **Clear categories**: Well-defined labels for webpage types
4. **Graph structure**: Represents actual hyperlink relationships

### Challenges
1. **Class imbalance**: 55% student pages vs 0.5% unknown
2. **Sparse graph**: 40% isolated nodes
3. **Hub structure**: One highly connected node (degree 104) dominates
4. **Text length variation**: High variance in content length

### Use Cases
- Node classification with text and graph structure
- Graph neural network research (TAG - Text-Attributed Graphs)
- Multi-modal learning (combining text and structure)
- Class imbalance handling
- Transfer learning for academic webpage classification

---

## Related Files in Repository

| File | Purpose |
|------|---------|
| `LMs/utils/settings.py` | Dataset configuration |
| `LMs/utils/data/datasets.py` | Main data loading classes |
| `LMs/utils/data/preprocess.py` | Graph loading functions |
| `LMs/utils/data/WebKB/WebKB_data.py` | Text tokenization |
| `GNN/model/Dataloader.py` | GNN-specific data loading |

---

## Quick Start Code

```python
# Simple loading
import csv

# Load nodes
with open('data/webkb/Texas/Texas.csv', 'r') as f:
    nodes = list(csv.DictReader(f))

# Access first node
print(f"Node 0 URL: {nodes[0]['url']}")
print(f"Node 0 Label: {nodes[0]['label']}")
print(f"Node 0 Text: {nodes[0]['raw_text'][:100]}...")

# Load text
with open('data/webkb/Texas/Texas.txt', 'r') as f:
    texts = [line.strip() for line in f]

print(f"First text entry: {texts[0][:100]}...")
```

---

**Generated**: 2025-11-12
**Repository**: TAG-Benchmark
**Dataset**: Texas (WebKB collection)

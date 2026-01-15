# System Architecture

## Overview

The Genetic-Protein-Disease Relationship Extractor is a complete NLP pipeline for extracting and visualizing biomedical relationships from research text.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT TEXT                               │
│  "The BRAF V600E mutation causes melanoma..."                   │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    NER MODULE (src/ner_model.py)                 │
│  - BioBERT-based token classification                            │
│  - Extracts: GENE, MUT, DISEASE, DRUG, PROCESS                  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│               ENTITIES (with positions & types)                  │
│  [BRAF (GENE), V600E (MUT), melanoma (DISEASE), ...]           │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│         RELATION EXTRACTION (src/relation_extraction.py)         │
│  - Generate entity pairs                                         │
│  - Rule-based or ML classification                               │
│  - Output: relation type + confidence                            │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      RELATIONSHIPS                               │
│  [BRAF --GENE-MUTATION--> V600E (0.92)]                        │
│  [V600E --MUTATION-DISEASE--> melanoma (0.87)]                 │
└──────────────────┬──────────────────────┬───────────────────────┘
                   │                      │
          ┌────────▼─────────┐   ┌───────▼────────────┐
          │  KNOWLEDGE GRAPH  │   │   EXPLANATIONS     │
          │  (src/kg.py)     │   │  (src/explainer.py)│
          │                   │   │                    │
          │  - Build graph    │   │  - Generate NL     │
          │  - NetworkX       │   │  - Context extract │
          │  - Visualization  │   │  - Templates       │
          └────────┬──────────┘   └──────┬─────────────┘
                   │                     │
                   └──────────┬──────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   COMPLETE RESULTS                               │
│  {                                                               │
│    entities: [...],                                              │
│    relationships: [...],                                         │
│    graph: {nodes: [...], edges: [...]},                         │
│    explanations: [...]                                           │
│  }                                                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
           ┌───────────────┼───────────────┐
           │               │               │
           ▼               ▼               ▼
    ┌──────────┐   ┌─────────────┐  ┌─────────┐
    │   CLI    │   │  WEB (app.py)│  │  API    │
    │inference │   │  - Gradio    │  │ Python  │
    │   .py    │   │  - Interactive│  │ import  │
    └──────────┘   └─────────────┘  └─────────┘
```

## Component Details

### 1. NER Module (`src/ner_model.py`)
- **Purpose**: Extract biomedical entities from text
- **Model**: Fine-tuned BioBERT
- **Entities**: GENE, MUT, DISEASE, DRUG, PROCESS
- **Output**: List of entities with text, position, and type

### 2. Relation Extraction (`src/relation_extraction.py`)
- **Purpose**: Identify relationships between entity pairs
- **Methods**: 
  - Rule-based (keywords, entity types)
  - ML-based (optional BioBERT classifier)
- **Relations**: 9 types (GENE-MUTATION, DRUG-DISEASE, etc.)
- **Output**: Relationships with confidence scores

### 3. Knowledge Graph (`src/knowledge_graph.py`)
- **Purpose**: Build structured graph representation
- **Library**: NetworkX
- **Features**:
  - Node/edge storage
  - Graph querying
  - Visualization export
  - Statistics

### 4. Explainer (`src/explainer.py`)
- **Purpose**: Generate human-readable explanations
- **Features**:
  - Natural language templates
  - Context extraction
  - Summary generation

### 5. Pipeline (`src/pipeline.py`)
- **Purpose**: Orchestrate all components
- **Features**:
  - End-to-end processing
  - Batch processing
  - Results aggregation

## Data Flow

1. **Input**: Raw biomedical text
2. **NER**: Text → Entities (tokenization, classification, alignment)
3. **RE**: Entities → Relationships (pair generation, classification)
4. **KG**: Entities + Relationships → Graph (node/edge creation)
5. **Explain**: Relationships → Explanations (template filling)
6. **Output**: Structured results (JSON, HTML, Graph)

## Interfaces

### Web Interface (`app.py`)
- Gradio-based UI
- Entity highlighting
- Interactive graph visualization
- JSON export

### CLI (`inference.py`)
- Command-line tool
- File/text input
- JSON output
- Batch processing

### Python API
```python
from src.pipeline import BioRelationshipExtractor

extractor = BioRelationshipExtractor()
results = extractor.extract_from_text(text)
```

## Model Training

### NER Training (Untitled10.ipynb)
- Base: BioBERT
- Task: Token classification
- Labels: 11 (O + B-/I- for 5 types)
- Output: `./ner_biobert_final`

### RE Training (`train_relation_extraction.py`)
- Base: BioBERT
- Task: Sequence classification
- Labels: 9 relation types
- Output: `./models/re_biobert`

## Evaluation (`evaluate.py`)

Three evaluation modes:
1. **NER**: Precision, Recall, F1 for entity extraction
2. **Relation**: Precision, Recall, F1 for relation classification
3. **End-to-End**: Overall system performance

## Dependencies

Core:
- `transformers`: Hugging Face models
- `torch`: Deep learning framework
- `networkx`: Graph processing
- `gradio`: Web interface
- `plotly`: Visualization

See `requirements.txt` for complete list.

## File Structure

```
NLP/
├── src/                    # Core modules
│   ├── ner_model.py
│   ├── relation_extraction.py
│   ├── knowledge_graph.py
│   ├── explainer.py
│   ├── pipeline.py
│   └── data_utils.py
├── config/                 # Configuration
├── examples/               # Example scripts
├── tests/                  # Unit tests
├── app.py                 # Web interface
├── inference.py           # CLI tool
├── train_relation_extraction.py
├── evaluate.py
└── README.md
```

## Usage Flow

### Research Paper → System → Knowledge Graph

```
1. Input: Research text about biomedical findings
2. Processing: NER → RE → KG → Explain
3. Output: Interactive visualizations + structured data
4. Use Cases:
   - Literature review
   - Drug discovery
   - Disease research
   - Knowledge base construction
```

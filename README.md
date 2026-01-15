# 🧬 Biomedical Relationship Extractor

An advanced NLP + AI system for extracting relationships between genes, proteins, mutations, diseases, and treatments from biomedical research papers. The system uses fine-tuned BioBERT models to automatically identify entities and their relationships, then builds knowledge graphs for visualization and analysis.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Transformers](https://img.shields.io/badge/transformers-4.30+-orange.svg)](https://github.com/huggingface/transformers)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 🎯 Features

- **Named Entity Recognition (NER)**: Fine-tuned BioBERT model for detecting biomedical entities
  - GENE, MUTATION, DISEASE, DRUG, PROCESS
- **Relation Extraction (RE)**: Identifies relationships between entities
  - GENE-MUTATION, MUTATION-DISEASE, GENE-DISEASE, DRUG-DISEASE, GENE-PROTEIN, PROTEIN-DISEASE, DRUG-GENE, PROTEIN-PROTEIN
- **Knowledge Graph Construction**: Builds interactive graphs from extracted relationships
- **Explainability**: Provides confidence scores and natural language explanations
- **Interactive Demo**: Gradio web interface for easy exploration
- **CLI Tools**: Command-line interface for batch processing

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Using the Demo Interface](#using-the-demo-interface)
  - [Command Line Interface](#command-line-interface)
  - [Python API](#python-api)
- [Training Models](#training-models)
- [Evaluation](#evaluation)
- [Examples](#examples)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster inference

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/gaur-avvv/NLP.git
cd NLP

# Install required packages
pip install -r requirements.txt
```

### Download Pre-trained Models

The NER model should be fine-tuned first using the provided notebook:
- Run `Untitled10.ipynb` to train the NER model
- The model will be saved to `./ner_biobert_final/`

For relation extraction, you can:
- Use the base BioBERT model (no additional setup needed)
- Train a custom RE model using `train_relation_extraction.py`

## ⚡ Quick Start

### 1. Using the Demo Interface

Launch the interactive web interface:

```bash
python app.py
```

Then open your browser to `http://localhost:7860`

### 2. Command Line Interface

Extract relationships from text:

```bash
python inference.py --text "BRAF V600E mutation is associated with melanoma"
```

Extract from a file:

```bash
python inference.py --file examples/sample_texts/cancer_research.txt --output results.json --format json
```

### 3. Python API

```python
from src.pipeline import BioRelationshipExtractor

# Initialize pipeline
pipeline = BioRelationshipExtractor(
    ner_model_path="./ner_biobert_final",
    re_model_path=None  # Uses base model
)

# Extract relationships
text = "BRAF V600E mutation is associated with melanoma."
result = pipeline.extract_from_text(text)

# Access results
print(f"Entities: {len(result['entities'])}")
print(f"Relationships: {len(result['relationships'])}")

# Print relationships
for rel in result['relationships']:
    e1 = rel['e1']['text']
    e2 = rel['e2']['text']
    rel_type = rel['relation']
    conf = rel['confidence']
    print(f"{e1} → {rel_type} → {e2} (confidence: {conf:.2f})")
```

## 📁 Project Structure

```
NLP/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── Untitled10.ipynb                  # NER model training notebook
├── config/
│   ├── labels.json                   # Entity and relation type definitions
│   ├── ner_config.yaml               # NER model configuration
│   └── re_config.yaml                # RE model configuration
├── src/
│   ├── __init__.py
│   ├── ner_model.py                  # NER model wrapper
│   ├── relation_extraction.py        # Relation extraction model
│   ├── pipeline.py                   # End-to-end pipeline
│   ├── knowledge_graph.py            # Knowledge graph construction
│   ├── explainer.py                  # Explanation generation
│   └── data_utils.py                 # Data processing utilities
├── train_relation_extraction.py      # RE training script
├── inference.py                      # CLI for extraction
├── evaluate.py                       # Evaluation script
├── app.py                           # Gradio demo interface
├── examples/
│   ├── example_ner.py               # NER usage example
│   ├── example_re.py                # RE usage example
│   ├── example_pipeline.py          # Pipeline usage example
│   ├── example_knowledge_graph.py   # KG usage example
│   └── sample_texts/
│       ├── cancer_research.txt
│       ├── covid_research.txt
│       └── genetics_paper.txt
├── tests/
│   ├── test_ner.py
│   ├── test_relation_extraction.py
│   └── test_pipeline.py
└── models/
    ├── ner_biobert_final/           # Fine-tuned NER model
    └── re_biobert/                  # Fine-tuned RE model (optional)
```

## 📖 Usage

### Using the Demo Interface

The Gradio web interface provides an easy way to explore the system:

1. **Launch the app**: `python app.py`
2. **Enter text**: Type or paste biomedical text
3. **Adjust parameters**: Set confidence threshold and max entity distance
4. **Extract**: Click "Extract Relationships"
5. **Explore results**: View entities, relationships, knowledge graph, and explanations

### Command Line Interface

#### Basic Extraction

```bash
python inference.py --text "Your biomedical text here"
```

#### From File

```bash
python inference.py --file path/to/paper.txt
```

#### Save Results

```bash
python inference.py --text "..." --output results.json --format json
```

#### Custom Models

```bash
python inference.py --text "..." --ner_model ./custom_ner --re_model ./custom_re
```

### Python API

#### Extract Entities Only

```python
from src.ner_model import BioNERModel

model = BioNERModel("./ner_biobert_final")
entities = model.extract_entities("BRAF V600E mutation in melanoma")

for ent in entities:
    print(f"{ent['text']} ({ent['type']}): {ent['score']:.3f}")
```

#### Extract Relations

```python
from src.relation_extraction import RelationExtractor

re_model = RelationExtractor()
text = "BRAF V600E mutation causes melanoma."
e1 = {"text": "V600E", "type": "MUT", "start": 5}
e2 = {"text": "melanoma", "type": "DISEASE", "start": 28}

result = re_model.predict_relation(text, e1, e2)
print(f"Relation: {result['relation']} (confidence: {result['confidence']:.3f})")
```

#### Build Knowledge Graph

```python
from src.pipeline import BioRelationshipExtractor

pipeline = BioRelationshipExtractor()
kg = pipeline.build_knowledge_graph("Your text here")

# Export graph
kg.export_to_json("knowledge_graph.json")

# Query graph
relations = kg.get_entity_relations("BRAF")
for rel in relations:
    print(f"{rel['source']} → {rel['relation']} → {rel['target']}")
```

## 🎓 Training Models

### Prepare Data

```python
from src.data_utils import prepare_relation_extraction_dataset

train_file, test_file = prepare_relation_extraction_dataset(
    input_file="data/mixed_mutations_re_500.jsonl",
    output_dir="./data/processed",
    test_size=0.2
)
```

### Train Relation Extraction Model

```bash
python train_relation_extraction.py \
    --train_file ./data/processed/train_re.jsonl \
    --test_file ./data/processed/test_re.jsonl \
    --output_dir ./models/re_biobert \
    --epochs 10 \
    --batch_size 16
```

### Fine-tune NER Model

Use the provided Jupyter notebook `Untitled10.ipynb` to train the NER model on your custom data.

## 📊 Evaluation

Run comprehensive evaluation:

```bash
python evaluate.py \
    --test_file ./data/processed/test_re.jsonl \
    --ner_model ./ner_biobert_final \
    --re_model ./models/re_biobert \
    --output_dir ./evaluation_results
```

This will generate:
- Precision, recall, F1 scores for each relation type
- Confusion matrix
- Error analysis with examples
- Performance metrics saved to JSON

## 💡 Examples

See the `examples/` directory for complete usage examples:

- **example_ner.py**: Named entity recognition
- **example_re.py**: Relation extraction
- **example_pipeline.py**: End-to-end pipeline
- **example_knowledge_graph.py**: Knowledge graph construction and querying

Run an example:

```bash
python examples/example_pipeline.py
```

## 📚 API Documentation

### BioRelationshipExtractor

Main pipeline class for extraction.

#### Methods

- `extract_from_text(text, confidence_threshold=0.5, max_distance=100)`: Extract entities and relationships
- `extract_entities_only(text)`: Extract only entities
- `extract_relations_only(text, entities)`: Extract only relations
- `build_knowledge_graph(text)`: Build knowledge graph from text

### BioNERModel

NER model wrapper.

#### Methods

- `extract_entities(text)`: Extract entities from text
- `extract_entities_detailed(text)`: Extract entities with detailed information
- `get_entity_spans(text)`: Get entity spans as tuples

### RelationExtractor

Relation extraction model.

#### Methods

- `predict_relation(text, e1, e2, return_scores=False)`: Predict relation between two entities
- `extract_relations(text, entity_pairs, threshold=0.5)`: Extract relations from entity pairs
- `batch_predict(samples, batch_size=16)`: Batch prediction

### BioKnowledgeGraph

Knowledge graph construction and querying.

#### Methods

- `add_entity(entity_id, entity_type, metadata=None)`: Add entity node
- `add_relation(source, target, relation_type, confidence=1.0)`: Add relation edge
- `get_entity_relations(entity)`: Get all relations for an entity
- `find_path(source, target, max_length=5)`: Find path between entities
- `export_to_json(filepath)`: Export graph to JSON

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **BioBERT**: Pre-trained biomedical language model
- **Hugging Face Transformers**: Model implementation
- **Gradio**: Web interface framework
- **NetworkX**: Graph data structures

## 📞 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: This system requires fine-tuned models for optimal performance. The NER model can be trained using the provided notebook, and the RE model can be trained on domain-specific datasets.

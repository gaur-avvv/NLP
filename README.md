# 🧬 Genetic–Protein–Disease Relationship Extractor

An advanced NLP system that reads biomedical research papers and automatically extracts relationships between genes, proteins, mutations, diseases, and treatments, then converts them into structured knowledge graphs with natural language explanations.

![BioBERT](https://img.shields.io/badge/Model-BioBERT-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 Features

- **Named Entity Recognition (NER)**: Fine-tuned BioBERT model for extracting biomedical entities
  - Genes, Mutations, Diseases, Drugs, and Biological Processes
- **Relation Extraction (RE)**: Identifies relationships between entities
  - GENE-MUTATION, MUTATION-DISEASE, DRUG-DISEASE, and more
- **Knowledge Graph Construction**: Builds interactive network graphs
- **Natural Language Explanations**: Generates human-readable explanations
- **Web Interface**: Beautiful Gradio interface for easy use
- **CLI Tool**: Command-line interface for batch processing

## 📋 Supported Entity Types

| Type | Description | Example |
|------|-------------|---------|
| GENE | Gene names | BRAF, TP53, EGFR |
| MUT | Genetic mutations | V600E, R273H |
| DISEASE | Disease names | melanoma, breast cancer |
| DRUG | Drug/treatment names | vemurafenib, imatinib |
| PROCESS | Biological processes | apoptosis, cell cycle |

## 🔗 Supported Relationships

- `GENE-MUTATION`: Gene has mutation
- `MUTATION-DISEASE`: Mutation causes disease
- `GENE-DISEASE`: Gene associated with disease
- `DRUG-DISEASE`: Drug treats disease
- `GENE-PROTEIN`: Gene encodes protein
- `PROTEIN-DISEASE`: Protein involved in disease
- `DRUG-GENE`: Drug targets gene
- `PROTEIN-PROTEIN`: Protein-protein interaction

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/gaur-avvv/NLP.git
cd NLP

# Install dependencies
pip install -r requirements.txt
```

### Web Interface (Recommended)

```bash
python app.py
```

Then open your browser to `http://localhost:7860`

### Command Line Interface

```bash
# Extract from text
python inference.py --text "The BRAF V600E mutation causes melanoma."

# Extract from file
python inference.py --file input.txt --output results.json --pretty
```

### Python API

```python
from src.pipeline import BioRelationshipExtractor

# Initialize extractor
extractor = BioRelationshipExtractor()

# Extract relationships
text = "The BRAF V600E mutation is observed in melanoma patients."
results = extractor.extract_from_text(text)

# Access results
print(f"Entities: {results['entities']}")
print(f"Relationships: {results['relationships']}")
print(f"Explanations: {results['explanations']}")
```

## 📁 Project Structure

```
NLP/
├── src/                          # Core modules
│   ├── __init__.py
│   ├── ner_model.py             # NER model wrapper
│   ├── relation_extraction.py   # Relation extraction
│   ├── knowledge_graph.py       # Graph construction
│   ├── explainer.py             # Explanation generation
│   ├── pipeline.py              # End-to-end pipeline
│   └── data_utils.py            # Utilities
├── config/                       # Configuration files
│   └── labels.json              # Entity and relation labels
├── examples/                     # Example scripts
│   ├── example_ner.py
│   ├── example_re.py
│   ├── example_pipeline.py
│   └── sample_texts/            # Sample input texts
├── app.py                       # Gradio web interface
├── inference.py                 # CLI tool
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🔧 Usage Examples

### Example 1: Extract from Research Text

```python
from src.pipeline import BioRelationshipExtractor

extractor = BioRelationshipExtractor()

text = """
The BRAF V600E mutation is frequently observed in melanoma 
patients and can be targeted by vemurafenib treatment.
"""

results = extractor.extract_from_text(text)

# Print entities
for entity in results['entities']:
    print(f"{entity['text']} [{entity['type']}]")

# Print relationships
for rel in results['relationships']:
    print(f"{rel['entity1']['text']} --[{rel['relation']}]-> {rel['entity2']['text']}")
```

### Example 2: Query Knowledge Graph

```python
# After extracting relationships
stats = extractor.get_graph_statistics()
print(f"Graph has {stats['num_nodes']} nodes and {stats['num_edges']} edges")

# Query specific entity
relations = extractor.query_entity("BRAF")
print(f"BRAF is connected to: {relations}")
```

### Example 3: Export Results

```python
# Export knowledge graph to JSON
extractor.export_graph("knowledge_graph.json")

# Save complete results
from src.data_utils import save_results
save_results(results, "output.json")
```

## 🎨 Web Interface Features

The Gradio web interface (`app.py`) provides:

1. **Entity Highlighting**: Color-coded entity visualization in text
2. **Interactive Knowledge Graph**: Plotly-based network visualization
3. **Relationship Table**: Structured table with confidence scores
4. **JSON Export**: Download complete results
5. **Example Texts**: Pre-loaded examples for quick testing
6. **Professional Design**: Clean, responsive interface

## 🧪 Model Information

### NER Model
- **Base Model**: `dmis-lab/biobert-base-cased-v1.1`
- **Fine-tuned on**: Biomedical entity recognition task
- **Training Data**: Custom biomedical corpus
- **Label Set**: 11 labels (O + 5 entity types with B-/I- tags)

### Relation Extraction
- **Approach**: Rule-based + ML (when model available)
- **Features**: Contextual keywords, entity type patterns
- **Relations**: 9 relation types including NO_RELATION

## 📊 Performance

The system provides:
- Fast entity extraction with BioBERT
- Rule-based relation extraction with ~75% confidence
- Interactive visualization for up to 50+ entities
- Real-time processing for texts up to 512 tokens

## 🛠️ Development

### Running Examples

```bash
# Run NER example
python examples/example_ner.py

# Run relation extraction example
python examples/example_re.py

# Run complete pipeline example
python examples/example_pipeline.py
```

### Testing

```bash
# Run all tests (when implemented)
python -m pytest tests/
```

## 📝 Citation

If you use this system in your research, please cite:

```bibtex
@software{biorelationextractor2024,
  author = {gaur-avvv},
  title = {Genetic-Protein-Disease Relationship Extractor},
  year = {2024},
  url = {https://github.com/gaur-avvv/NLP}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **BioBERT**: Pre-trained biomedical language representation model
- **Hugging Face Transformers**: For model implementation
- **Gradio**: For the web interface framework
- **NetworkX**: For graph processing
- **Plotly**: For interactive visualizations

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the maintainer.

---

**Built with ❤️ for biomedical research**

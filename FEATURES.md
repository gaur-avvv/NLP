# Features & Capabilities

## 🎯 Core Features

### 1. Named Entity Recognition (NER)

**Extract 5 types of biomedical entities:**

| Entity Type | Description | Examples |
|------------|-------------|----------|
| GENE | Gene names | BRAF, TP53, EGFR, JAK2 |
| MUT | Genetic mutations | V600E, R273H, T790M |
| DISEASE | Disease/condition names | melanoma, breast cancer, leukemia |
| DRUG | Drug/treatment names | vemurafenib, imatinib, gefitinib |
| PROCESS | Biological processes | apoptosis, phosphorylation |

**Features:**
- ✅ Fine-tuned BioBERT model
- ✅ Token-level classification
- ✅ Precise position tracking
- ✅ Confidence scores

### 2. Relationship Extraction (RE)

**Identify 8 types of biomedical relationships:**

| Relation | Description | Example |
|----------|-------------|---------|
| GENE-MUTATION | Gene contains mutation | BRAF → V600E |
| MUTATION-DISEASE | Mutation causes disease | V600E → melanoma |
| GENE-DISEASE | Gene linked to disease | TP53 → breast cancer |
| DRUG-DISEASE | Drug treats disease | vemurafenib → melanoma |
| GENE-PROTEIN | Gene encodes protein | TP53 → p53 protein |
| PROTEIN-DISEASE | Protein involved in disease | p53 → cancer |
| DRUG-GENE | Drug targets gene | imatinib → BCR-ABL |
| PROTEIN-PROTEIN | Protein interaction | p53 → MDM2 |

**Features:**
- ✅ Rule-based extraction (keywords + patterns)
- ✅ ML-based classification (optional)
- ✅ Confidence scoring
- ✅ Context-aware matching

### 3. Knowledge Graph Construction

**Build interactive network representations:**

- 🔵 **Nodes**: Entities (color-coded by type)
- ➡️ **Edges**: Relationships (labeled with type)
- 📊 **Visualization**: Interactive Plotly graphs
- 🔍 **Querying**: Search by entity or relation
- 📈 **Statistics**: Node/edge counts, type distributions

**Features:**
- ✅ NetworkX backend
- ✅ Multi-directional edges
- ✅ Metadata storage
- ✅ Export to JSON
- ✅ Subgraph extraction
- ✅ Path finding

### 4. Natural Language Explanations

**Generate human-readable descriptions:**

```
Input: BRAF V600E mutation causes melanoma

Explanations:
1. "The gene BRAF contains or is associated with the mutation V600E."
   Context: "BRAF V600E mutation"
   Confidence: 92%

2. "The mutation V600E is associated with or causes melanoma."
   Context: "V600E mutation causes melanoma"
   Confidence: 87%
```

**Features:**
- ✅ Template-based generation
- ✅ Context extraction
- ✅ Confidence reporting
- ✅ Summary generation

## 🖥️ User Interfaces

### Web Interface (Gradio)

**Professional, interactive web application:**

#### Input Section
- 📝 Text input area (multi-line)
- 📂 File upload support (planned)
- 📋 Example texts (5 pre-loaded)
- 🔍 Extract button
- 🗑️ Clear button

#### Output Tabs

**1. Highlighted Entities**
- Color-coded entity highlighting
- Inline tooltips showing entity type
- Legend with color mapping
- Responsive text display

**2. Knowledge Graph**
- Interactive Plotly visualization
- Zoom, pan, and hover
- Color-coded nodes by entity type
- Labeled edges with relations
- Confidence scores on hover

**3. Relationships Table**
- Sortable columns
- Entity 1, Relation, Entity 2, Confidence
- Clean tabular format
- Export-ready data

**4. JSON Export**
- Complete structured results
- Pretty-printed JSON
- Copy-to-clipboard
- Download functionality

**Design Features:**
- 🎨 Professional Soft theme
- 📱 Responsive layout
- 🌈 Color-coded entities (5 colors)
- ⚡ Real-time processing
- 🎯 User-friendly navigation

### Command-Line Interface (CLI)

**Flexible command-line tool:**

```bash
# Basic usage
python inference.py --text "Your text here"

# From file
python inference.py --file input.txt --output results.json

# With custom models
python inference.py \
  --text "Your text" \
  --ner-model ./my_ner \
  --re-model ./my_re

# Pretty output
python inference.py --file input.txt --pretty
```

**Features:**
- ✅ Text or file input
- ✅ Custom model paths
- ✅ JSON output
- ✅ Formatted console output
- ✅ Progress indicators
- ✅ Error handling

### Python API

**Direct programmatic access:**

```python
from src.pipeline import BioRelationshipExtractor

# Initialize once
extractor = BioRelationshipExtractor()

# Extract from single text
results = extractor.extract_from_text(text)

# Batch processing
results_list = extractor.extract_from_texts(texts)

# Query knowledge graph
relations = extractor.query_entity("BRAF")

# Get statistics
stats = extractor.get_graph_statistics()
```

**Features:**
- ✅ Simple initialization
- ✅ Batch processing
- ✅ Graph querying
- ✅ Flexible configuration
- ✅ Type hints

## 🎓 Training & Evaluation

### Training Scripts

**NER Training**: `Untitled10.ipynb`
- Fine-tune BioBERT for entity extraction
- Custom biomedical dataset
- GPU-accelerated training

**RE Training**: `train_relation_extraction.py`
- Train relation classifier
- BioBERT backbone
- Configurable hyperparameters

```bash
python train_relation_extraction.py \
  --train-data data/train.jsonl \
  --val-data data/val.jsonl \
  --output-dir ./models/re_model \
  --epochs 3 \
  --batch-size 16
```

### Evaluation Tool

**Comprehensive evaluation**: `evaluate.py`

```bash
python evaluate.py \
  --test-data data/test.jsonl \
  --eval-mode all \
  --output results.json
```

**Metrics:**
- 📊 Precision, Recall, F1
- 📈 Classification reports
- ⏱️ Processing speed
- 📉 Error analysis

## 🔧 Advanced Features

### Knowledge Graph Operations

**Query entities:**
```python
# Find all relations for an entity
relations = extractor.query_entity("BRAF", relation_type="GENE-MUTATION")

# Get subgraph
subgraph = extractor.kg_builder.get_subgraph(["BRAF", "V600E"])

# Find paths
paths = extractor.kg_builder.get_paths("BRAF", "melanoma")
```

**Graph statistics:**
```python
stats = extractor.get_graph_statistics()
# Returns: node counts, edge counts, type distributions
```

**Export options:**
```python
# Export to JSON
extractor.export_graph("graph.json")

# Get visualization data
graph_data = extractor.kg_builder.export_for_visualization()
```

### Customization

**Custom models:**
```python
extractor = BioRelationshipExtractor(
    ner_model_path="./custom_ner",
    re_model_path="./custom_re"
)
```

**Custom relation types:**
Edit `config/labels.json` to add new relation types

**Custom templates:**
Modify `src/explainer.py` to add new explanation templates

## 📊 Data Processing

### Input Formats

**Text:**
- Plain text strings
- Multi-paragraph documents
- Research abstracts

**File formats:**
- `.txt` (plain text)
- `.jsonl` (for training)
- `.json` (structured data)

### Output Formats

**JSON:**
```json
{
  "entities": [...],
  "relationships": [...],
  "graph": {...},
  "explanations": [...]
}
```

**HTML:**
- Color-highlighted entities
- Interactive visualizations

**Graph formats:**
- NetworkX graphs
- Plotly figures
- JSON for D3.js

## 🚀 Performance

### Speed
- ⚡ ~1-2 seconds per sentence
- 📦 Batch processing supported
- 🔄 Async processing (planned)

### Scalability
- 📝 Handles texts up to 512 tokens
- 📚 Batch multiple documents
- 💾 Efficient graph storage

### Accuracy
- 🎯 NER: High precision on trained entities
- 🔗 RE: Rule-based ~75% confidence
- 🎯 ML-based RE: Higher accuracy when trained

## 🔒 Security

- ✅ Input validation
- ✅ Safe file handling
- ✅ No external API calls (local processing)
- ✅ Secure model loading

## 🌐 Deployment Options

1. **Local deployment**: Run on your machine
2. **Docker** (planned): Containerized deployment
3. **Cloud**: Deploy on AWS/GCP/Azure
4. **API service**: Wrap in Flask/FastAPI

## 📱 Platform Support

- ✅ Linux
- ✅ macOS
- ✅ Windows
- ✅ Google Colab
- ✅ Jupyter notebooks

## 🎯 Use Cases

1. **Literature Review**: Extract relationships from papers
2. **Drug Discovery**: Find drug-disease associations
3. **Knowledge Base**: Build biomedical databases
4. **Research Analysis**: Identify trends and connections
5. **Education**: Visualize biomedical concepts
6. **Clinical**: Support decision-making

## 🔮 Upcoming Features

- [ ] Multi-document processing
- [ ] PDF input support
- [ ] REST API wrapper
- [ ] Database integration
- [ ] Enhanced visualizations
- [ ] Multi-language support
- [ ] Confidence calibration
- [ ] Active learning
- [ ] Model fine-tuning UI
- [ ] Export to more formats

---

**Built for biomedical researchers, by biomedical NLP enthusiasts 🧬**

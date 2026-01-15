# Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Step 1: Installation

```bash
# Clone the repository
git clone https://github.com/gaur-avvv/NLP.git
cd NLP

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Choose Your Interface

#### Option A: Web Interface (Recommended for beginners)

```bash
python app.py
```

Then open your browser to `http://localhost:7860`

#### Option B: Command Line

```bash
python inference.py --text "The BRAF V600E mutation causes melanoma."
```

#### Option C: Python API

```python
from src.pipeline import BioRelationshipExtractor

# Initialize
extractor = BioRelationshipExtractor()

# Extract
text = "The BRAF V600E mutation causes melanoma."
results = extractor.extract_from_text(text)

# View results
print(f"Found {len(results['entities'])} entities")
print(f"Found {len(results['relationships'])} relationships")
```

## 📝 Example Usage

### Extract from Text

```bash
python inference.py \
  --text "TP53 mutations are linked to breast cancer." \
  --output results.json \
  --pretty
```

### Extract from File

```bash
python inference.py \
  --file research_paper.txt \
  --output extracted_relationships.json
```

### Use in Your Python Code

```python
from src.pipeline import BioRelationshipExtractor

extractor = BioRelationshipExtractor()

# Process multiple texts
texts = [
    "EGFR mutations respond to gefitinib.",
    "Imatinib targets BCR-ABL in CML."
]

for text in texts:
    results = extractor.extract_from_text(text)
    
    # Access entities
    for entity in results['entities']:
        print(f"Entity: {entity['text']} ({entity['type']})")
    
    # Access relationships
    for rel in results['relationships']:
        print(f"Relation: {rel['entity1']['text']} -> {rel['entity2']['text']}")
```

## 🎯 What You Can Do

### 1. Extract Entities

Input:
```
"The BRAF V600E mutation is observed in melanoma patients."
```

Output:
```
BRAF      [GENE]
V600E     [MUT]
melanoma  [DISEASE]
```

### 2. Find Relationships

```
BRAF --[GENE-MUTATION]--> V600E (92% confidence)
V600E --[MUTATION-DISEASE]--> melanoma (87% confidence)
```

### 3. Build Knowledge Graphs

Visual network showing all entities and their connections.

### 4. Get Explanations

```
"The gene BRAF contains or is associated with the mutation V600E."
"The mutation V600E is associated with or causes melanoma."
```

## 🔧 Configuration

### Use Custom Model Paths

```python
extractor = BioRelationshipExtractor(
    ner_model_path="./my_ner_model",
    re_model_path="./my_re_model"
)
```

### CLI with Custom Models

```bash
python inference.py \
  --text "Your text" \
  --ner-model ./my_ner_model \
  --re-model ./my_re_model
```

## 📊 View Results

### JSON Format

```json
{
  "entities": [
    {"text": "BRAF", "type": "GENE", "start": 4, "end": 8}
  ],
  "relationships": [
    {
      "entity1": {"text": "BRAF", "type": "GENE"},
      "entity2": {"text": "V600E", "type": "MUT"},
      "relation": "GENE-MUTATION",
      "confidence": 0.92
    }
  ],
  "graph": {
    "nodes": [...],
    "edges": [...]
  },
  "explanations": [...]
}
```

## 🎨 Web Interface Features

1. **Paste Text**: Enter any biomedical text
2. **Click Extract**: Process the text
3. **View Results**:
   - Highlighted entities (color-coded)
   - Interactive network graph
   - Relationship table
   - JSON export

## 📚 Example Texts to Try

```
"The BRAF V600E mutation is frequently observed in melanoma patients 
and can be targeted by vemurafenib treatment."

"TP53 gene mutations are associated with increased risk of breast 
cancer and ovarian cancer."

"Imatinib targets the BCR-ABL fusion protein in chronic myeloid 
leukemia patients."

"EGFR mutations in non-small cell lung cancer respond well to 
gefitinib and erlotinib therapy."
```

## ⚙️ Training Your Own Models

### Train Relation Extraction Model

```bash
python train_relation_extraction.py \
  --train-data data/train.jsonl \
  --val-data data/val.jsonl \
  --output-dir ./models/my_re_model \
  --epochs 3
```

## 📈 Evaluate Performance

```bash
python evaluate.py \
  --test-data data/test.jsonl \
  --ner-model ./ner_biobert_final \
  --re-model ./models/re_biobert \
  --output evaluation_results.json
```

## 🐛 Troubleshooting

### Model Not Found

If you see "Model not found" warnings:
- The system will use rule-based extraction
- Place your trained model in `./ner_biobert_final/`

### Out of Memory

If you get OOM errors:
- Reduce batch size
- Use shorter texts
- Process one text at a time

### Dependencies Issues

```bash
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

## 🎓 Next Steps

1. **Read the full README**: `README.md`
2. **Check architecture**: `ARCHITECTURE.md`
3. **Run examples**: `examples/example_pipeline.py`
4. **View demo**: `python demo.py`
5. **Try the web interface**: `python app.py`

## 💡 Tips

- Start with the web interface to understand the system
- Use example texts to test functionality
- Export results as JSON for further analysis
- Query the knowledge graph for specific entities
- Generate summaries for multiple documents

## 📞 Need Help?

- Check the full documentation in README.md
- Look at example scripts in `examples/`
- Open an issue on GitHub
- Review the architecture documentation

## ⚡ Quick Commands Reference

```bash
# Web interface
python app.py

# CLI extraction
python inference.py --text "Your text here"

# From file
python inference.py --file input.txt --output results.json

# Run demo
python demo.py

# Run examples
python examples/example_pipeline.py

# Train model
python train_relation_extraction.py --train-data data.jsonl

# Evaluate
python evaluate.py --test-data test.jsonl
```

---

**Happy Extracting! 🧬**

#!/usr/bin/env python3
"""
Example: Using the NER model
"""

from src.ner_model import NERModel


def main():
    """Example NER usage"""
    print("=== BioBERT NER Model Example ===\n")
    
    # Initialize NER model
    print("Loading NER model...")
    ner = NERModel(model_path="./ner_biobert_final")
    
    # Example text
    text = "The BRAF V600E mutation is frequently observed in melanoma patients and can be targeted by vemurafenib treatment."
    
    print(f"Input text:\n{text}\n")
    
    # Extract entities
    print("Extracting entities...")
    entities = ner.extract_entities(text)
    
    # Display results
    print(f"\nFound {len(entities)} entities:\n")
    for entity in entities:
        print(f"  {entity['text']:20s} [{entity['type']:10s}] at position {entity['start']}-{entity['end']}")
    
    print("\n" + "="*50)


if __name__ == "__main__":
    main()

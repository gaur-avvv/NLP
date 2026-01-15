"""
Example: Using the NER Model

Demonstrates how to use the fine-tuned BioBERT NER model for entity extraction.
"""

from src.ner_model import BioNERModel


def main():
    print("="*60)
    print("BIOMEDICAL NER EXAMPLE")
    print("="*60)
    
    # Initialize NER model
    print("\nLoading NER model...")
    ner_model = BioNERModel(model_path="./ner_biobert_final")
    
    # Example texts
    examples = [
        "BRAF V600E mutation is associated with melanoma.",
        "TP53 gene mutations are commonly found in various cancers.",
        "Imatinib is used to treat chronic myeloid leukemia caused by BCR-ABL fusion.",
        "EGFR mutations can be targeted by gefitinib in lung cancer patients.",
        "The p53 protein regulates apoptosis and cell cycle progression."
    ]
    
    # Extract entities from each example
    for i, text in enumerate(examples, 1):
        print(f"\n{'='*60}")
        print(f"Example {i}: {text}")
        print(f"{'='*60}")
        
        # Extract entities
        entities = ner_model.extract_entities(text)
        
        if entities:
            print(f"\nFound {len(entities)} entities:")
            for ent in entities:
                print(f"  • {ent['text']:20s} | Type: {ent['type']:10s} | Score: {ent['score']:.3f}")
        else:
            print("\nNo entities found.")
    
    # Detailed extraction example
    print("\n" + "="*60)
    print("DETAILED EXTRACTION")
    print("="*60)
    
    text = examples[0]
    detailed = ner_model.extract_entities_detailed(text)
    
    print(f"\nText: {detailed['text']}")
    print(f"Total entities: {detailed['num_entities']}")
    print("\nEntities by type:")
    for ent_type, count in detailed['entity_counts'].items():
        print(f"  {ent_type}: {count}")
    
    print("\nGrouped entities:")
    for ent_type, ents in detailed['entities_by_type'].items():
        print(f"\n  {ent_type}:")
        for ent in ents:
            print(f"    - {ent['text']}")


if __name__ == "__main__":
    main()

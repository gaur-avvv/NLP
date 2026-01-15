#!/usr/bin/env python3
"""
Example: Using relation extraction
"""

from src.relation_extraction import RelationExtractor


def main():
    """Example relation extraction usage"""
    print("=== Relation Extraction Example ===\n")
    
    # Initialize RE model (rule-based)
    print("Initializing relation extractor...")
    re_model = RelationExtractor(model_path=None)
    
    # Example entities
    text = "The BRAF V600E mutation causes melanoma and is targeted by vemurafenib."
    
    entities = [
        {'text': 'BRAF', 'start': 4, 'end': 8, 'type': 'GENE'},
        {'text': 'V600E', 'start': 9, 'end': 14, 'type': 'MUT'},
        {'text': 'melanoma', 'start': 30, 'end': 38, 'type': 'DISEASE'},
        {'text': 'vemurafenib', 'start': 61, 'end': 72, 'type': 'DRUG'}
    ]
    
    print(f"Input text:\n{text}\n")
    print(f"Entities: {[e['text'] for e in entities]}\n")
    
    # Extract relations
    print("Extracting relationships...")
    relations = re_model.extract_relations(text, entities)
    
    # Display results
    print(f"\nFound {len(relations)} relationships:\n")
    for rel in relations:
        print(f"  {rel['entity1']['text']:15s} --[{rel['relation']:20s}]-> {rel['entity2']['text']:15s}")
        print(f"  Confidence: {rel['confidence']:.2%}\n")
    
    print("="*50)


if __name__ == "__main__":
    main()

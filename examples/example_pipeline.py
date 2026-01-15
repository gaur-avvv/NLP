#!/usr/bin/env python3
"""
Example: Complete end-to-end pipeline
"""

from src.pipeline import BioRelationshipExtractor


def main():
    """Example end-to-end pipeline usage"""
    print("=== Complete Pipeline Example ===\n")
    
    # Initialize pipeline
    print("Initializing pipeline...")
    extractor = BioRelationshipExtractor(ner_model_path="./ner_biobert_final")
    
    # Example text
    text = "The BRAF V600E mutation is frequently observed in melanoma patients and can be targeted by vemurafenib treatment."
    
    print(f"Input text:\n{text}\n")
    
    # Extract everything
    print("Running extraction pipeline...")
    results = extractor.extract_from_text(text)
    
    # Display entities
    print(f"\n{'='*60}")
    print("ENTITIES:")
    print('='*60)
    for entity in results['entities']:
        print(f"  {entity['text']:20s} [{entity['type']}]")
    
    # Display relationships
    print(f"\n{'='*60}")
    print("RELATIONSHIPS:")
    print('='*60)
    for rel in results['relationships']:
        print(f"  {rel['entity1']['text']:15s} --[{rel['relation']}]-> {rel['entity2']['text']:15s}")
        print(f"  Confidence: {rel['confidence']:.2%}")
    
    # Display explanations
    print(f"\n{'='*60}")
    print("EXPLANATIONS:")
    print('='*60)
    for exp in results['explanations']:
        print(f"  {exp['explanation']}")
        print(f"  Supporting text: ...{exp['supporting_text']}...")
        print()
    
    # Graph statistics
    print(f"{'='*60}")
    print("GRAPH STATISTICS:")
    print('='*60)
    stats = extractor.get_graph_statistics()
    print(f"  Nodes: {stats['num_nodes']}")
    print(f"  Edges: {stats['num_edges']}")
    print(f"  Node types: {stats['node_types']}")
    print(f"  Relation types: {stats['relation_types']}")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()

"""
Example: End-to-End Pipeline

Demonstrates the complete extraction pipeline from raw text.
"""

from src.pipeline import BioRelationshipExtractor


def main():
    print("="*60)
    print("END-TO-END PIPELINE EXAMPLE")
    print("="*60)
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = BioRelationshipExtractor(
        ner_model_path="./ner_biobert_final",
        re_model_path=None
    )
    
    # Example text
    text = """
    BRAF V600E mutation is a common driver mutation in melanoma.
    Vemurafenib is a BRAF inhibitor that targets this mutation and
    has shown efficacy in treating melanoma patients. The drug 
    specifically targets the mutant BRAF protein and inhibits the
    MAPK pathway, leading to tumor regression.
    """
    
    print("\n" + "="*60)
    print("INPUT TEXT")
    print("="*60)
    print(text.strip())
    
    # Extract relationships
    print("\n" + "="*60)
    print("EXTRACTING...")
    print("="*60)
    
    result = pipeline.extract_from_text(
        text,
        confidence_threshold=0.3,  # Lower threshold for demo
        max_distance=150
    )
    
    # Display results
    print("\n" + "="*60)
    print("EXTRACTED ENTITIES")
    print("="*60)
    print(f"\nTotal entities: {result['metadata']['num_entities']}")
    
    for ent in result['entities']:
        print(f"  • {ent['text']:20s} | Type: {ent['type']:10s} | Score: {ent['score']:.3f}")
    
    print("\n" + "="*60)
    print("EXTRACTED RELATIONSHIPS")
    print("="*60)
    print(f"\nTotal relationships: {result['metadata']['num_relationships']}")
    
    for rel in result['relationships']:
        e1 = rel['e1']['text']
        e2 = rel['e2']['text']
        rel_type = rel['relation']
        conf = rel['confidence']
        print(f"  • {e1:15s} → {rel_type:20s} → {e2:15s} (conf: {conf:.3f})")
    
    print("\n" + "="*60)
    print("KNOWLEDGE GRAPH STATISTICS")
    print("="*60)
    
    stats = result['graph']['statistics']
    print(f"\nNodes: {stats.get('num_entities', 0)}")
    print(f"Edges: {stats.get('num_relations', 0)}")
    
    if stats.get('entity_types'):
        print("\nEntity type distribution:")
        for ent_type, count in stats['entity_types'].items():
            print(f"  {ent_type}: {count}")
    
    if stats.get('relation_types'):
        print("\nRelation type distribution:")
        for rel_type, count in stats['relation_types'].items():
            print(f"  {rel_type}: {count}")
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(result['summary'])
    
    # Process multiple texts
    print("\n\n" + "="*60)
    print("BATCH PROCESSING")
    print("="*60)
    
    texts = [
        "TP53 mutations are found in many cancers and affect cell cycle regulation.",
        "Gefitinib targets EGFR mutations in non-small cell lung cancer.",
        "The BCR-ABL fusion protein drives chronic myeloid leukemia pathogenesis."
    ]
    
    results = pipeline.extract_from_texts(texts, confidence_threshold=0.3)
    
    print(f"\nProcessed {len(results)} texts")
    for i, res in enumerate(results, 1):
        print(f"\nText {i}:")
        print(f"  Entities: {res['metadata']['num_entities']}")
        print(f"  Relations: {res['metadata']['num_relationships']}")


if __name__ == "__main__":
    main()

"""
Example: Relation Extraction

Demonstrates how to use the relation extraction model.
"""

from src.relation_extraction import RelationExtractor


def main():
    print("="*60)
    print("RELATION EXTRACTION EXAMPLE")
    print("="*60)
    
    # Initialize RE model
    print("\nLoading relation extraction model...")
    re_model = RelationExtractor(model_path=None)  # Use base model
    
    # Example entity pairs
    examples = [
        {
            "text": "BRAF V600E mutation is associated with melanoma.",
            "e1": {"text": "BRAF", "type": "GENE", "start": 0},
            "e2": {"text": "V600E", "type": "MUT", "start": 5}
        },
        {
            "text": "V600E mutation causes melanoma in many patients.",
            "e1": {"text": "V600E", "type": "MUT", "start": 0},
            "e2": {"text": "melanoma", "type": "DISEASE", "start": 20}
        },
        {
            "text": "Vemurafenib is used to treat melanoma.",
            "e1": {"text": "Vemurafenib", "type": "DRUG", "start": 0},
            "e2": {"text": "melanoma", "type": "DISEASE", "start": 29}
        },
        {
            "text": "BRAF gene encodes a serine/threonine kinase protein.",
            "e1": {"text": "BRAF", "type": "GENE", "start": 0},
            "e2": {"text": "kinase", "type": "PROCESS", "start": 40}
        }
    ]
    
    # Predict relations
    for i, example in enumerate(examples, 1):
        print(f"\n{'='*60}")
        print(f"Example {i}")
        print(f"{'='*60}")
        print(f"Text: {example['text']}")
        print(f"Entity 1: {example['e1']['text']} ({example['e1']['type']})")
        print(f"Entity 2: {example['e2']['text']} ({example['e2']['type']})")
        
        # Predict relation
        result = re_model.predict_relation(
            example['text'],
            example['e1'],
            example['e2'],
            return_scores=True
        )
        
        print(f"\nPredicted Relation: {result['relation']}")
        print(f"Confidence: {result['confidence']:.3f}")
        
        # Show top 3 relation scores
        if 'all_scores' in result:
            print("\nTop relation scores:")
            sorted_scores = sorted(
                result['all_scores'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            for rel, score in sorted_scores[:3]:
                print(f"  {rel:25s}: {score:.3f}")
    
    # Batch prediction example
    print("\n" + "="*60)
    print("BATCH PREDICTION")
    print("="*60)
    
    predictions = re_model.batch_predict(examples, batch_size=2)
    
    print(f"\nProcessed {len(predictions)} samples")
    for pred in predictions:
        e1 = pred['e1']['text']
        e2 = pred['e2']['text']
        rel = pred['relation']
        conf = pred['confidence']
        print(f"  {e1:15s} → {rel:20s} → {e2:15s} (conf: {conf:.3f})")


if __name__ == "__main__":
    main()

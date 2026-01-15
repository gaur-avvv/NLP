"""
Evaluation Script

Comprehensive evaluation of the relation extraction system.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)
import pandas as pd
from src.pipeline import BioRelationshipExtractor
from src.data_utils import DataProcessor


def load_test_data(test_file: str) -> List[Dict]:
    """Load test data from file"""
    processor = DataProcessor()
    return processor.load_jsonl(test_file)


def evaluate_ner(pipeline, test_data):
    """
    Evaluate NER performance
    
    Args:
        pipeline: BioRelationshipExtractor instance
        test_data: Test data samples
        
    Returns:
        NER evaluation metrics
    """
    print("\n" + "="*60)
    print("NER EVALUATION")
    print("="*60)
    
    # Extract entities from test data
    all_predicted = []
    all_gold = []
    
    for sample in test_data:
        text = sample.get("sentence", sample.get("text", ""))
        predicted_entities = pipeline.extract_entities_only(text)
        
        all_predicted.extend([e['type'] for e in predicted_entities])
        
        # For gold entities, we'd need proper annotations
        # This is a simplified version
    
    print(f"Extracted entities from {len(test_data)} samples")
    print(f"Total entities predicted: {len(all_predicted)}")
    
    # Entity type distribution
    entity_types = {}
    for ent_type in all_predicted:
        entity_types[ent_type] = entity_types.get(ent_type, 0) + 1
    
    print("\nEntity Type Distribution:")
    for ent_type, count in sorted(entity_types.items()):
        print(f"  {ent_type:15s}: {count:4d}")
    
    return {
        "total_entities": len(all_predicted),
        "entity_types": entity_types
    }


def evaluate_relation_extraction(pipeline, test_data, relation_types):
    """
    Evaluate relation extraction performance
    
    Args:
        pipeline: BioRelationshipExtractor instance
        test_data: Test data with gold relations
        relation_types: List of relation types
        
    Returns:
        RE evaluation metrics
    """
    print("\n" + "="*60)
    print("RELATION EXTRACTION EVALUATION")
    print("="*60)
    
    all_predictions = []
    all_gold = []
    
    for sample in test_data:
        text = sample.get("sentence", sample.get("text", ""))
        gold_relation = sample.get("relation", "NO_RELATION")
        
        # Extract entities
        entities = pipeline.extract_entities_only(text)
        
        if len(entities) >= 2:
            # Use first two entities for simplicity
            e1, e2 = entities[0], entities[1]
            
            # Predict relation
            pred = pipeline.re_model.predict_relation(text, e1, e2)
            predicted_relation = pred['relation']
            
            all_predictions.append(predicted_relation)
            all_gold.append(gold_relation)
    
    # Calculate metrics
    print(f"\nEvaluated {len(all_predictions)} samples")
    
    # Overall metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_gold, all_predictions, average='weighted', zero_division=0
    )
    
    print(f"\nOverall Metrics:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    # Per-class metrics
    print(f"\nPer-Relation Type Metrics:")
    print("-"*60)
    report = classification_report(
        all_gold,
        all_predictions,
        labels=relation_types,
        target_names=relation_types,
        zero_division=0
    )
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(all_gold, all_predictions, labels=relation_types)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": all_predictions,
        "gold": all_gold,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }


def analyze_errors(predictions, gold, test_data, top_k=10):
    """
    Analyze prediction errors
    
    Args:
        predictions: Predicted labels
        gold: Gold labels
        test_data: Test samples
        top_k: Number of examples to show
        
    Returns:
        Error analysis
    """
    print("\n" + "="*60)
    print("ERROR ANALYSIS")
    print("="*60)
    
    errors = []
    for i, (pred, gold_label) in enumerate(zip(predictions, gold)):
        if pred != gold_label and i < len(test_data):
            sample = test_data[i]
            errors.append({
                "text": sample.get("sentence", sample.get("text", "")),
                "predicted": pred,
                "gold": gold_label,
                "e1": sample.get("e1", ""),
                "e2": sample.get("e2", "")
            })
    
    print(f"\nTotal errors: {len(errors)} / {len(predictions)} ({len(errors)/len(predictions)*100:.1f}%)")
    
    # Show top errors
    print(f"\nTop {min(top_k, len(errors))} Errors:")
    print("-"*60)
    for i, error in enumerate(errors[:top_k], 1):
        print(f"\n{i}. Text: {error['text'][:100]}...")
        print(f"   Entities: {error['e1']} <-> {error['e2']}")
        print(f"   Predicted: {error['predicted']}")
        print(f"   Gold:      {error['gold']}")
    
    return errors


def save_results(results, output_dir):
    """Save evaluation results to file"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_file = Path(output_dir) / "evaluation_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump({
            "ner_metrics": results.get("ner", {}),
            "re_metrics": {
                "precision": results["re"]["precision"],
                "recall": results["re"]["recall"],
                "f1": results["re"]["f1"]
            }
        }, f, indent=2)
    
    # Save confusion matrix
    cm_file = Path(output_dir) / "confusion_matrix.csv"
    cm = results["re"]["confusion_matrix"]
    df = pd.DataFrame(cm)
    df.to_csv(cm_file, index=False)
    
    print(f"\n✓ Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate biomedical relationship extraction system"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="./data/processed/test_re.jsonl",
        help="Path to test data"
    )
    parser.add_argument(
        "--ner_model",
        type=str,
        default="./ner_biobert_final",
        help="Path to NER model"
    )
    parser.add_argument(
        "--re_model",
        type=str,
        default=None,
        help="Path to RE model"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    # Check if test file exists
    if not Path(args.test_file).exists():
        print(f"Error: Test file not found: {args.test_file}")
        return
    
    # Load test data
    print("Loading test data...")
    test_data = load_test_data(args.test_file)
    print(f"Loaded {len(test_data)} test samples")
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = BioRelationshipExtractor(
        ner_model_path=args.ner_model,
        re_model_path=args.re_model
    )
    
    # Relation types
    relation_types = [
        "GENE-MUTATION", "MUTATION-DISEASE", "GENE-DISEASE",
        "DRUG-DISEASE", "GENE-PROTEIN", "PROTEIN-DISEASE",
        "DRUG-GENE", "PROTEIN-PROTEIN", "NO_RELATION"
    ]
    
    # Evaluate NER
    ner_results = evaluate_ner(pipeline, test_data)
    
    # Evaluate RE
    re_results = evaluate_relation_extraction(pipeline, test_data, relation_types)
    
    # Error analysis
    errors = analyze_errors(
        re_results["predictions"],
        re_results["gold"],
        test_data
    )
    
    # Save results
    results = {
        "ner": ner_results,
        "re": re_results,
        "errors": errors[:20]  # Save top 20 errors
    }
    save_results(results, args.output_dir)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

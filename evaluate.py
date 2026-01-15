#!/usr/bin/env python3
"""
Evaluation script for the biomedical relationship extraction system
"""

import argparse
import json
from typing import Dict, List
from src.pipeline import BioRelationshipExtractor
from src.data_utils import load_config
from sklearn.metrics import classification_report, precision_recall_fscore_support


def load_test_data(file_path: str) -> List[Dict]:
    """
    Load test data
    
    Args:
        file_path: Path to test data file
        
    Returns:
        List of test examples
    """
    data = []
    
    # Try JSONL format
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data
    except json.JSONDecodeError:
        pass
    
    # Try JSON format
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


def evaluate_ner(extractor, test_data: List[Dict]) -> Dict:
    """
    Evaluate NER performance
    
    Args:
        extractor: BioRelationshipExtractor instance
        test_data: Test data with ground truth entities
        
    Returns:
        Dictionary with evaluation metrics
    """
    total_tp = 0  # True positives
    total_fp = 0  # False positives
    total_fn = 0  # False negatives
    
    for item in test_data:
        text = item.get('sentence', item.get('text', ''))
        gold_entities = item.get('entities', [])
        
        # Extract entities
        pred_entities = extractor.ner_model.extract_entities(text)
        
        # Convert to sets for comparison (text + type)
        gold_set = {(e['text'].lower(), e['type']) for e in gold_entities}
        pred_set = {(e['text'].lower(), e['type']) for e in pred_entities}
        
        # Calculate metrics
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    # Calculate precision, recall, F1
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': total_tp,
        'false_positives': total_fp,
        'false_negatives': total_fn
    }


def evaluate_relation_extraction(extractor, test_data: List[Dict]) -> Dict:
    """
    Evaluate relation extraction performance
    
    Args:
        extractor: BioRelationshipExtractor instance
        test_data: Test data with ground truth relations
        
    Returns:
        Dictionary with evaluation metrics
    """
    y_true = []
    y_pred = []
    
    for item in test_data:
        text = item.get('sentence', item.get('text', ''))
        gold_relation = item.get('relation', 'NO_RELATION')
        
        # Use gold entities if available, otherwise extract them
        if 'entities' in item:
            entities = item['entities']
        else:
            entities = extractor.ner_model.extract_entities(text)
        
        # Extract relations
        relations = extractor.re_model.extract_relations(text, entities)
        
        # Get predicted relation (use highest confidence if multiple)
        if relations:
            pred_relation = max(relations, key=lambda x: x['confidence'])['relation']
        else:
            pred_relation = 'NO_RELATION'
        
        y_true.append(gold_relation)
        y_pred.append(pred_relation)
    
    # Calculate metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Generate classification report
    report = classification_report(y_true, y_pred, zero_division=0)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'classification_report': report
    }


def evaluate_end_to_end(extractor, test_data: List[Dict]) -> Dict:
    """
    Evaluate end-to-end pipeline
    
    Args:
        extractor: BioRelationshipExtractor instance
        test_data: Test data
        
    Returns:
        Dictionary with evaluation metrics
    """
    results = {
        'total_texts': len(test_data),
        'total_entities_found': 0,
        'total_relations_found': 0,
        'avg_entities_per_text': 0,
        'avg_relations_per_text': 0,
        'processing_times': []
    }
    
    import time
    
    for item in test_data:
        text = item.get('sentence', item.get('text', ''))
        
        # Time the extraction
        start_time = time.time()
        output = extractor.extract_from_text(text)
        end_time = time.time()
        
        results['total_entities_found'] += len(output['entities'])
        results['total_relations_found'] += len(output['relationships'])
        results['processing_times'].append(end_time - start_time)
    
    # Calculate averages
    if len(test_data) > 0:
        results['avg_entities_per_text'] = results['total_entities_found'] / len(test_data)
        results['avg_relations_per_text'] = results['total_relations_found'] / len(test_data)
        results['avg_processing_time'] = sum(results['processing_times']) / len(results['processing_times'])
    
    return results


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate biomedical relationship extraction system')
    parser.add_argument('--test-data', type=str, required=True, help='Test data file')
    parser.add_argument('--ner-model', type=str, default='./ner_biobert_final', help='NER model path')
    parser.add_argument('--re-model', type=str, default=None, help='RE model path')
    parser.add_argument('--output', type=str, default='evaluation_results.json', help='Output file')
    parser.add_argument('--eval-mode', type=str, default='all', 
                       choices=['ner', 'relation', 'end-to-end', 'all'],
                       help='Evaluation mode')
    args = parser.parse_args()
    
    print("="*60)
    print("Biomedical Relationship Extraction Evaluation")
    print("="*60)
    
    # Load test data
    print(f"\nLoading test data from {args.test_data}...")
    test_data = load_test_data(args.test_data)
    print(f"Loaded {len(test_data)} test examples")
    
    # Initialize extractor
    print("\nInitializing extractor...")
    extractor = BioRelationshipExtractor(
        ner_model_path=args.ner_model,
        re_model_path=args.re_model
    )
    
    # Run evaluations
    results = {}
    
    if args.eval_mode in ['ner', 'all']:
        print("\n" + "-"*60)
        print("Evaluating NER...")
        print("-"*60)
        ner_results = evaluate_ner(extractor, test_data)
        results['ner'] = ner_results
        
        print(f"\nNER Results:")
        print(f"  Precision: {ner_results['precision']:.4f}")
        print(f"  Recall:    {ner_results['recall']:.4f}")
        print(f"  F1 Score:  {ner_results['f1']:.4f}")
    
    if args.eval_mode in ['relation', 'all']:
        print("\n" + "-"*60)
        print("Evaluating Relation Extraction...")
        print("-"*60)
        re_results = evaluate_relation_extraction(extractor, test_data)
        results['relation_extraction'] = re_results
        
        print(f"\nRelation Extraction Results:")
        print(f"  Precision: {re_results['precision']:.4f}")
        print(f"  Recall:    {re_results['recall']:.4f}")
        print(f"  F1 Score:  {re_results['f1']:.4f}")
        print(f"\nClassification Report:")
        print(re_results['classification_report'])
    
    if args.eval_mode in ['end-to-end', 'all']:
        print("\n" + "-"*60)
        print("Evaluating End-to-End Pipeline...")
        print("-"*60)
        e2e_results = evaluate_end_to_end(extractor, test_data)
        results['end_to_end'] = e2e_results
        
        print(f"\nEnd-to-End Results:")
        print(f"  Total texts:           {e2e_results['total_texts']}")
        print(f"  Total entities found:  {e2e_results['total_entities_found']}")
        print(f"  Total relations found: {e2e_results['total_relations_found']}")
        print(f"  Avg entities/text:     {e2e_results['avg_entities_per_text']:.2f}")
        print(f"  Avg relations/text:    {e2e_results['avg_relations_per_text']:.2f}")
        print(f"  Avg processing time:   {e2e_results['avg_processing_time']:.3f}s")
    
    # Save results
    print(f"\n{'='*60}")
    print(f"Saving results to {args.output}...")
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()

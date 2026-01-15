#!/usr/bin/env python3
"""
Training script for relation extraction model
Fine-tunes BioBERT for relation classification
"""

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
from datasets import Dataset
import json
import argparse
from typing import Dict, List
from sklearn.metrics import classification_report, accuracy_score, f1_score


def load_relation_data(file_path: str) -> List[Dict]:
    """
    Load relation extraction training data
    
    Args:
        file_path: Path to training data file
        
    Returns:
        List of training examples
    """
    data = []
    
    # Try JSONL format first
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    data.append(item)
    except json.JSONDecodeError:
        # Try JSON format
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    
    return data


def prepare_dataset(data: List[Dict], tokenizer, relation_labels: Dict) -> Dataset:
    """
    Prepare dataset for training
    
    Args:
        data: Raw data items
        tokenizer: Tokenizer
        relation_labels: Mapping of relation types to IDs
        
    Returns:
        Prepared dataset
    """
    texts = []
    labels = []
    
    for item in data:
        # Mark entities in text
        text = item.get('sentence', item.get('text', ''))
        e1 = item.get('e1', {})
        e2 = item.get('e2', {})
        
        # Create marked text
        if isinstance(e1, dict) and isinstance(e2, dict):
            marked_text = f"[E1] {e1.get('text', '')} [E1] {text} [E2] {e2.get('text', '')} [E2]"
        else:
            marked_text = text
        
        texts.append(marked_text)
        
        # Get relation label
        relation = item.get('relation', 'NO_RELATION')
        label_id = relation_labels.get(relation, len(relation_labels) - 1)  # NO_RELATION as default
        labels.append(label_id)
    
    # Tokenize
    encodings = tokenizer(texts, truncation=True, padding=True, max_length=512)
    
    # Create dataset
    dataset_dict = {
        'input_ids': encodings['input_ids'],
        'attention_mask': encodings['attention_mask'],
        'labels': labels
    }
    
    return Dataset.from_dict(dataset_dict)


def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=-1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1
    }


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train relation extraction model')
    parser.add_argument('--train-data', type=str, required=True, help='Training data file')
    parser.add_argument('--val-data', type=str, default=None, help='Validation data file')
    parser.add_argument('--output-dir', type=str, default='./models/re_biobert', help='Output directory')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=2e-5, help='Learning rate')
    args = parser.parse_args()
    
    print("="*60)
    print("Relation Extraction Model Training")
    print("="*60)
    
    # Define relation labels
    relation_labels = {
        "GENE-MUTATION": 0,
        "MUTATION-DISEASE": 1,
        "GENE-DISEASE": 2,
        "DRUG-DISEASE": 3,
        "GENE-PROTEIN": 4,
        "PROTEIN-DISEASE": 5,
        "DRUG-GENE": 6,
        "PROTEIN-PROTEIN": 7,
        "NO_RELATION": 8
    }
    
    num_labels = len(relation_labels)
    
    # Load tokenizer and model
    print("\nLoading BioBERT model...")
    model_name = "dmis-lab/biobert-base-cased-v1.1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels
    )
    
    # Load and prepare data
    print(f"\nLoading training data from {args.train_data}...")
    train_data = load_relation_data(args.train_data)
    print(f"Loaded {len(train_data)} training examples")
    
    train_dataset = prepare_dataset(train_data, tokenizer, relation_labels)
    
    val_dataset = None
    if args.val_data:
        print(f"\nLoading validation data from {args.val_data}...")
        val_data = load_relation_data(args.val_data)
        print(f"Loaded {len(val_data)} validation examples")
        val_dataset = prepare_dataset(val_data, tokenizer, relation_labels)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_dir=f'{args.output_dir}/logs',
        logging_steps=10,
        save_steps=500,
        eval_steps=500 if val_dataset else None,
        evaluation_strategy="steps" if val_dataset else "no",
        save_total_limit=2,
        load_best_model_at_end=True if val_dataset else False,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics if val_dataset else None,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    print(f"\nSaving model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    # Save label mapping
    label_path = f"{args.output_dir}/relation_labels.json"
    with open(label_path, 'w') as f:
        json.dump(relation_labels, f, indent=2)
    print(f"Saved relation labels to {label_path}")
    
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)


if __name__ == "__main__":
    main()

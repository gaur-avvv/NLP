"""
Training Script for Relation Extraction Model

Train BioBERT model for biomedical relation classification.
"""

import os
import json
import argparse
from pathlib import Path
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np


def load_config(config_path="./config/re_config.yaml"):
    """Load configuration from YAML file"""
    try:
        import yaml
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except (ImportError, FileNotFoundError, Exception):
        # Return default config if YAML not available or file not found
        return {
            "model": {"name": "dmis-lab/biobert-base-cased-v1.1"},
            "training": {
                "output_dir": "./models/re_biobert",
                "learning_rate": 2e-5,
                "per_device_train_batch_size": 16,
                "per_device_eval_batch_size": 16,
                "num_train_epochs": 10,
                "weight_decay": 0.01
            },
            "relation_types": [
                "GENE-MUTATION", "MUTATION-DISEASE", "GENE-DISEASE",
                "DRUG-DISEASE", "GENE-PROTEIN", "PROTEIN-DISEASE",
                "DRUG-GENE", "PROTEIN-PROTEIN", "NO_RELATION"
            ]
        }


def load_data(train_file, test_file):
    """Load training and test data from JSONL files"""
    import pandas as pd
    
    train_df = pd.read_json(train_file, lines=True)
    test_df = pd.read_json(test_file, lines=True)
    
    return train_df, test_df


def prepare_dataset(df, relation_types):
    """Prepare dataset for training"""
    # Create label mappings
    label2id = {label: i for i, label in enumerate(relation_types)}
    id2label = {i: label for i, label in enumerate(relation_types)}
    
    # Prepare data
    data = []
    for _, row in df.iterrows():
        text = row.get("sentence", row.get("text", ""))
        e1 = row.get("e1", "")
        e2 = row.get("e2", "")
        
        # Handle different data formats
        if isinstance(e1, dict):
            e1 = e1.get("text", "")
        if isinstance(e2, dict):
            e2 = e2.get("text", "")
        
        relation = row.get("relation", "NO_RELATION")
        
        # Format input: text [SEP] entity1 [SEP] entity2
        formatted_text = f"{text} [SEP] {e1} [SEP] {e2}"
        
        # Get label
        label = label2id.get(relation, label2id.get("NO_RELATION", 0))
        
        data.append({
            "text": formatted_text,
            "label": label
        })
    
    return Dataset.from_list(data), label2id, id2label


def compute_metrics(pred):
    """Compute metrics for evaluation"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def train_relation_extractor(
    train_file,
    test_file,
    output_dir="./models/re_biobert",
    model_name="dmis-lab/biobert-base-cased-v1.1",
    num_epochs=10,
    batch_size=16,
    learning_rate=2e-5
):
    """
    Train relation extraction model
    
    Args:
        train_file: Path to training data
        test_file: Path to test data
        output_dir: Directory to save model
        model_name: Base model name
        num_epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
    """
    print("="*60)
    print("RELATION EXTRACTION MODEL TRAINING")
    print("="*60)
    
    # Load configuration
    config = load_config()
    relation_types = config.get("relation_types", [
        "GENE-MUTATION", "MUTATION-DISEASE", "GENE-DISEASE",
        "DRUG-DISEASE", "GENE-PROTEIN", "PROTEIN-DISEASE",
        "DRUG-GENE", "PROTEIN-PROTEIN", "NO_RELATION"
    ])
    
    print(f"\nRelation types: {len(relation_types)}")
    for rt in relation_types:
        print(f"  - {rt}")
    
    # Load data
    print(f"\nLoading data...")
    train_df, test_df = load_data(train_file, test_file)
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    
    # Prepare datasets
    print("\nPreparing datasets...")
    train_dataset, label2id, id2label = prepare_dataset(train_df, relation_types)
    test_dataset, _, _ = prepare_dataset(test_df, relation_types)
    
    # Load tokenizer and model
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(relation_types),
        id2label=id2label,
        label2id=label2id
    )
    
    # Tokenize datasets
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=512
        )
    
    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_dir=f"{output_dir}/logs",
        logging_steps=10
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("\nStarting training...")
    print("="*60)
    trainer.train()
    
    # Save final model
    print("\nSaving final model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save label mappings
    with open(f"{output_dir}/label_mappings.json", 'w') as f:
        json.dump({
            "label2id": label2id,
            "id2label": id2label,
            "relation_types": relation_types
        }, f, indent=2)
    
    # Evaluate
    print("\nFinal Evaluation:")
    print("="*60)
    metrics = trainer.evaluate()
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    print(f"\n✓ Model saved to {output_dir}")
    print("="*60)
    
    return trainer, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train relation extraction model"
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default="./data/processed/train_re.jsonl",
        help="Path to training data"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="./data/processed/test_re.jsonl",
        help="Path to test data"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models/re_biobert",
        help="Output directory for model"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="dmis-lab/biobert-base-cased-v1.1",
        help="Base model name"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate"
    )
    
    args = parser.parse_args()
    
    # Check if data files exist
    if not os.path.exists(args.train_file):
        print(f"Error: Training file not found: {args.train_file}")
        print("\nPlease prepare training data first using:")
        print("  python -c 'from src.data_utils import prepare_relation_extraction_dataset; "
              "prepare_relation_extraction_dataset(\"data/mixed_mutations_re_500.jsonl\")'")
        return
    
    if not os.path.exists(args.test_file):
        print(f"Error: Test file not found: {args.test_file}")
        return
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Train model
    train_relation_extractor(
        train_file=args.train_file,
        test_file=args.test_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )


if __name__ == "__main__":
    main()

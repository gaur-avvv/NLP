"""
NER Model Wrapper

Wrapper for the fine-tuned BioBERT NER model trained on biomedical entities.
Supports entities: GENE, MUT, DISEASE, DRUG, PROCESS
"""

import os
import json
from typing import List, Dict, Tuple
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline
)


class BioNERModel:
    """Wrapper for fine-tuned BioBERT NER model"""
    
    def __init__(self, model_path: str = "./ner_biobert_final"):
        """
        Initialize NER model
        
        Args:
            model_path: Path to fine-tuned NER model checkpoint
        """
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load label mappings
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "labels.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.entity_types = config.get("entity_types", [])
        else:
            # Default labels
            self.entity_types = [
                "O", "B-GENE", "I-GENE", "B-MUT", "I-MUT",
                "B-DISEASE", "I-DISEASE", "B-DRUG", "I-DRUG",
                "B-PROCESS", "I-PROCESS"
            ]
        
        self.id2label = {i: label for i, label in enumerate(self.entity_types)}
        self.label2id = {label: i for i, label in enumerate(self.entity_types)}
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load the fine-tuned model and tokenizer"""
        try:
            if os.path.exists(self.model_path):
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForTokenClassification.from_pretrained(
                    self.model_path
                ).to(self.device)
                self.ner_pipeline = pipeline(
                    "ner",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    aggregation_strategy="simple",
                    device=0 if self.device == "cuda" else -1
                )
                print(f"✓ Loaded NER model from {self.model_path}")
            else:
                # Fallback to base model if checkpoint not available
                print(f"⚠ Model checkpoint not found at {self.model_path}")
                print("  Using base BioBERT model (not fine-tuned)")
                model_name = "dmis-lab/biobert-base-cased-v1.1"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForTokenClassification.from_pretrained(
                    model_name,
                    num_labels=len(self.entity_types),
                    id2label=self.id2label,
                    label2id=self.label2id
                ).to(self.device)
                self.ner_pipeline = pipeline(
                    "ner",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    aggregation_strategy="simple",
                    device=0 if self.device == "cuda" else -1
                )
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text
        
        Args:
            text: Input text
            
        Returns:
            List of entities with their types, positions, and scores
        """
        if not text.strip():
            return []
        
        # Run NER pipeline
        entities = self.ner_pipeline(text)
        
        # Post-process entities
        processed_entities = []
        for ent in entities:
            # Use tokenizer to properly decode subword tokens
            entity_text = ent["word"]
            # The aggregation_strategy="simple" already handles subword merging
            # but we ensure clean text
            entity_text = entity_text.strip()
            
            entity_dict = {
                "text": entity_text,
                "type": ent["entity_group"],
                "start": ent["start"],
                "end": ent["end"],
                "score": float(ent["score"])
            }
            processed_entities.append(entity_dict)
        
        return processed_entities
    
    def extract_entities_detailed(self, text: str) -> Dict:
        """
        Extract entities with detailed information including context
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with entities, text, and metadata
        """
        entities = self.extract_entities(text)
        
        # Group entities by type
        entities_by_type = {}
        for ent in entities:
            ent_type = ent["type"]
            if ent_type not in entities_by_type:
                entities_by_type[ent_type] = []
            entities_by_type[ent_type].append(ent)
        
        return {
            "text": text,
            "entities": entities,
            "entities_by_type": entities_by_type,
            "num_entities": len(entities),
            "entity_counts": {k: len(v) for k, v in entities_by_type.items()}
        }
    
    def get_entity_spans(self, text: str) -> List[Tuple[str, int, int, str]]:
        """
        Get entity spans in format (text, start, end, type)
        
        Args:
            text: Input text
            
        Returns:
            List of tuples (entity_text, start_pos, end_pos, entity_type)
        """
        entities = self.extract_entities(text)
        return [(e["text"], e["start"], e["end"], e["type"]) for e in entities]


def load_ner_model(model_path: str = "./ner_biobert_final") -> BioNERModel:
    """
    Convenience function to load NER model
    
    Args:
        model_path: Path to model checkpoint
        
    Returns:
        Loaded NER model instance
    """
    return BioNERModel(model_path)


if __name__ == "__main__":
    # Example usage
    model = BioNERModel()
    
    sample_text = "BRAF V600E mutation is associated with melanoma and can be treated with vemurafenib."
    
    print("Sample Text:", sample_text)
    print("\nExtracted Entities:")
    
    entities = model.extract_entities(sample_text)
    for ent in entities:
        print(f"  {ent['text']:20s} | {ent['type']:10s} | Score: {ent['score']:.3f}")

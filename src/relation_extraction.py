"""
Relation Extraction Module

BioBERT-based model for extracting relationships between biomedical entities.
"""

import os
import json
from typing import List, Dict, Optional, Tuple
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)
import numpy as np


class RelationExtractor:
    """BioBERT-based relation extraction model"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize relation extraction model
        
        Args:
            model_path: Path to fine-tuned RE model (optional)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load relation types
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "labels.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.relation_types = config.get("relation_types", [])
        else:
            # Default relation types
            self.relation_types = [
                "GENE-MUTATION", "MUTATION-DISEASE", "GENE-DISEASE",
                "DRUG-DISEASE", "GENE-PROTEIN", "PROTEIN-DISEASE",
                "DRUG-GENE", "PROTEIN-PROTEIN", "NO_RELATION"
            ]
        
        self.id2label = {i: rel for i, rel in enumerate(self.relation_types)}
        self.label2id = {rel: i for i, rel in enumerate(self.relation_types)}
        
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        """Load the relation extraction model"""
        try:
            if self.model_path and os.path.exists(self.model_path):
                # Load fine-tuned model
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path
                ).to(self.device)
                print(f"✓ Loaded RE model from {self.model_path}")
            else:
                # Use base model (not fine-tuned)
                print("⚠ Using base BioBERT model (not fine-tuned for RE)")
                model_name = "dmis-lab/biobert-base-cased-v1.1"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=len(self.relation_types),
                    id2label=self.id2label,
                    label2id=self.label2id
                ).to(self.device)
            
            self.model.eval()
        except Exception as e:
            print(f"✗ Error loading RE model: {e}")
            raise
    
    def _format_input(self, text: str, e1: Dict, e2: Dict) -> str:
        """
        Format input for relation extraction
        
        Args:
            text: Sentence/context text
            e1: First entity dict with 'text' and 'type'
            e2: Second entity dict with 'text' and 'type'
            
        Returns:
            Formatted input string
        """
        # Format: [CLS] sentence [SEP] entity1 [SEP] entity2 [SEP]
        e1_text = e1.get("text", "")
        e2_text = e2.get("text", "")
        
        return f"{text} [SEP] {e1_text} [SEP] {e2_text}"
    
    def predict_relation(
        self,
        text: str,
        e1: Dict,
        e2: Dict,
        return_scores: bool = False
    ) -> Dict:
        """
        Predict relation between two entities
        
        Args:
            text: Context text
            e1: First entity
            e2: Second entity
            return_scores: Whether to return all relation scores
            
        Returns:
            Dictionary with relation prediction
        """
        # Format input
        input_text = self._format_input(text, e1, e2)
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
        
        # Get predicted relation
        pred_idx = torch.argmax(probs, dim=-1).item()
        pred_relation = self.id2label[pred_idx]
        confidence = probs[0][pred_idx].item()
        
        result = {
            "relation": pred_relation,
            "confidence": confidence,
            "e1": e1,
            "e2": e2
        }
        
        if return_scores:
            all_scores = {
                self.id2label[i]: probs[0][i].item()
                for i in range(len(self.relation_types))
            }
            result["all_scores"] = all_scores
        
        return result
    
    def extract_relations(
        self,
        text: str,
        entity_pairs: List[Tuple[Dict, Dict]],
        threshold: float = 0.5
    ) -> List[Dict]:
        """
        Extract relations for multiple entity pairs
        
        Args:
            text: Context text
            entity_pairs: List of (entity1, entity2) tuples
            threshold: Confidence threshold for filtering
            
        Returns:
            List of extracted relations
        """
        relations = []
        
        for e1, e2 in entity_pairs:
            pred = self.predict_relation(text, e1, e2)
            
            # Filter by confidence and relation type
            if pred["confidence"] >= threshold and pred["relation"] != "NO_RELATION":
                relations.append(pred)
        
        return relations
    
    def batch_predict(
        self,
        samples: List[Dict],
        batch_size: int = 16
    ) -> List[Dict]:
        """
        Batch prediction for multiple samples
        
        Args:
            samples: List of samples with 'text', 'e1', 'e2'
            batch_size: Batch size for processing
            
        Returns:
            List of predictions
        """
        predictions = []
        
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            
            # Format inputs
            input_texts = [
                self._format_input(s["text"], s["e1"], s["e2"])
                for s in batch
            ]
            
            # Tokenize
            inputs = self.tokenizer(
                input_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
            
            # Process predictions
            for j, sample in enumerate(batch):
                pred_idx = torch.argmax(probs[j]).item()
                pred_relation = self.id2label[pred_idx]
                confidence = probs[j][pred_idx].item()
                
                predictions.append({
                    "text": sample["text"],
                    "e1": sample["e1"],
                    "e2": sample["e2"],
                    "relation": pred_relation,
                    "confidence": confidence
                })
        
        return predictions
    
    def get_relation_features(
        self,
        text: str,
        e1: Dict,
        e2: Dict
    ) -> Dict:
        """
        Extract features for relation classification
        
        Args:
            text: Context text
            e1: First entity
            e2: Second entity
            
        Returns:
            Dictionary of features
        """
        # Calculate distance between entities
        e1_start = e1.get("start", 0)
        e1_end = e1.get("end", e1_start)
        e2_start = e2.get("start", 0)
        e2_end = e2.get("end", e2_start)
        distance = abs(e2_start - e1_start)
        
        # Entity types
        e1_type = e1.get("type", "").replace("B-", "").replace("I-", "")
        e2_type = e2.get("type", "").replace("B-", "").replace("I-", "")
        
        # Context features - get text between entities (excluding the entities themselves)
        start_pos = min(e1_end, e2_end)
        end_pos = max(e1_start, e2_start)
        words_between = text[start_pos:end_pos].split() if start_pos < end_pos else []
        
        return {
            "distance": distance,
            "e1_type": e1_type,
            "e2_type": e2_type,
            "words_between": len(words_between),
            "entity_pair": f"{e1_type}-{e2_type}"
        }


def load_relation_extractor(model_path: Optional[str] = None) -> RelationExtractor:
    """
    Convenience function to load relation extractor
    
    Args:
        model_path: Path to fine-tuned model
        
    Returns:
        RelationExtractor instance
    """
    return RelationExtractor(model_path)


if __name__ == "__main__":
    # Example usage
    re_model = RelationExtractor()
    
    text = "BRAF V600E mutation is associated with melanoma."
    e1 = {"text": "BRAF", "type": "GENE", "start": 0}
    e2 = {"text": "V600E", "type": "MUT", "start": 5}
    
    result = re_model.predict_relation(text, e1, e2, return_scores=True)
    
    print("Text:", text)
    print(f"Entity 1: {e1['text']} ({e1['type']})")
    print(f"Entity 2: {e2['text']} ({e2['type']})")
    print(f"Predicted Relation: {result['relation']}")
    print(f"Confidence: {result['confidence']:.3f}")

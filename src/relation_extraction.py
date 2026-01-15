"""
Relation Extraction Module
Extracts relationships between biomedical entities
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import List, Dict, Tuple, Optional
import json
import os


class RelationExtractor:
    """
    Relation extraction model for identifying relationships between entity pairs
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the relation extractor
        
        Args:
            model_path: Path to fine-tuned relation extraction model (optional)
        """
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        
        if model_path and os.path.exists(model_path):
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model.eval()
        
        # Relation types
        self.relation_types = [
            "GENE-MUTATION",
            "MUTATION-DISEASE", 
            "GENE-DISEASE",
            "DRUG-DISEASE",
            "GENE-PROTEIN",
            "PROTEIN-DISEASE",
            "DRUG-GENE",
            "PROTEIN-PROTEIN",
            "NO_RELATION"
        ]
        
    def extract_relations(self, text: str, entities: List[Dict]) -> List[Dict]:
        """
        Extract relationships between entity pairs
        
        Args:
            text: Input text
            entities: List of detected entities
            
        Returns:
            List of relationships with confidence scores
        """
        pairs = self.generate_entity_pairs(entities)
        relations = []
        
        for e1, e2 in pairs:
            if self.model:
                relation, confidence = self.classify_relation_ml(text, e1, e2)
            else:
                # Use rule-based extraction when ML model is not available
                relation, confidence = self.classify_relation_rules(text, e1, e2)
            
            if relation != "NO_RELATION":
                relations.append({
                    'entity1': e1,
                    'entity2': e2,
                    'relation': relation,
                    'confidence': confidence
                })
        
        return relations
    
    def generate_entity_pairs(self, entities: List[Dict]) -> List[Tuple[Dict, Dict]]:
        """
        Generate all valid entity pairs for relation extraction
        
        Args:
            entities: List of entities
            
        Returns:
            List of entity pairs
        """
        pairs = []
        for i, e1 in enumerate(entities):
            for e2 in entities[i+1:]:
                # Only consider pairs that are reasonably close (within 100 chars)
                distance = abs(e1['start'] - e2['start'])
                if distance < 100:
                    pairs.append((e1, e2))
        return pairs
    
    def classify_relation_ml(self, text: str, e1: Dict, e2: Dict) -> Tuple[str, float]:
        """
        Classify relationship using ML model
        
        Args:
            text: Input text
            e1: First entity
            e2: Second entity
            
        Returns:
            Tuple of (relation_type, confidence)
        """
        # Mark entities in text for classification
        marked_text = self._mark_entities_in_text(text, e1, e2)
        
        # Tokenize and predict
        inputs = self.tokenizer(marked_text, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()
        
        relation = self.relation_types[pred_idx] if pred_idx < len(self.relation_types) else "NO_RELATION"
        return relation, confidence
    
    def classify_relation_rules(self, text: str, e1: Dict, e2: Dict) -> Tuple[str, float]:
        """
        Classify relationship using rule-based approach
        
        Args:
            text: Input text
            e1: First entity
            e2: Second entity
            
        Returns:
            Tuple of (relation_type, confidence)
        """
        type1 = e1['type']
        type2 = e2['type']
        
        # Extract context between entities
        start = min(e1['start'], e2['start'])
        end = max(e1['end'], e2['end'])
        context = text[start:end].lower()
        
        # Rule-based classification
        rules = {
            ('GENE', 'MUT'): ('GENE-MUTATION', ['mutation', 'variant', 'contains', 'has']),
            ('MUT', 'GENE'): ('GENE-MUTATION', ['in', 'of', 'within']),
            ('MUT', 'DISEASE'): ('MUTATION-DISEASE', ['causes', 'associated', 'linked', 'risk', 'observed in']),
            ('DISEASE', 'MUT'): ('MUTATION-DISEASE', ['caused by', 'due to', 'with']),
            ('GENE', 'DISEASE'): ('GENE-DISEASE', ['associated', 'linked', 'risk', 'implicated']),
            ('DISEASE', 'GENE'): ('GENE-DISEASE', ['involves', 'affects']),
            ('DRUG', 'DISEASE'): ('DRUG-DISEASE', ['treats', 'therapy', 'treatment', 'for']),
            ('DISEASE', 'DRUG'): ('DRUG-DISEASE', ['treated with', 'therapy', 'responds to']),
            ('DRUG', 'GENE'): ('DRUG-GENE', ['targets', 'inhibits', 'binds']),
            ('GENE', 'DRUG'): ('DRUG-GENE', ['targeted by', 'inhibited by']),
            ('GENE', 'PROCESS'): ('GENE-PROTEIN', ['encodes', 'expresses', 'produces']),
        }
        
        key = (type1, type2)
        if key in rules:
            relation_type, keywords = rules[key]
            # Check if any keyword is in context
            for keyword in keywords:
                if keyword in context:
                    return relation_type, 0.75  # Rule-based confidence
        
        return "NO_RELATION", 0.0
    
    def _mark_entities_in_text(self, text: str, e1: Dict, e2: Dict) -> str:
        """
        Mark entities in text with special tokens for the model
        
        Args:
            text: Original text
            e1: First entity
            e2: Second entity
            
        Returns:
            Text with marked entities
        """
        # Sort entities by position
        entities = sorted([e1, e2], key=lambda x: x['start'])
        
        # Build marked text
        marked = ""
        last_pos = 0
        
        for i, entity in enumerate(entities):
            marked += text[last_pos:entity['start']]
            marker = "[E1]" if entity == e1 else "[E2]"
            marked += f"{marker} {entity['text']} {marker}"
            last_pos = entity['end']
        
        marked += text[last_pos:]
        return marked

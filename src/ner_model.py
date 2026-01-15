"""
Named Entity Recognition Model Wrapper
Wrapper for the fine-tuned BioBERT NER model
"""

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from typing import List, Dict
import os


class NERModel:
    """
    Wrapper for BioBERT NER model for biomedical entity extraction
    """
    
    def __init__(self, model_path: str = "./ner_biobert_final"):
        """
        Initialize NER model
        
        Args:
            model_path: Path to fine-tuned NER model
        """
        self.model_path = model_path
        self.label_list = [
            "O", "B-GENE", "I-GENE", "B-MUT", "I-MUT",
            "B-DISEASE", "I-DISEASE", "B-DRUG", "I-DRUG",
            "B-PROCESS", "I-PROCESS"
        ]
        
        # Load model if path exists
        if os.path.exists(model_path):
            self.model = AutoModelForTokenClassification.from_pretrained(model_path)
            self.tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
            self.model.eval()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            # Fallback to base BioBERT if fine-tuned model not available
            print(f"Warning: Model not found at {model_path}, using base BioBERT")
            self.tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
            self.model = None
            self.device = torch.device("cpu")
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract entities from text
        
        Args:
            text: Input text
            
        Returns:
            List of extracted entities
        """
        if self.model is None:
            # Return empty list if model not loaded
            return []
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
            return_offsets_mapping=True
        )
        
        offset_mapping = inputs.pop("offset_mapping")[0]
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)
        
        # Convert predictions to entities
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        labels = [self.label_list[p] for p in predictions[0].cpu().numpy()]
        
        entities = self.align_entities(text, tokens, labels, offset_mapping)
        return entities
    
    def align_entities(
        self,
        text: str,
        tokens: List[str],
        labels: List[str],
        offset_mapping: torch.Tensor
    ) -> List[Dict]:
        """
        Align predicted labels with original text to extract entities
        
        Args:
            text: Original text
            tokens: List of tokens
            labels: List of predicted labels
            offset_mapping: Token offset mapping
            
        Returns:
            List of entities
        """
        entities = []
        current_entity = None
        
        for i, (token, label) in enumerate(zip(tokens, labels)):
            # Skip special tokens
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            
            # Get offset
            start, end = offset_mapping[i].tolist()
            
            if label.startswith('B-'):
                # Start of new entity
                if current_entity:
                    entities.append(current_entity)
                
                entity_type = label[2:]
                current_entity = {
                    'text': text[start:end],
                    'start': start,
                    'end': end,
                    'type': entity_type
                }
            
            elif label.startswith('I-') and current_entity:
                # Continuation of entity
                entity_type = label[2:]
                if entity_type == current_entity['type']:
                    # Extend entity
                    current_entity['end'] = end
                    current_entity['text'] = text[current_entity['start']:end]
            
            else:
                # O label or mismatched I- label
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        # Add last entity if exists
        if current_entity:
            entities.append(current_entity)
        
        return entities
    
    def predict_batch(self, texts: List[str]) -> List[List[Dict]]:
        """
        Extract entities from multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of entity lists
        """
        return [self.extract_entities(text) for text in texts]

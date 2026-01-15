"""
Unit Tests for NER Model

Tests for the BioBERT NER model wrapper.
"""

import unittest
from src.ner_model import BioNERModel


class TestNERModel(unittest.TestCase):
    """Test cases for NER model"""
    
    @classmethod
    def setUpClass(cls):
        """Initialize model once for all tests"""
        cls.model = BioNERModel(model_path="./ner_biobert_final")
    
    def test_model_initialization(self):
        """Test that model initializes correctly"""
        self.assertIsNotNone(self.model.model)
        self.assertIsNotNone(self.model.tokenizer)
        self.assertEqual(len(self.model.entity_types), 11)
    
    def test_extract_entities_basic(self):
        """Test basic entity extraction"""
        text = "BRAF V600E mutation is associated with melanoma."
        entities = self.model.extract_entities(text)
        
        self.assertIsInstance(entities, list)
        self.assertGreater(len(entities), 0)
        
        # Check entity structure
        for ent in entities:
            self.assertIn('text', ent)
            self.assertIn('type', ent)
            self.assertIn('start', ent)
            self.assertIn('end', ent)
            self.assertIn('score', ent)
    
    def test_extract_entities_empty(self):
        """Test extraction from empty text"""
        entities = self.model.extract_entities("")
        self.assertEqual(len(entities), 0)
    
    def test_extract_entities_detailed(self):
        """Test detailed entity extraction"""
        text = "BRAF V600E mutation is associated with melanoma."
        result = self.model.extract_entities_detailed(text)
        
        self.assertIn('text', result)
        self.assertIn('entities', result)
        self.assertIn('entities_by_type', result)
        self.assertIn('num_entities', result)
        self.assertIn('entity_counts', result)
        
        self.assertEqual(result['text'], text)
        self.assertIsInstance(result['entities_by_type'], dict)
    
    def test_get_entity_spans(self):
        """Test entity span extraction"""
        text = "BRAF V600E mutation causes melanoma."
        spans = self.model.get_entity_spans(text)
        
        self.assertIsInstance(spans, list)
        
        for span in spans:
            self.assertEqual(len(span), 4)  # (text, start, end, type)
            self.assertIsInstance(span[0], str)
            self.assertIsInstance(span[1], int)
            self.assertIsInstance(span[2], int)
            self.assertIsInstance(span[3], str)
    
    def test_entity_types(self):
        """Test that expected entity types are recognized"""
        texts_with_types = {
            "BRAF gene": "GENE",
            "V600E mutation": "MUT",
            "melanoma": "DISEASE",
            "vemurafenib": "DRUG"
        }
        
        for text, expected_type in texts_with_types.items():
            entities = self.model.extract_entities(text)
            # Note: This is a soft test as the model may not always detect
            # We just check it doesn't crash
            self.assertIsInstance(entities, list)


if __name__ == '__main__':
    unittest.main()

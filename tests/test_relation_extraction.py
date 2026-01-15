"""
Unit Tests for Relation Extraction

Tests for the relation extraction model.
"""

import unittest
from src.relation_extraction import RelationExtractor


class TestRelationExtraction(unittest.TestCase):
    """Test cases for relation extraction"""
    
    @classmethod
    def setUpClass(cls):
        """Initialize model once for all tests"""
        cls.model = RelationExtractor(model_path=None)
    
    def test_model_initialization(self):
        """Test that model initializes correctly"""
        self.assertIsNotNone(self.model.model)
        self.assertIsNotNone(self.model.tokenizer)
        self.assertEqual(len(self.model.relation_types), 9)
    
    def test_predict_relation(self):
        """Test basic relation prediction"""
        text = "BRAF V600E mutation is associated with melanoma."
        e1 = {"text": "BRAF", "type": "GENE", "start": 0}
        e2 = {"text": "V600E", "type": "MUT", "start": 5}
        
        result = self.model.predict_relation(text, e1, e2)
        
        self.assertIn('relation', result)
        self.assertIn('confidence', result)
        self.assertIn('e1', result)
        self.assertIn('e2', result)
        
        self.assertIsInstance(result['relation'], str)
        self.assertIsInstance(result['confidence'], float)
        self.assertGreaterEqual(result['confidence'], 0.0)
        self.assertLessEqual(result['confidence'], 1.0)
    
    def test_predict_relation_with_scores(self):
        """Test relation prediction with all scores"""
        text = "BRAF V600E mutation causes melanoma."
        e1 = {"text": "V600E", "type": "MUT", "start": 5}
        e2 = {"text": "melanoma", "type": "DISEASE", "start": 28}
        
        result = self.model.predict_relation(text, e1, e2, return_scores=True)
        
        self.assertIn('all_scores', result)
        self.assertIsInstance(result['all_scores'], dict)
        self.assertEqual(len(result['all_scores']), len(self.model.relation_types))
    
    def test_extract_relations(self):
        """Test extracting relations from entity pairs"""
        text = "BRAF V600E mutation is linked to melanoma."
        entity_pairs = [
            (
                {"text": "BRAF", "type": "GENE", "start": 0},
                {"text": "V600E", "type": "MUT", "start": 5}
            ),
            (
                {"text": "V600E", "type": "MUT", "start": 5},
                {"text": "melanoma", "type": "DISEASE", "start": 33}
            )
        ]
        
        relations = self.model.extract_relations(text, entity_pairs, threshold=0.0)
        
        self.assertIsInstance(relations, list)
        for rel in relations:
            self.assertIn('relation', rel)
            self.assertIn('confidence', rel)
    
    def test_batch_predict(self):
        """Test batch prediction"""
        samples = [
            {
                "text": "BRAF V600E mutation in melanoma.",
                "e1": {"text": "BRAF", "type": "GENE", "start": 0},
                "e2": {"text": "V600E", "type": "MUT", "start": 5}
            },
            {
                "text": "Vemurafenib treats melanoma.",
                "e1": {"text": "Vemurafenib", "type": "DRUG", "start": 0},
                "e2": {"text": "melanoma", "type": "DISEASE", "start": 19}
            }
        ]
        
        predictions = self.model.batch_predict(samples, batch_size=2)
        
        self.assertEqual(len(predictions), len(samples))
        for pred in predictions:
            self.assertIn('relation', pred)
            self.assertIn('confidence', pred)
    
    def test_get_relation_features(self):
        """Test feature extraction"""
        text = "BRAF V600E mutation is found in melanoma."
        e1 = {"text": "BRAF", "type": "GENE", "start": 0}
        e2 = {"text": "V600E", "type": "MUT", "start": 5}
        
        features = self.model.get_relation_features(text, e1, e2)
        
        self.assertIn('distance', features)
        self.assertIn('e1_type', features)
        self.assertIn('e2_type', features)
        self.assertIn('words_between', features)
        self.assertIn('entity_pair', features)


if __name__ == '__main__':
    unittest.main()

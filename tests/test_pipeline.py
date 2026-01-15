"""
Unit Tests for Pipeline

Tests for the end-to-end extraction pipeline.
"""

import unittest
from src.pipeline import BioRelationshipExtractor


class TestPipeline(unittest.TestCase):
    """Test cases for extraction pipeline"""
    
    @classmethod
    def setUpClass(cls):
        """Initialize pipeline once for all tests"""
        cls.pipeline = BioRelationshipExtractor(
            ner_model_path="./ner_biobert_final",
            re_model_path=None
        )
    
    def test_pipeline_initialization(self):
        """Test that pipeline initializes correctly"""
        self.assertIsNotNone(self.pipeline.ner_model)
        self.assertIsNotNone(self.pipeline.re_model)
        self.assertIsNotNone(self.pipeline.data_processor)
        self.assertIsNotNone(self.pipeline.explainer)
    
    def test_extract_from_text(self):
        """Test full extraction pipeline"""
        text = "BRAF V600E mutation is associated with melanoma."
        
        result = self.pipeline.extract_from_text(text, confidence_threshold=0.0)
        
        # Check structure
        self.assertIn('text', result)
        self.assertIn('entities', result)
        self.assertIn('relationships', result)
        self.assertIn('graph', result)
        self.assertIn('explanations', result)
        self.assertIn('summary', result)
        self.assertIn('metadata', result)
        
        # Check types
        self.assertIsInstance(result['entities'], list)
        self.assertIsInstance(result['relationships'], list)
        self.assertIsInstance(result['graph'], dict)
        self.assertIsInstance(result['summary'], str)
    
    def test_extract_from_empty_text(self):
        """Test extraction from empty text"""
        result = self.pipeline.extract_from_text("")
        
        self.assertEqual(len(result['entities']), 0)
        self.assertEqual(len(result['relationships']), 0)
        self.assertEqual(result['metadata']['num_entities'], 0)
    
    def test_extract_from_texts(self):
        """Test batch extraction"""
        texts = [
            "BRAF V600E mutation causes melanoma.",
            "TP53 mutations are found in cancer."
        ]
        
        results = self.pipeline.extract_from_texts(texts, confidence_threshold=0.0)
        
        self.assertEqual(len(results), len(texts))
        for result in results:
            self.assertIn('entities', result)
            self.assertIn('relationships', result)
    
    def test_extract_entities_only(self):
        """Test entity-only extraction"""
        text = "BRAF V600E mutation in melanoma."
        entities = self.pipeline.extract_entities_only(text)
        
        self.assertIsInstance(entities, list)
        if len(entities) > 0:
            self.assertIn('text', entities[0])
            self.assertIn('type', entities[0])
    
    def test_extract_relations_only(self):
        """Test relation-only extraction"""
        text = "BRAF V600E mutation causes melanoma."
        entities = [
            {"text": "BRAF", "type": "GENE", "start": 0},
            {"text": "V600E", "type": "MUT", "start": 5},
            {"text": "melanoma", "type": "DISEASE", "start": 27}
        ]
        
        relations = self.pipeline.extract_relations_only(
            text, entities, threshold=0.0
        )
        
        self.assertIsInstance(relations, list)
    
    def test_build_knowledge_graph(self):
        """Test knowledge graph construction"""
        text = "BRAF V600E mutation is linked to melanoma."
        
        kg = self.pipeline.build_knowledge_graph(text, confidence_threshold=0.0)
        
        self.assertIsNotNone(kg)
        self.assertIsNotNone(kg.graph)
        
        stats = kg.get_statistics()
        self.assertIn('num_entities', stats)
        self.assertIn('num_relations', stats)
    
    def test_graph_structure(self):
        """Test graph data structure"""
        text = "BRAF V600E mutation causes melanoma."
        result = self.pipeline.extract_from_text(text, confidence_threshold=0.0)
        
        graph = result['graph']
        self.assertIn('nodes', graph)
        self.assertIn('edges', graph)
        self.assertIn('statistics', graph)
        
        self.assertIsInstance(graph['nodes'], list)
        self.assertIsInstance(graph['edges'], list)
        self.assertIsInstance(graph['statistics'], dict)
    
    def test_metadata(self):
        """Test metadata accuracy"""
        text = "BRAF mutation is found in melanoma."
        result = self.pipeline.extract_from_text(text, confidence_threshold=0.0)
        
        metadata = result['metadata']
        self.assertEqual(metadata['num_entities'], len(result['entities']))
        self.assertEqual(metadata['num_relationships'], len(result['relationships']))


if __name__ == '__main__':
    unittest.main()

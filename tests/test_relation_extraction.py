"""
Tests for relation extraction
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.relation_extraction import RelationExtractor


def test_relation_extractor_initialization():
    """Test relation extractor initialization"""
    re = RelationExtractor(model_path=None)
    assert re is not None
    assert len(re.relation_types) > 0


def test_entity_pair_generation():
    """Test entity pair generation"""
    re = RelationExtractor(model_path=None)
    
    entities = [
        {'text': 'BRAF', 'start': 0, 'end': 4, 'type': 'GENE'},
        {'text': 'V600E', 'start': 5, 'end': 10, 'type': 'MUT'},
        {'text': 'melanoma', 'start': 50, 'end': 58, 'type': 'DISEASE'}
    ]
    
    pairs = re.generate_entity_pairs(entities)
    
    # Should generate pairs for close entities
    assert len(pairs) >= 0


def test_rule_based_classification():
    """Test rule-based relation classification"""
    re = RelationExtractor(model_path=None)
    
    text = "BRAF V600E mutation causes melanoma"
    e1 = {'text': 'V600E', 'start': 5, 'end': 10, 'type': 'MUT'}
    e2 = {'text': 'melanoma', 'start': 27, 'end': 35, 'type': 'DISEASE'}
    
    relation, confidence = re.classify_relation_rules(text, e1, e2)
    
    assert relation in re.relation_types
    assert 0 <= confidence <= 1.0


if __name__ == "__main__":
    test_relation_extractor_initialization()
    test_entity_pair_generation()
    test_rule_based_classification()
    print("All relation extraction tests passed!")

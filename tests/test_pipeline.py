"""
Tests for complete pipeline
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline import BioRelationshipExtractor


def test_pipeline_initialization():
    """Test pipeline initialization"""
    # Should not raise error even if models don't exist
    extractor = BioRelationshipExtractor(
        ner_model_path="./nonexistent_path",
        re_model_path=None
    )
    assert extractor is not None


def test_extract_from_empty_text():
    """Test extraction from empty text"""
    extractor = BioRelationshipExtractor(
        ner_model_path="./nonexistent_path",
        re_model_path=None
    )
    
    results = extractor.extract_from_text("")
    
    assert 'entities' in results
    assert 'relationships' in results
    assert 'graph' in results
    assert 'explanations' in results
    assert len(results['entities']) == 0


def test_extract_structure():
    """Test that extraction returns correct structure"""
    extractor = BioRelationshipExtractor(
        ner_model_path="./nonexistent_path",
        re_model_path=None
    )
    
    text = "The BRAF V600E mutation causes melanoma."
    results = extractor.extract_from_text(text)
    
    # Check structure
    assert isinstance(results, dict)
    assert 'entities' in results
    assert 'relationships' in results
    assert 'graph' in results
    assert 'explanations' in results
    assert 'text' in results
    
    # Check graph structure
    assert 'nodes' in results['graph']
    assert 'edges' in results['graph']


if __name__ == "__main__":
    test_pipeline_initialization()
    test_extract_from_empty_text()
    test_extract_structure()
    print("All pipeline tests passed!")

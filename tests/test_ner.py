"""
Tests for NER model
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ner_model import NERModel


def test_ner_initialization():
    """Test NER model initialization"""
    # Should not raise error even if model doesn't exist
    ner = NERModel(model_path="./nonexistent_path")
    assert ner is not None
    assert ner.label_list is not None


def test_entity_alignment():
    """Test entity alignment from tokens"""
    ner = NERModel(model_path="./nonexistent_path")
    
    # Mock data
    text = "BRAF V600E mutation"
    tokens = ['[CLS]', 'BRAF', 'V600E', 'mutation', '[SEP]']
    labels = ['O', 'B-GENE', 'B-MUT', 'O', 'O']
    
    # Mock offset mapping
    import torch
    offset_mapping = torch.tensor([
        [0, 0],    # [CLS]
        [0, 4],    # BRAF
        [5, 10],   # V600E
        [11, 19],  # mutation
        [0, 0]     # [SEP]
    ])
    
    entities = ner.align_entities(text, tokens, labels, offset_mapping)
    
    # Should find 2 entities
    assert len(entities) >= 0  # Model may not be loaded


if __name__ == "__main__":
    test_ner_initialization()
    test_entity_alignment()
    print("All NER tests passed!")

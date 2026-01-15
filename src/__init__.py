"""
Biomedical Relationship Extraction System
Extracts relationships between genes, proteins, diseases, drugs, and mutations
"""

__version__ = "1.0.0"

from .pipeline import BioRelationshipExtractor
from .relation_extraction import RelationExtractor
from .knowledge_graph import KnowledgeGraphBuilder
from .explainer import RelationshipExplainer

__all__ = [
    "BioRelationshipExtractor",
    "RelationExtractor",
    "KnowledgeGraphBuilder",
    "RelationshipExplainer",
]

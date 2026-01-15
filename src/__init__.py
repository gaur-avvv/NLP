"""
Biomedical Relationship Extraction System
Extracts relationships between genes, proteins, diseases, drugs, and mutations
"""

__version__ = "1.0.0"

# Import modules with error handling for missing dependencies
__all__ = [
    "BioRelationshipExtractor",
    "RelationExtractor",
    "KnowledgeGraphBuilder",
    "RelationshipExplainer",
]

def __getattr__(name):
    """Lazy import to handle missing dependencies gracefully"""
    if name == "BioRelationshipExtractor":
        from .pipeline import BioRelationshipExtractor
        return BioRelationshipExtractor
    elif name == "RelationExtractor":
        from .relation_extraction import RelationExtractor
        return RelationExtractor
    elif name == "KnowledgeGraphBuilder":
        from .knowledge_graph import KnowledgeGraphBuilder
        return KnowledgeGraphBuilder
    elif name == "RelationshipExplainer":
        from .explainer import RelationshipExplainer
        return RelationshipExplainer
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

"""
Biomedical Relationship Extraction System

A comprehensive NLP system for extracting relationships between genes, proteins,
diseases, and drugs from biomedical research papers.
"""

__version__ = "1.0.0"
__author__ = "Biomedical NLP Team"

from . import ner_model
from . import relation_extraction
from . import knowledge_graph
from . import explainer
from . import data_utils

__all__ = [
    "ner_model",
    "relation_extraction",
    "knowledge_graph",
    "explainer",
    "data_utils",
]

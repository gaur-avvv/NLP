"""
Complete Biomedical Relationship Extraction Pipeline
Integrates NER, relation extraction, knowledge graph, and explanation
"""

import torch
from typing import Dict, List, Optional
from .ner_model import NERModel
from .relation_extraction import RelationExtractor
from .knowledge_graph import KnowledgeGraphBuilder
from .explainer import RelationshipExplainer


class BioRelationshipExtractor:
    """
    End-to-end pipeline for extracting biomedical relationships
    """
    
    def __init__(
        self,
        ner_model_path: str = "./ner_biobert_final",
        re_model_path: Optional[str] = None
    ):
        """
        Initialize the complete extraction pipeline
        
        Args:
            ner_model_path: Path to fine-tuned NER model
            re_model_path: Path to fine-tuned RE model (optional, uses rules if None)
        """
        print("Initializing Biomedical Relationship Extractor...")
        
        # Load NER model
        print(f"Loading NER model from {ner_model_path}...")
        self.ner_model = NERModel(ner_model_path)
        
        # Load or initialize RE model
        if re_model_path:
            print(f"Loading RE model from {re_model_path}...")
            self.re_model = RelationExtractor(re_model_path)
        else:
            print("Using rule-based relation extraction...")
            self.re_model = RelationExtractor(None)
        
        # Initialize knowledge graph builder and explainer
        self.kg_builder = KnowledgeGraphBuilder()
        self.explainer = RelationshipExplainer()
        
        print("Initialization complete!")
    
    def extract_from_text(self, text: str) -> Dict:
        """
        Complete extraction pipeline:
        1. Extract entities using NER
        2. Generate entity pairs
        3. Classify relationships
        4. Build knowledge graph
        5. Generate explanations
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with entities, relationships, graph, and explanations
        """
        if not text or not text.strip():
            return {
                'entities': [],
                'relationships': [],
                'graph': {'nodes': [], 'edges': []},
                'explanations': [],
                'text': text
            }
        
        # Step 1: Extract entities using NER
        entities = self.ner_model.extract_entities(text)
        
        # Step 2: Extract relationships
        relationships = self.re_model.extract_relations(text, entities)
        
        # Step 3: Build knowledge graph
        graph_data = self.kg_builder.build_graph(entities, relationships)
        
        # Step 4: Generate explanations
        explanations = self.explainer.explain_relationships(text, relationships)
        
        return {
            'entities': entities,
            'relationships': relationships,
            'graph': graph_data,
            'explanations': explanations,
            'text': text
        }
    
    def extract_from_texts(self, texts: List[str]) -> List[Dict]:
        """
        Extract relationships from multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of results for each text
        """
        return [self.extract_from_text(text) for text in texts]
    
    def query_entity(self, entity_name: str, relation_type: Optional[str] = None) -> List:
        """
        Query relationships for a specific entity from the knowledge graph
        
        Args:
            entity_name: Name of entity to query
            relation_type: Optional filter for relation type
            
        Returns:
            List of relationships
        """
        return self.kg_builder.query_entity(entity_name, relation_type)
    
    def get_graph_statistics(self) -> Dict:
        """
        Get statistics about the current knowledge graph
        
        Returns:
            Dictionary with graph statistics
        """
        return self.kg_builder.get_statistics()
    
    def export_graph(self, filepath: str):
        """
        Export knowledge graph to JSON file
        
        Args:
            filepath: Output file path
        """
        self.kg_builder.export_to_json(filepath)
    
    def get_entity_summary(self, results: Dict) -> str:
        """
        Get a summary of entities found
        
        Args:
            results: Extraction results
            
        Returns:
            Summary string
        """
        entities = results.get('entities', [])
        if not entities:
            return "No entities found."
        
        # Count by type
        type_counts = {}
        for entity in entities:
            entity_type = entity['type']
            type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        
        summary = f"Found {len(entities)} entities:\n"
        for entity_type, count in sorted(type_counts.items()):
            summary += f"  - {entity_type}: {count}\n"
        
        return summary
    
    def get_relationship_summary(self, results: Dict) -> str:
        """
        Get a summary of relationships found
        
        Args:
            results: Extraction results
            
        Returns:
            Summary string
        """
        relationships = results.get('relationships', [])
        if not relationships:
            return "No relationships found."
        
        # Count by type
        type_counts = {}
        for rel in relationships:
            rel_type = rel['relation']
            type_counts[rel_type] = type_counts.get(rel_type, 0) + 1
        
        summary = f"Found {len(relationships)} relationships:\n"
        for rel_type, count in sorted(type_counts.items()):
            summary += f"  - {rel_type}: {count}\n"
        
        return summary

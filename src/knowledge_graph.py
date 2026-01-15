"""
Knowledge Graph Module

Build and query knowledge graphs from extracted entities and relationships.
"""

import json
from typing import List, Dict, Optional, Set, Tuple
import networkx as nx
from collections import defaultdict


class BioKnowledgeGraph:
    """Knowledge graph for biomedical entities and relationships"""
    
    def __init__(self):
        """Initialize empty knowledge graph"""
        self.graph = nx.DiGraph()
        self.entity_types = {}  # Map entity to its type
        self.relation_types = {}  # Map edge to relation type
        self.entity_metadata = {}  # Additional entity information
    
    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        metadata: Optional[Dict] = None
    ):
        """
        Add entity node to graph
        
        Args:
            entity_id: Unique identifier for entity
            entity_type: Type of entity (GENE, DISEASE, etc.)
            metadata: Additional entity information
        """
        self.graph.add_node(entity_id)
        self.entity_types[entity_id] = entity_type
        
        if metadata:
            self.entity_metadata[entity_id] = metadata
        
        # Set node attributes
        nx.set_node_attributes(self.graph, {entity_id: entity_type}, "type")
        if metadata:
            nx.set_node_attributes(self.graph, {entity_id: metadata}, "metadata")
    
    def add_relation(
        self,
        source: str,
        target: str,
        relation_type: str,
        confidence: float = 1.0,
        metadata: Optional[Dict] = None
    ):
        """
        Add relationship edge to graph
        
        Args:
            source: Source entity
            target: Target entity
            relation_type: Type of relationship
            confidence: Confidence score
            metadata: Additional relation information
        """
        # Ensure entities exist
        if source not in self.graph:
            self.add_entity(source, "UNKNOWN")
        if target not in self.graph:
            self.add_entity(target, "UNKNOWN")
        
        # Add edge
        self.graph.add_edge(source, target)
        
        # Store relation info
        edge_key = (source, target)
        self.relation_types[edge_key] = relation_type
        
        # Set edge attributes
        edge_attrs = {
            "relation": relation_type,
            "confidence": confidence
        }
        if metadata:
            edge_attrs["metadata"] = metadata
        
        nx.set_edge_attributes(self.graph, {edge_key: edge_attrs})
    
    def build_from_extractions(
        self,
        entities: List[Dict],
        relations: List[Dict]
    ):
        """
        Build knowledge graph from extracted entities and relations
        
        Args:
            entities: List of entity dicts with 'text', 'type'
            relations: List of relation dicts with 'e1', 'e2', 'relation', 'confidence'
        """
        # Add entities
        for ent in entities:
            entity_id = ent.get("text", "")
            entity_type = ent.get("type", "UNKNOWN")
            self.add_entity(entity_id, entity_type, ent)
        
        # Add relations
        for rel in relations:
            source = rel.get("e1", {}).get("text", "")
            target = rel.get("e2", {}).get("text", "")
            relation_type = rel.get("relation", "NO_RELATION")
            confidence = rel.get("confidence", 1.0)
            
            if source and target and relation_type != "NO_RELATION":
                self.add_relation(source, target, relation_type, confidence, rel)
    
    def get_entity_relations(self, entity: str) -> List[Dict]:
        """
        Get all relations for an entity
        
        Args:
            entity: Entity identifier
            
        Returns:
            List of relations involving this entity
        """
        relations = []
        
        # Outgoing edges
        for target in self.graph.successors(entity):
            edge_key = (entity, target)
            rel_type = self.relation_types.get(edge_key, "UNKNOWN")
            edge_data = self.graph.edges[edge_key]
            
            relations.append({
                "source": entity,
                "target": target,
                "relation": rel_type,
                "confidence": edge_data.get("confidence", 1.0),
                "direction": "outgoing"
            })
        
        # Incoming edges
        for source in self.graph.predecessors(entity):
            edge_key = (source, entity)
            rel_type = self.relation_types.get(edge_key, "UNKNOWN")
            edge_data = self.graph.edges[edge_key]
            
            relations.append({
                "source": source,
                "target": entity,
                "relation": rel_type,
                "confidence": edge_data.get("confidence", 1.0),
                "direction": "incoming"
            })
        
        return relations
    
    def find_path(
        self,
        source: str,
        target: str,
        max_length: int = 5
    ) -> Optional[List[str]]:
        """
        Find path between two entities
        
        Args:
            source: Source entity
            target: Target entity
            max_length: Maximum path length
            
        Returns:
            List of entities in path, or None if no path
        """
        try:
            path = nx.shortest_path(
                self.graph,
                source=source,
                target=target
            )
            if len(path) <= max_length + 1:
                return path
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass
        
        return None
    
    def get_connected_entities(
        self,
        entity: str,
        entity_type: Optional[str] = None,
        relation_type: Optional[str] = None
    ) -> List[str]:
        """
        Get entities connected to given entity
        
        Args:
            entity: Source entity
            entity_type: Filter by entity type
            relation_type: Filter by relation type
            
        Returns:
            List of connected entity IDs
        """
        connected = set()
        
        # Check outgoing edges
        for target in self.graph.successors(entity):
            edge_key = (entity, target)
            rel = self.relation_types.get(edge_key)
            target_type = self.entity_types.get(target)
            
            if relation_type and rel != relation_type:
                continue
            if entity_type and target_type != entity_type:
                continue
            
            connected.add(target)
        
        # Check incoming edges
        for source in self.graph.predecessors(entity):
            edge_key = (source, entity)
            rel = self.relation_types.get(edge_key)
            source_type = self.entity_types.get(source)
            
            if relation_type and rel != relation_type:
                continue
            if entity_type and source_type != entity_type:
                continue
            
            connected.add(source)
        
        return list(connected)
    
    def get_statistics(self) -> Dict:
        """
        Get graph statistics
        
        Returns:
            Dictionary with graph metrics
        """
        stats = {
            "num_entities": self.graph.number_of_nodes(),
            "num_relations": self.graph.number_of_edges(),
            "entity_types": {},
            "relation_types": {},
            "avg_degree": 0,
            "density": 0
        }
        
        # Count entity types
        for entity_type in self.entity_types.values():
            stats["entity_types"][entity_type] = \
                stats["entity_types"].get(entity_type, 0) + 1
        
        # Count relation types
        for relation_type in self.relation_types.values():
            stats["relation_types"][relation_type] = \
                stats["relation_types"].get(relation_type, 0) + 1
        
        # Calculate metrics
        if self.graph.number_of_nodes() > 0:
            degrees = [d for n, d in self.graph.degree()]
            stats["avg_degree"] = sum(degrees) / len(degrees)
            stats["density"] = nx.density(self.graph)
        
        return stats
    
    def export_to_json(self, filepath: str):
        """
        Export graph to JSON format
        
        Args:
            filepath: Output file path
        """
        # Prepare data
        data = {
            "nodes": [],
            "edges": [],
            "statistics": self.get_statistics()
        }
        
        # Add nodes
        for node in self.graph.nodes():
            node_data = {
                "id": node,
                "type": self.entity_types.get(node, "UNKNOWN"),
                "metadata": self.entity_metadata.get(node, {})
            }
            data["nodes"].append(node_data)
        
        # Add edges
        for source, target in self.graph.edges():
            edge_key = (source, target)
            edge_attrs = self.graph.edges[edge_key]
            edge_data = {
                "source": source,
                "target": target,
                "relation": self.relation_types.get(edge_key, "UNKNOWN"),
                "confidence": edge_attrs.get("confidence", 1.0)
            }
            data["edges"].append(edge_data)
        
        # Save to file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"✓ Exported graph to {filepath}")
    
    def query(self, entity_type: Optional[str] = None) -> List[str]:
        """
        Query entities by type
        
        Args:
            entity_type: Type to filter by
            
        Returns:
            List of matching entities
        """
        if entity_type is None:
            return list(self.graph.nodes())
        
        return [
            ent for ent, typ in self.entity_types.items()
            if typ == entity_type
        ]
    
    def visualize_subgraph(
        self,
        entity: str,
        depth: int = 1
    ) -> Dict:
        """
        Get subgraph around an entity for visualization
        
        Args:
            entity: Center entity
            depth: Neighborhood depth
            
        Returns:
            Dictionary with nodes and edges for visualization
        """
        # Get neighborhood
        subgraph_nodes = set([entity])
        current_level = set([entity])
        
        for _ in range(depth):
            next_level = set()
            for node in current_level:
                if node in self.graph:
                    next_level.update(self.graph.successors(node))
                    next_level.update(self.graph.predecessors(node))
            subgraph_nodes.update(next_level)
            current_level = next_level
        
        # Create subgraph
        subgraph = self.graph.subgraph(subgraph_nodes)
        
        # Format for visualization
        viz_data = {
            "nodes": [],
            "edges": []
        }
        
        for node in subgraph.nodes():
            viz_data["nodes"].append({
                "id": node,
                "type": self.entity_types.get(node, "UNKNOWN"),
                "label": node
            })
        
        for source, target in subgraph.edges():
            edge_key = (source, target)
            viz_data["edges"].append({
                "source": source,
                "target": target,
                "relation": self.relation_types.get(edge_key, "UNKNOWN")
            })
        
        return viz_data


if __name__ == "__main__":
    # Example usage
    kg = BioKnowledgeGraph()
    
    # Add sample data
    kg.add_entity("BRAF", "GENE")
    kg.add_entity("V600E", "MUT")
    kg.add_entity("melanoma", "DISEASE")
    
    kg.add_relation("BRAF", "V600E", "GENE-MUTATION", 0.95)
    kg.add_relation("V600E", "melanoma", "MUTATION-DISEASE", 0.90)
    
    print("Knowledge Graph Statistics:")
    print(json.dumps(kg.get_statistics(), indent=2))
    
    print("\nRelations for BRAF:")
    for rel in kg.get_entity_relations("BRAF"):
        print(f"  {rel['relation']}: {rel['source']} -> {rel['target']}")

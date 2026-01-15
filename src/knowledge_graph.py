"""
Knowledge Graph Construction Module
Builds and manages biomedical knowledge graphs
"""

import networkx as nx
import json
from typing import List, Dict, Optional


class KnowledgeGraphBuilder:
    """
    Build and manage knowledge graphs from extracted entities and relationships
    """
    
    def __init__(self):
        """Initialize the knowledge graph builder"""
        self.graph = nx.MultiDiGraph()
        
    def build_graph(self, entities: List[Dict], relationships: List[Dict]) -> Dict:
        """
        Build graph from extracted entities and relationships
        
        Args:
            entities: List of extracted entities
            relationships: List of extracted relationships
            
        Returns:
            Graph data for visualization
        """
        # Clear previous graph
        self.graph.clear()
        
        # Add nodes (entities)
        for entity in entities:
            self.graph.add_node(
                entity['text'],
                type=entity['type'],
                start=entity['start'],
                end=entity['end']
            )
        
        # Add edges (relationships)
        for rel in relationships:
            self.graph.add_edge(
                rel['entity1']['text'],
                rel['entity2']['text'],
                relation=rel['relation'],
                confidence=rel['confidence']
            )
        
        return self.export_for_visualization()
    
    def export_for_visualization(self) -> Dict:
        """
        Export graph data for web visualization
        
        Returns:
            Dictionary with nodes and edges for visualization
        """
        nodes = [
            {
                'id': node,
                'label': node,
                'type': self.graph.nodes[node].get('type', 'unknown'),
                'color': self.get_color_for_type(self.graph.nodes[node].get('type'))
            }
            for node in self.graph.nodes()
        ]
        
        edges = []
        for edge in self.graph.edges(data=True, keys=True):
            edges.append({
                'source': edge[0],
                'target': edge[1],
                'relation': edge[3].get('relation', 'unknown'),
                'confidence': edge[3].get('confidence', 0.0)
            })
        
        return {'nodes': nodes, 'edges': edges}
    
    def query_entity(self, entity_name: str, relation_type: Optional[str] = None) -> List:
        """
        Query all relationships for a specific entity
        
        Args:
            entity_name: Name of the entity to query
            relation_type: Optional filter for specific relation type
            
        Returns:
            List of edges connected to the entity
        """
        if entity_name not in self.graph:
            return []
        
        edges = list(self.graph.edges(entity_name, data=True))
        
        if relation_type:
            edges = [e for e in edges if e[2].get('relation') == relation_type]
        
        return edges
    
    def get_subgraph(self, entity_names: List[str]) -> nx.MultiDiGraph:
        """
        Extract a subgraph containing only specified entities
        
        Args:
            entity_names: List of entity names to include
            
        Returns:
            Subgraph containing only specified entities
        """
        return self.graph.subgraph(entity_names)
    
    def get_paths(self, source: str, target: str, max_length: int = 3) -> List:
        """
        Find paths between two entities
        
        Args:
            source: Source entity
            target: Target entity
            max_length: Maximum path length
            
        Returns:
            List of paths
        """
        try:
            # Convert to undirected for path finding
            undirected = self.graph.to_undirected()
            paths = []
            for path in nx.all_simple_paths(undirected, source, target, cutoff=max_length):
                paths.append(path)
            return paths
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
    
    def export_to_json(self, filepath: str):
        """
        Export graph to JSON file
        
        Args:
            filepath: Output file path
        """
        data = self.export_for_visualization()
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def get_statistics(self) -> Dict:
        """
        Get graph statistics
        
        Returns:
            Dictionary with graph statistics
        """
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'node_types': self._count_node_types(),
            'relation_types': self._count_relation_types()
        }
    
    def _count_node_types(self) -> Dict:
        """Count entities by type"""
        counts = {}
        for node in self.graph.nodes(data=True):
            entity_type = node[1].get('type', 'unknown')
            counts[entity_type] = counts.get(entity_type, 0) + 1
        return counts
    
    def _count_relation_types(self) -> Dict:
        """Count relationships by type"""
        counts = {}
        for edge in self.graph.edges(data=True):
            relation = edge[2].get('relation', 'unknown')
            counts[relation] = counts.get(relation, 0) + 1
        return counts
    
    @staticmethod
    def get_color_for_type(entity_type: str) -> str:
        """
        Map entity types to colors for visualization
        
        Args:
            entity_type: Type of entity
            
        Returns:
            Color hex code
        """
        color_map = {
            'GENE': '#FF6B6B',
            'MUT': '#4ECDC4',
            'DISEASE': '#FFE66D',
            'DRUG': '#95E1D3',
            'PROCESS': '#C7CEEA'
        }
        return color_map.get(entity_type, '#CCCCCC')

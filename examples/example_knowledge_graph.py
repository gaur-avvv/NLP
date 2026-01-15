"""
Example: Knowledge Graph Construction

Demonstrates building and querying knowledge graphs.
"""

from src.knowledge_graph import BioKnowledgeGraph
from src.pipeline import BioRelationshipExtractor
import json


def main():
    print("="*60)
    print("KNOWLEDGE GRAPH EXAMPLE")
    print("="*60)
    
    # Create knowledge graph manually
    print("\n1. Building Knowledge Graph Manually")
    print("-"*60)
    
    kg = BioKnowledgeGraph()
    
    # Add entities
    kg.add_entity("BRAF", "GENE")
    kg.add_entity("V600E", "MUT")
    kg.add_entity("melanoma", "DISEASE")
    kg.add_entity("vemurafenib", "DRUG")
    kg.add_entity("MAPK", "PROCESS")
    
    # Add relationships
    kg.add_relation("BRAF", "V600E", "GENE-MUTATION", 0.95)
    kg.add_relation("V600E", "melanoma", "MUTATION-DISEASE", 0.90)
    kg.add_relation("vemurafenib", "BRAF", "DRUG-GENE", 0.88)
    kg.add_relation("vemurafenib", "melanoma", "DRUG-DISEASE", 0.92)
    kg.add_relation("BRAF", "MAPK", "GENE-PROTEIN", 0.85)
    
    print("\nGraph Statistics:")
    stats = kg.get_statistics()
    print(json.dumps(stats, indent=2))
    
    # Query entities
    print("\n2. Querying the Knowledge Graph")
    print("-"*60)
    
    # Get all relations for BRAF
    print("\nRelations for BRAF:")
    braf_rels = kg.get_entity_relations("BRAF")
    for rel in braf_rels:
        print(f"  {rel['source']} → {rel['relation']} → {rel['target']} (conf: {rel['confidence']:.2f})")
    
    # Get connected entities
    print("\nEntities connected to melanoma:")
    connected = kg.get_connected_entities("melanoma")
    for ent in connected:
        print(f"  - {ent}")
    
    # Find path between entities
    print("\nPath from vemurafenib to melanoma:")
    path = kg.find_path("vemurafenib", "melanoma")
    if path:
        print(f"  {' → '.join(path)}")
    else:
        print("  No path found")
    
    # Query by entity type
    print("\nAll DRUG entities:")
    drugs = kg.query(entity_type="DRUG")
    for drug in drugs:
        print(f"  - {drug}")
    
    # Export graph
    print("\n3. Exporting Knowledge Graph")
    print("-"*60)
    
    output_file = "/tmp/knowledge_graph.json"
    kg.export_to_json(output_file)
    print(f"\nGraph exported to {output_file}")
    
    # Build graph from extraction
    print("\n4. Building Graph from Text Extraction")
    print("-"*60)
    
    pipeline = BioRelationshipExtractor(
        ner_model_path="./ner_biobert_final",
        re_model_path=None
    )
    
    text = """
    BRAF V600E mutation drives melanoma development through MAPK pathway activation.
    Vemurafenib inhibits mutant BRAF and is effective in melanoma treatment.
    """
    
    print(f"\nText: {text.strip()}")
    print("\nExtracting and building graph...")
    
    extracted_kg = pipeline.build_knowledge_graph(text, confidence_threshold=0.3)
    
    print("\nExtracted Graph Statistics:")
    extracted_stats = extracted_kg.get_statistics()
    print(json.dumps(extracted_stats, indent=2))
    
    # Get subgraph for visualization
    print("\n5. Creating Subgraph for Visualization")
    print("-"*60)
    
    if "BRAF" in kg.graph.nodes():
        subgraph_data = kg.visualize_subgraph("BRAF", depth=2)
        
        print(f"\nSubgraph around BRAF:")
        print(f"  Nodes: {len(subgraph_data['nodes'])}")
        print(f"  Edges: {len(subgraph_data['edges'])}")
        
        print("\n  Nodes:")
        for node in subgraph_data['nodes']:
            print(f"    - {node['id']} ({node['type']})")
        
        print("\n  Edges:")
        for edge in subgraph_data['edges']:
            print(f"    - {edge['source']} → {edge['relation']} → {edge['target']}")


if __name__ == "__main__":
    main()

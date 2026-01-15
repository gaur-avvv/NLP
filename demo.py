#!/usr/bin/env python3
"""
Demo script showing the extraction system with mock data
This demonstrates the system functionality without requiring the trained models
"""

import json
from src.knowledge_graph import KnowledgeGraphBuilder
from src.explainer import RelationshipExplainer


def create_mock_entities():
    """Create mock entities for demonstration"""
    return [
        {'text': 'BRAF', 'start': 4, 'end': 8, 'type': 'GENE'},
        {'text': 'V600E', 'start': 9, 'end': 14, 'type': 'MUT'},
        {'text': 'melanoma', 'start': 50, 'end': 58, 'type': 'DISEASE'},
        {'text': 'vemurafenib', 'start': 89, 'end': 100, 'type': 'DRUG'}
    ]


def create_mock_relationships():
    """Create mock relationships for demonstration"""
    entities = create_mock_entities()
    return [
        {
            'entity1': entities[0],  # BRAF
            'entity2': entities[1],  # V600E
            'relation': 'GENE-MUTATION',
            'confidence': 0.92
        },
        {
            'entity1': entities[1],  # V600E
            'entity2': entities[2],  # melanoma
            'relation': 'MUTATION-DISEASE',
            'confidence': 0.87
        },
        {
            'entity1': entities[3],  # vemurafenib
            'entity2': entities[2],  # melanoma
            'relation': 'DRUG-DISEASE',
            'confidence': 0.89
        }
    ]


def demo_knowledge_graph():
    """Demonstrate knowledge graph construction"""
    print("="*60)
    print("KNOWLEDGE GRAPH DEMO")
    print("="*60)
    
    # Create entities and relationships
    entities = create_mock_entities()
    relationships = create_mock_relationships()
    
    # Build knowledge graph
    kg_builder = KnowledgeGraphBuilder()
    graph_data = kg_builder.build_graph(entities, relationships)
    
    print("\nEntities (Nodes):")
    for node in graph_data['nodes']:
        print(f"  - {node['label']:15s} [{node['type']}]")
    
    print("\nRelationships (Edges):")
    for edge in graph_data['edges']:
        print(f"  {edge['source']:15s} --[{edge['relation']:20s}]-> {edge['target']:15s}")
        print(f"  Confidence: {edge['confidence']:.2%}")
    
    # Get statistics
    stats = kg_builder.get_statistics()
    print(f"\nGraph Statistics:")
    print(f"  Nodes: {stats['num_nodes']}")
    print(f"  Edges: {stats['num_edges']}")
    print(f"  Node types: {stats['node_types']}")
    print(f"  Relation types: {stats['relation_types']}")
    
    # Export to JSON
    output_file = "demo_graph.json"
    kg_builder.export_to_json(output_file)
    print(f"\nGraph exported to {output_file}")


def demo_explanations():
    """Demonstrate explanation generation"""
    print("\n" + "="*60)
    print("EXPLANATION DEMO")
    print("="*60)
    
    text = "The BRAF V600E mutation is frequently observed in melanoma patients and can be targeted by vemurafenib treatment."
    relationships = create_mock_relationships()
    
    # Generate explanations
    explainer = RelationshipExplainer()
    explanations = explainer.explain_relationships(text, relationships)
    
    print(f"\nOriginal text:\n{text}\n")
    
    print("Generated Explanations:")
    for i, exp in enumerate(explanations, 1):
        print(f"\n{i}. {exp['explanation']}")
        print(f"   Confidence: {exp['confidence']:.2%}")
        print(f"   Supporting context: ...{exp['supporting_text']}...")
    
    # Generate summary
    summary = explainer.generate_summary(explanations)
    print("\n" + "-"*60)
    print("SUMMARY:")
    print("-"*60)
    print(summary)


def demo_complete_results():
    """Show complete extraction results format"""
    print("\n" + "="*60)
    print("COMPLETE RESULTS FORMAT")
    print("="*60)
    
    text = "The BRAF V600E mutation is frequently observed in melanoma patients and can be targeted by vemurafenib treatment."
    entities = create_mock_entities()
    relationships = create_mock_relationships()
    
    # Build graph
    kg_builder = KnowledgeGraphBuilder()
    graph_data = kg_builder.build_graph(entities, relationships)
    
    # Generate explanations
    explainer = RelationshipExplainer()
    explanations = explainer.explain_relationships(text, relationships)
    
    # Complete results
    results = {
        'text': text,
        'entities': entities,
        'relationships': relationships,
        'graph': graph_data,
        'explanations': explanations
    }
    
    # Save to file
    output_file = "demo_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nComplete results saved to {output_file}")
    print("\nResult structure includes:")
    print("  - text: Original input text")
    print("  - entities: List of extracted entities")
    print("  - relationships: List of extracted relationships")
    print("  - graph: Knowledge graph data for visualization")
    print("  - explanations: Natural language explanations")


def main():
    """Run all demos"""
    print("\n🧬 BIOMEDICAL RELATIONSHIP EXTRACTION DEMO")
    print("="*60)
    print("This demo shows the system functionality with mock data")
    print("="*60 + "\n")
    
    demo_knowledge_graph()
    demo_explanations()
    demo_complete_results()
    
    print("\n" + "="*60)
    print("DEMO COMPLETE!")
    print("="*60)
    print("\nTo use the real system:")
    print("1. Train or load the NER model in ./ner_biobert_final")
    print("2. Run: python app.py (for web interface)")
    print("3. Or: python inference.py --text 'Your text here'")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

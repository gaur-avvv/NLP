"""
Data Preparation Utilities
Tools for preparing datasets for NER and relation extraction
"""

import json
from typing import List, Dict, Optional
from pathlib import Path


def prepare_relation_dataset(jsonl_path: str, output_path: str) -> List[Dict]:
    """
    Convert mixed_mutations_re_500.jsonl to relation extraction format
    
    Args:
        jsonl_path: Path to input JSONL file
        output_path: Path to output JSON file
        
    Returns:
        List of processed data items
    """
    data = []
    
    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    # Process and prepare for RE training
                    processed = {
                        'text': item.get('sentence', ''),
                        'entity1': item.get('e1', {}),
                        'entity2': item.get('e2', {}),
                        'relation': item.get('relation', 'NO_RELATION')
                    }
                    data.append(processed)
        
        # Save processed data
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"Processed {len(data)} examples")
        return data
    
    except FileNotFoundError:
        print(f"File not found: {jsonl_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        return []


def load_config(config_path: str = "config/labels.json") -> Dict:
    """
    Load configuration from JSON file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Config file not found: {config_path}")
        return {}


def save_results(results: Dict, output_path: str):
    """
    Save extraction results to JSON file
    
    Args:
        results: Results dictionary
        output_path: Output file path
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {output_path}")


def load_sample_texts(sample_dir: str = "examples/sample_texts") -> List[str]:
    """
    Load sample texts from directory
    
    Args:
        sample_dir: Directory containing sample text files
        
    Returns:
        List of sample texts
    """
    samples = []
    sample_path = Path(sample_dir)
    
    if sample_path.exists():
        for file in sample_path.glob("*.txt"):
            with open(file, 'r', encoding='utf-8') as f:
                samples.append(f.read().strip())
    
    return samples


def create_entity_dict(text: str, start: int, end: int, entity_type: str) -> Dict:
    """
    Create an entity dictionary
    
    Args:
        text: Entity text
        start: Start position
        end: End position
        entity_type: Type of entity
        
    Returns:
        Entity dictionary
    """
    return {
        'text': text,
        'start': start,
        'end': end,
        'type': entity_type
    }


def format_results_for_display(results: Dict) -> str:
    """
    Format results for console display
    
    Args:
        results: Extraction results
        
    Returns:
        Formatted string
    """
    output = []
    output.append("=" * 80)
    output.append("BIOMEDICAL RELATIONSHIP EXTRACTION RESULTS")
    output.append("=" * 80)
    output.append("")
    
    # Entities
    output.append("ENTITIES FOUND:")
    output.append("-" * 80)
    if results.get('entities'):
        for entity in results['entities']:
            output.append(f"  {entity['text']:20s} [{entity['type']}]")
    else:
        output.append("  No entities found")
    output.append("")
    
    # Relationships
    output.append("RELATIONSHIPS FOUND:")
    output.append("-" * 80)
    if results.get('relationships'):
        for rel in results['relationships']:
            output.append(f"  {rel['entity1']['text']:15s} --[{rel['relation']}]-> {rel['entity2']['text']:15s}")
            output.append(f"  Confidence: {rel['confidence']:.2%}")
            output.append("")
    else:
        output.append("  No relationships found")
    output.append("")
    
    # Statistics
    if results.get('graph'):
        output.append("GRAPH STATISTICS:")
        output.append("-" * 80)
        output.append(f"  Nodes: {len(results['graph'].get('nodes', []))}")
        output.append(f"  Edges: {len(results['graph'].get('edges', []))}")
        output.append("")
    
    output.append("=" * 80)
    
    return "\n".join(output)


def validate_entity(entity: Dict) -> bool:
    """
    Validate entity dictionary has required fields
    
    Args:
        entity: Entity dictionary to validate
        
    Returns:
        True if valid, False otherwise
    """
    required_fields = ['text', 'start', 'end', 'type']
    return all(field in entity for field in required_fields)


def merge_entities(entities: List[Dict]) -> List[Dict]:
    """
    Merge overlapping or adjacent entities of the same type
    
    Args:
        entities: List of entities
        
    Returns:
        Merged list of entities
    """
    if not entities:
        return []
    
    # Sort by start position
    sorted_entities = sorted(entities, key=lambda x: x['start'])
    merged = [sorted_entities[0]]
    
    for current in sorted_entities[1:]:
        last = merged[-1]
        
        # Check if entities overlap and are same type
        if (current['start'] <= last['end'] and 
            current['type'] == last['type']):
            # Merge entities
            merged[-1] = {
                'text': current['text'],
                'start': last['start'],
                'end': max(last['end'], current['end']),
                'type': last['type']
            }
        else:
            merged.append(current)
    
    return merged

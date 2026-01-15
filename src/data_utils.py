"""
Data Utilities

Tools for preparing and processing data for NER and relation extraction tasks.
"""

import json
import random
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pandas as pd


class DataProcessor:
    """Process and prepare data for relation extraction"""
    
    def __init__(self, relation_types: Optional[List[str]] = None):
        """
        Initialize data processor
        
        Args:
            relation_types: List of relation types to use
        """
        if relation_types is None:
            self.relation_types = [
                "GENE-MUTATION", "MUTATION-DISEASE", "GENE-DISEASE",
                "DRUG-DISEASE", "GENE-PROTEIN", "PROTEIN-DISEASE",
                "DRUG-GENE", "PROTEIN-PROTEIN", "NO_RELATION"
            ]
        else:
            self.relation_types = relation_types
        
        self.relation2id = {rel: i for i, rel in enumerate(self.relation_types)}
        self.id2relation = {i: rel for i, rel in enumerate(self.relation_types)}
    
    def load_jsonl(self, filepath: str) -> List[Dict]:
        """
        Load data from JSONL file
        
        Args:
            filepath: Path to JSONL file
            
        Returns:
            List of data samples
        """
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data
    
    def save_jsonl(self, data: List[Dict], filepath: str):
        """
        Save data to JSONL file
        
        Args:
            data: List of data samples
            filepath: Output file path
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
    
    def generate_entity_pairs(
        self,
        entities: List[Dict],
        max_distance: int = 100,
        valid_pairs: Optional[List[Tuple[str, str]]] = None
    ) -> List[Tuple[Dict, Dict]]:
        """
        Generate entity pairs for relation extraction
        
        Args:
            entities: List of entities with type and position
            max_distance: Maximum distance between entities (in characters)
            valid_pairs: List of valid entity type pairs
            
        Returns:
            List of entity pairs
        """
        if valid_pairs is None:
            # Default valid pairs
            valid_pairs = [
                ("GENE", "MUT"), ("MUT", "DISEASE"), ("GENE", "DISEASE"),
                ("DRUG", "DISEASE"), ("GENE", "PROCESS"), ("PROCESS", "DISEASE"),
                ("DRUG", "GENE"), ("PROCESS", "PROCESS")
            ]
        
        pairs = []
        for i, ent1 in enumerate(entities):
            for j, ent2 in enumerate(entities):
                if i >= j:  # Avoid duplicates and self-pairs
                    continue
                
                # Check distance
                distance = abs(ent1.get("start", 0) - ent2.get("start", 0))
                if distance > max_distance:
                    continue
                
                # Check if pair type is valid
                type1 = ent1.get("type", "").replace("B-", "").replace("I-", "")
                type2 = ent2.get("type", "").replace("B-", "").replace("I-", "")
                
                if (type1, type2) in valid_pairs or (type2, type1) in valid_pairs:
                    pairs.append((ent1, ent2))
        
        return pairs
    
    def create_re_training_data(
        self,
        text: str,
        entities: List[Dict],
        relations: List[Dict]
    ) -> List[Dict]:
        """
        Create training data for relation extraction
        
        Args:
            text: Source text
            entities: List of entities
            relations: List of known relations
            
        Returns:
            List of training samples
        """
        samples = []
        
        # Create relation map
        relation_map = {}
        for rel in relations:
            key = (rel["e1"]["text"], rel["e2"]["text"])
            relation_map[key] = rel["relation"]
        
        # Generate all entity pairs
        pairs = self.generate_entity_pairs(entities)
        
        for ent1, ent2 in pairs:
            # Check if relation exists
            key = (ent1["text"], ent2["text"])
            relation = relation_map.get(key, "NO_RELATION")
            
            sample = {
                "text": text,
                "e1": ent1,
                "e2": ent2,
                "relation": relation
            }
            samples.append(sample)
        
        return samples
    
    def add_negative_samples(
        self,
        samples: List[Dict],
        negative_ratio: float = 0.5
    ) -> List[Dict]:
        """
        Add negative samples (NO_RELATION) to balance dataset
        
        Args:
            samples: List of training samples
            negative_ratio: Ratio of negative samples to add
            
        Returns:
            Augmented samples list
        """
        positive_samples = [s for s in samples if s["relation"] != "NO_RELATION"]
        negative_samples = [s for s in samples if s["relation"] == "NO_RELATION"]
        
        num_negatives_needed = int(len(positive_samples) * negative_ratio)
        
        if len(negative_samples) > num_negatives_needed:
            negative_samples = random.sample(negative_samples, num_negatives_needed)
        
        return positive_samples + negative_samples
    
    def train_test_split(
        self,
        data: List[Dict],
        test_size: float = 0.2,
        random_seed: int = 42
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Split data into train and test sets
        
        Args:
            data: Full dataset
            test_size: Proportion for test set
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_data, test_data)
        """
        random.seed(random_seed)
        shuffled = data.copy()
        random.shuffle(shuffled)
        
        split_idx = int(len(shuffled) * (1 - test_size))
        return shuffled[:split_idx], shuffled[split_idx:]
    
    def convert_ner_to_re_format(self, ner_file: str, output_file: str):
        """
        Convert NER annotations to relation extraction format
        
        Args:
            ner_file: Path to NER data file
            output_file: Path to output RE data file
        """
        data = self.load_jsonl(ner_file)
        re_data = []
        
        for item in data:
            if "sentence" in item and "e1" in item and "e2" in item:
                # Extract entities from sentence
                entities = []
                
                # Add e1 and e2 as entities
                if "e1" in item:
                    entities.append({
                        "text": item["e1"],
                        "type": "MUT",  # Assuming e1 is mutation
                        "start": item["sentence"].find(item["e1"])
                    })
                
                if "e2" in item:
                    entities.append({
                        "text": item["e2"],
                        "type": "PROCESS",  # Assuming e2 is process
                        "start": item["sentence"].find(item["e2"])
                    })
                
                # Create relation sample
                if len(entities) >= 2:
                    re_sample = {
                        "text": item["sentence"],
                        "e1": entities[0],
                        "e2": entities[1],
                        "relation": item.get("relation", "NO_RELATION")
                    }
                    re_data.append(re_sample)
        
        self.save_jsonl(re_data, output_file)
        print(f"Converted {len(re_data)} samples to RE format")


def load_dataset_from_file(filepath: str, format_type: str = "jsonl") -> pd.DataFrame:
    """
    Load dataset from file
    
    Args:
        filepath: Path to data file
        format_type: File format (jsonl, csv, json)
        
    Returns:
        DataFrame with loaded data
    """
    if format_type == "jsonl":
        return pd.read_json(filepath, lines=True)
    elif format_type == "csv":
        return pd.read_csv(filepath)
    elif format_type == "json":
        return pd.read_json(filepath)
    else:
        raise ValueError(f"Unsupported format: {format_type}")


def prepare_relation_extraction_dataset(
    input_file: str,
    output_dir: str = "./data/processed",
    test_size: float = 0.2
) -> Tuple[str, str]:
    """
    Prepare and split dataset for relation extraction
    
    Args:
        input_file: Path to input data file
        output_dir: Directory for processed data
        test_size: Test set proportion
        
    Returns:
        Tuple of (train_file_path, test_file_path)
    """
    processor = DataProcessor()
    
    # Load data
    data = processor.load_jsonl(input_file)
    
    # Split data
    train_data, test_data = processor.train_test_split(data, test_size=test_size)
    
    # Save split data
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    train_file = Path(output_dir) / "train_re.jsonl"
    test_file = Path(output_dir) / "test_re.jsonl"
    
    processor.save_jsonl(train_data, str(train_file))
    processor.save_jsonl(test_data, str(test_file))
    
    print(f"✓ Created training set: {len(train_data)} samples -> {train_file}")
    print(f"✓ Created test set: {len(test_data)} samples -> {test_file}")
    
    return str(train_file), str(test_file)


if __name__ == "__main__":
    # Example usage
    processor = DataProcessor()
    
    # Example entities
    entities = [
        {"text": "BRAF", "type": "GENE", "start": 0},
        {"text": "V600E", "type": "MUT", "start": 5},
        {"text": "melanoma", "type": "DISEASE", "start": 30}
    ]
    
    pairs = processor.generate_entity_pairs(entities)
    print(f"Generated {len(pairs)} entity pairs")

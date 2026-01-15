"""
End-to-End Pipeline

Complete pipeline for extracting biomedical relationships from text.
"""

from typing import Dict, List, Optional
from .ner_model import BioNERModel
from .relation_extraction import RelationExtractor
from .knowledge_graph import BioKnowledgeGraph
from .explainer import RelationExplainer
from .data_utils import DataProcessor


class BioRelationshipExtractor:
    """Complete pipeline for biomedical relationship extraction"""
    
    def __init__(
        self,
        ner_model_path: str = "./ner_biobert_final",
        re_model_path: Optional[str] = None
    ):
        """
        Initialize the extraction pipeline
        
        Args:
            ner_model_path: Path to fine-tuned NER model
            re_model_path: Path to fine-tuned RE model (optional)
        """
        print("Initializing Bio Relationship Extractor...")
        
        # Load models
        self.ner_model = BioNERModel(ner_model_path)
        self.re_model = RelationExtractor(re_model_path)
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.explainer = RelationExplainer()
        
        print("✓ Pipeline initialized successfully")
    
    def extract_from_text(
        self,
        text: str,
        confidence_threshold: float = 0.5,
        max_distance: int = 100
    ) -> Dict:
        """
        Extract entities and relationships from text
        
        Args:
            text: Input text
            confidence_threshold: Minimum confidence for relations
            max_distance: Maximum distance between entity pairs
            
        Returns:
            Dictionary with extracted information
        """
        if not text.strip():
            return self._empty_result()
        
        # Step 1: Extract entities using NER
        print("Step 1: Extracting entities...")
        entities = self.ner_model.extract_entities(text)
        print(f"  Found {len(entities)} entities")
        
        # Step 2: Generate entity pairs
        print("Step 2: Generating entity pairs...")
        entity_pairs = self.data_processor.generate_entity_pairs(
            entities,
            max_distance=max_distance
        )
        print(f"  Generated {len(entity_pairs)} entity pairs")
        
        # Step 3: Classify relationships
        print("Step 3: Classifying relationships...")
        relations = self.re_model.extract_relations(
            text,
            entity_pairs,
            threshold=confidence_threshold
        )
        print(f"  Identified {len(relations)} relationships")
        
        # Step 4: Build knowledge graph
        print("Step 4: Building knowledge graph...")
        kg = BioKnowledgeGraph()
        kg.build_from_extractions(entities, relations)
        graph_data = {
            "nodes": [
                {"id": e["text"], "type": e["type"]}
                for e in entities
            ],
            "edges": [
                {
                    "source": r["e1"]["text"],
                    "target": r["e2"]["text"],
                    "relation": r["relation"],
                    "confidence": r["confidence"]
                }
                for r in relations
            ],
            "statistics": kg.get_statistics()
        }
        
        # Step 5: Generate explanations
        print("Step 5: Generating explanations...")
        explanations = self.explainer.explain_multiple_relations(relations, text)
        summary = self.explainer.generate_summary(entities, relations, text)
        
        print("✓ Extraction complete")
        
        return {
            "text": text,
            "entities": entities,
            "relationships": relations,
            "graph": graph_data,
            "explanations": explanations,
            "summary": summary,
            "metadata": {
                "num_entities": len(entities),
                "num_relationships": len(relations),
                "num_entity_pairs": len(entity_pairs)
            }
        }
    
    def extract_from_texts(
        self,
        texts: List[str],
        **kwargs
    ) -> List[Dict]:
        """
        Extract from multiple texts
        
        Args:
            texts: List of input texts
            **kwargs: Arguments for extract_from_text
            
        Returns:
            List of extraction results
        """
        results = []
        for i, text in enumerate(texts, 1):
            print(f"\nProcessing text {i}/{len(texts)}...")
            result = self.extract_from_text(text, **kwargs)
            results.append(result)
        return results
    
    def extract_entities_only(self, text: str) -> List[Dict]:
        """
        Extract only entities (NER)
        
        Args:
            text: Input text
            
        Returns:
            List of entities
        """
        return self.ner_model.extract_entities(text)
    
    def extract_relations_only(
        self,
        text: str,
        entities: List[Dict],
        **kwargs
    ) -> List[Dict]:
        """
        Extract only relations given entities
        
        Args:
            text: Input text
            entities: Pre-extracted entities
            **kwargs: Arguments for relation extraction
            
        Returns:
            List of relations
        """
        entity_pairs = self.data_processor.generate_entity_pairs(entities)
        return self.re_model.extract_relations(text, entity_pairs, **kwargs)
    
    def build_knowledge_graph(
        self,
        text: str,
        **kwargs
    ) -> BioKnowledgeGraph:
        """
        Build knowledge graph from text
        
        Args:
            text: Input text
            **kwargs: Arguments for extraction
            
        Returns:
            Knowledge graph object
        """
        result = self.extract_from_text(text, **kwargs)
        kg = BioKnowledgeGraph()
        kg.build_from_extractions(
            result["entities"],
            result["relationships"]
        )
        return kg
    
    def _empty_result(self) -> Dict:
        """Return empty result structure"""
        return {
            "text": "",
            "entities": [],
            "relationships": [],
            "graph": {
                "nodes": [],
                "edges": [],
                "statistics": {}
            },
            "explanations": [],
            "summary": "No text provided.",
            "metadata": {
                "num_entities": 0,
                "num_relationships": 0,
                "num_entity_pairs": 0
            }
        }


def create_pipeline(
    ner_model_path: str = "./ner_biobert_final",
    re_model_path: Optional[str] = None
) -> BioRelationshipExtractor:
    """
    Factory function to create extraction pipeline
    
    Args:
        ner_model_path: Path to NER model
        re_model_path: Path to RE model
        
    Returns:
        BioRelationshipExtractor instance
    """
    return BioRelationshipExtractor(ner_model_path, re_model_path)


if __name__ == "__main__":
    # Example usage
    pipeline = BioRelationshipExtractor()
    
    sample_text = (
        "BRAF V600E mutation is associated with melanoma. "
        "Vemurafenib is a drug that targets BRAF mutations and "
        "is used to treat melanoma patients."
    )
    
    print(f"Input: {sample_text}\n")
    
    result = pipeline.extract_from_text(sample_text)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    
    print("\nEntities:")
    for ent in result["entities"]:
        print(f"  - {ent['text']:20s} ({ent['type']})")
    
    print("\nRelationships:")
    for rel in result["relationships"]:
        e1 = rel["e1"]["text"]
        e2 = rel["e2"]["text"]
        rel_type = rel["relation"]
        conf = rel["confidence"]
        print(f"  - {e1} → {rel_type} → {e2} (conf: {conf:.2f})")
    
    print("\n" + result["summary"])

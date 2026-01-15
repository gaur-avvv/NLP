"""
Explainer Module

Provide interpretability and explanations for extracted relationships.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np


class RelationExplainer:
    """Generate explanations for relationship predictions"""
    
    def __init__(self):
        """Initialize explainer"""
        self.relation_descriptions = {
            "GENE-MUTATION": "The gene has or carries this mutation",
            "MUTATION-DISEASE": "The mutation is associated with or causes this disease",
            "GENE-DISEASE": "The gene is associated with or implicated in this disease",
            "DRUG-DISEASE": "The drug is used to treat or manage this disease",
            "GENE-PROTEIN": "The gene encodes or produces this protein",
            "PROTEIN-DISEASE": "The protein is involved in or related to this disease",
            "DRUG-GENE": "The drug targets or affects this gene",
            "PROTEIN-PROTEIN": "These proteins interact with each other",
            "NO_RELATION": "No clear relationship detected between these entities"
        }
    
    def explain_relation(
        self,
        relation: Dict,
        text: str
    ) -> Dict:
        """
        Generate explanation for a relation
        
        Args:
            relation: Relation dict with e1, e2, relation, confidence
            text: Source text
            
        Returns:
            Dictionary with explanation
        """
        e1 = relation.get("e1", {})
        e2 = relation.get("e2", {})
        rel_type = relation.get("relation", "NO_RELATION")
        confidence = relation.get("confidence", 0.0)
        
        # Get entity information
        e1_text = e1.get("text", "")
        e2_text = e2.get("text", "")
        e1_type = e1.get("type", "").replace("B-", "").replace("I-", "")
        e2_type = e2.get("type", "").replace("B-", "").replace("I-", "")
        
        # Generate natural language explanation
        description = self.relation_descriptions.get(
            rel_type,
            "Relationship detected between entities"
        )
        
        explanation = f"**{e1_text}** ({e1_type}) and **{e2_text}** ({e2_type}) have a **{rel_type}** relationship. "
        explanation += description
        
        # Add confidence information
        confidence_level = self._get_confidence_level(confidence)
        explanation += f"\n\nConfidence: {confidence:.2%} ({confidence_level})"
        
        # Extract supporting context
        supporting_text = self._extract_supporting_text(text, e1, e2)
        
        return {
            "explanation": explanation,
            "relation_type": rel_type,
            "confidence": confidence,
            "confidence_level": confidence_level,
            "supporting_text": supporting_text,
            "entities": {
                "entity1": {"text": e1_text, "type": e1_type},
                "entity2": {"text": e2_text, "type": e2_type}
            }
        }
    
    def _get_confidence_level(self, confidence: float) -> str:
        """
        Get qualitative confidence level
        
        Args:
            confidence: Confidence score
            
        Returns:
            Confidence level string
        """
        if confidence >= 0.9:
            return "Very High"
        elif confidence >= 0.75:
            return "High"
        elif confidence >= 0.5:
            return "Medium"
        elif confidence >= 0.3:
            return "Low"
        else:
            return "Very Low"
    
    def _extract_supporting_text(
        self,
        text: str,
        e1: Dict,
        e2: Dict,
        context_window: int = 50
    ) -> str:
        """
        Extract text surrounding entities as supporting evidence
        
        Args:
            text: Full text
            e1: First entity
            e2: Second entity
            context_window: Characters before/after to include
            
        Returns:
            Supporting text snippet
        """
        e1_start = e1.get("start", 0)
        e2_start = e2.get("start", 0)
        
        # Get span covering both entities with context
        start = max(0, min(e1_start, e2_start) - context_window)
        end = min(len(text), max(e1_start, e2_start) + context_window)
        
        snippet = text[start:end].strip()
        
        # Add ellipsis if truncated
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        
        return snippet
    
    def explain_multiple_relations(
        self,
        relations: List[Dict],
        text: str
    ) -> List[Dict]:
        """
        Generate explanations for multiple relations
        
        Args:
            relations: List of relations
            text: Source text
            
        Returns:
            List of explanations
        """
        return [
            self.explain_relation(rel, text)
            for rel in relations
        ]
    
    def generate_summary(
        self,
        entities: List[Dict],
        relations: List[Dict],
        text: str
    ) -> str:
        """
        Generate a summary of all extractions
        
        Args:
            entities: List of entities
            relations: List of relations
            text: Source text
            
        Returns:
            Summary text
        """
        summary_parts = []
        
        # Count entities by type
        entity_counts = {}
        for ent in entities:
            ent_type = ent.get("type", "UNKNOWN").replace("B-", "").replace("I-", "")
            entity_counts[ent_type] = entity_counts.get(ent_type, 0) + 1
        
        summary_parts.append("## Extraction Summary\n")
        summary_parts.append(f"**Text analyzed:** {len(text)} characters\n")
        summary_parts.append(f"**Entities found:** {len(entities)}\n")
        
        for ent_type, count in sorted(entity_counts.items()):
            summary_parts.append(f"  - {ent_type}: {count}")
        
        summary_parts.append(f"\n**Relations identified:** {len(relations)}\n")
        
        # Count relations by type
        relation_counts = {}
        for rel in relations:
            rel_type = rel.get("relation", "NO_RELATION")
            if rel_type != "NO_RELATION":
                relation_counts[rel_type] = relation_counts.get(rel_type, 0) + 1
        
        for rel_type, count in sorted(relation_counts.items()):
            summary_parts.append(f"  - {rel_type}: {count}")
        
        # Add key findings
        if relations:
            summary_parts.append("\n## Key Relationships\n")
            for i, rel in enumerate(relations[:5], 1):  # Top 5
                e1_text = rel.get("e1", {}).get("text", "")
                e2_text = rel.get("e2", {}).get("text", "")
                rel_type = rel.get("relation", "")
                confidence = rel.get("confidence", 0)
                
                summary_parts.append(
                    f"{i}. **{e1_text}** → {rel_type} → **{e2_text}** "
                    f"(confidence: {confidence:.1%})"
                )
        
        return "\n".join(summary_parts)
    
    def highlight_entities_in_text(
        self,
        text: str,
        entities: List[Dict]
    ) -> str:
        """
        Create HTML with highlighted entities
        
        Args:
            text: Source text
            entities: List of entities with positions
            
        Returns:
            HTML string with highlighted entities
        """
        # Sort entities by start position
        sorted_entities = sorted(entities, key=lambda e: e.get("start", 0))
        
        # Color map for entity types
        color_map = {
            "GENE": "#90EE90",      # Light green
            "MUT": "#FFB6C1",       # Light pink
            "DISEASE": "#FFD700",   # Gold
            "DRUG": "#87CEEB",      # Sky blue
            "PROCESS": "#DDA0DD"    # Plum
        }
        
        # Build highlighted text
        result = []
        last_pos = 0
        
        for ent in sorted_entities:
            start = ent.get("start", 0)
            end = ent.get("end", start)
            ent_type = ent.get("type", "").replace("B-", "").replace("I-", "")
            color = color_map.get(ent_type, "#D3D3D3")
            
            # Add text before entity
            if start > last_pos:
                result.append(text[last_pos:start])
            
            # Add highlighted entity
            entity_text = text[start:end]
            result.append(
                f'<span style="background-color: {color}; padding: 2px 4px; '
                f'border-radius: 3px; font-weight: bold;" '
                f'title="{ent_type}">{entity_text}</span>'
            )
            
            last_pos = end
        
        # Add remaining text
        if last_pos < len(text):
            result.append(text[last_pos:])
        
        return "".join(result)
    
    def get_attention_weights(
        self,
        model,
        tokenizer,
        text: str,
        e1: Dict,
        e2: Dict
    ) -> Optional[np.ndarray]:
        """
        Extract attention weights from model (if available)
        
        Args:
            model: Transformer model
            tokenizer: Model tokenizer
            text: Input text
            e1: First entity
            e2: Second entity
            
        Returns:
            Attention weights array or None
        """
        try:
            # This is a placeholder for attention extraction
            # Would need model-specific implementation
            # For now, return None
            return None
        except Exception as e:
            print(f"Could not extract attention weights: {e}")
            return None


def create_explainer() -> RelationExplainer:
    """
    Factory function to create explainer instance
    
    Returns:
        RelationExplainer instance
    """
    return RelationExplainer()


if __name__ == "__main__":
    # Example usage
    explainer = RelationExplainer()
    
    relation = {
        "e1": {"text": "BRAF", "type": "GENE", "start": 0},
        "e2": {"text": "V600E", "type": "MUT", "start": 5},
        "relation": "GENE-MUTATION",
        "confidence": 0.95
    }
    
    text = "BRAF V600E mutation is associated with melanoma."
    
    explanation = explainer.explain_relation(relation, text)
    print(explanation["explanation"])

"""
Relationship Explanation Module
Generates natural language explanations for extracted relationships
"""

from typing import List, Dict


class RelationshipExplainer:
    """
    Generate explanations for extracted biomedical relationships
    """
    
    def __init__(self):
        """Initialize the explainer"""
        self.templates = self._load_explanation_templates()
    
    def explain_relationships(self, text: str, relationships: List[Dict]) -> List[Dict]:
        """
        Generate explanations for extracted relationships
        
        Args:
            text: Original text
            relationships: List of extracted relationships
            
        Returns:
            List of explanations with supporting text
        """
        explanations = []
        
        for rel in relationships:
            explanation = {
                'relation': rel['relation'],
                'entity1': rel['entity1']['text'],
                'entity2': rel['entity2']['text'],
                'confidence': rel['confidence'],
                'supporting_text': self.extract_supporting_context(
                    text, 
                    rel['entity1'], 
                    rel['entity2']
                ),
                'explanation': self.generate_natural_language_explanation(rel)
            }
            explanations.append(explanation)
        
        return explanations
    
    def extract_supporting_context(self, text: str, entity1: Dict, entity2: Dict) -> str:
        """
        Extract the text span between and around entities
        
        Args:
            text: Original text
            entity1: First entity
            entity2: Second entity
            
        Returns:
            Context text containing both entities
        """
        start = min(entity1['start'], entity2['start'])
        end = max(entity1['end'], entity2['end'])
        
        # Add context window (50 characters on each side)
        context_start = max(0, start - 50)
        context_end = min(len(text), end + 50)
        
        return text[context_start:context_end].strip()
    
    def generate_natural_language_explanation(self, relationship: Dict) -> str:
        """
        Generate human-readable explanation
        
        Args:
            relationship: Relationship dictionary
            
        Returns:
            Natural language explanation
        """
        relation_type = relationship['relation']
        template = self.templates.get(relation_type, self.templates['DEFAULT'])
        
        explanation = template.format(
            e1=relationship['entity1']['text'],
            e2=relationship['entity2']['text'],
            confidence=relationship['confidence']
        )
        
        return explanation
    
    def _load_explanation_templates(self) -> Dict[str, str]:
        """
        Load natural language templates for each relation type
        
        Returns:
            Dictionary of templates
        """
        return {
            'GENE-MUTATION': "The gene {e1} contains or is associated with the mutation {e2}.",
            'MUTATION-DISEASE': "The mutation {e1} is associated with or causes {e2}.",
            'GENE-DISEASE': "The gene {e1} is associated with or linked to {e2}.",
            'DRUG-DISEASE': "The drug {e1} is used to treat or manage {e2}.",
            'GENE-PROTEIN': "The gene {e1} encodes or produces the protein {e2}.",
            'PROTEIN-DISEASE': "The protein {e1} is involved in or associated with {e2}.",
            'DRUG-GENE': "The drug {e1} targets or modulates the gene {e2}.",
            'PROTEIN-PROTEIN': "The protein {e1} interacts with the protein {e2}.",
            'NO_RELATION': "No clear relationship was found between {e1} and {e2}.",
            'DEFAULT': "{e1} is related to {e2}."
        }
    
    def generate_summary(self, explanations: List[Dict]) -> str:
        """
        Generate a summary of all relationships
        
        Args:
            explanations: List of relationship explanations
            
        Returns:
            Summary text
        """
        if not explanations:
            return "No relationships were found in the text."
        
        summary = f"Found {len(explanations)} relationships:\n\n"
        
        for i, exp in enumerate(explanations, 1):
            summary += f"{i}. {exp['explanation']}\n"
            summary += f"   Confidence: {exp['confidence']:.2%}\n"
            summary += f"   Context: ...{exp['supporting_text']}...\n\n"
        
        return summary
    
    def explain_entity_connections(self, entity_name: str, relationships: List[Dict]) -> str:
        """
        Explain all connections for a specific entity
        
        Args:
            entity_name: Name of the entity
            relationships: All relationships
            
        Returns:
            Explanation of entity's connections
        """
        # Filter relationships involving this entity
        related = [
            r for r in relationships 
            if r['entity1']['text'] == entity_name or r['entity2']['text'] == entity_name
        ]
        
        if not related:
            return f"No relationships found for {entity_name}."
        
        explanation = f"{entity_name} is connected to:\n\n"
        
        for rel in related:
            if rel['entity1']['text'] == entity_name:
                other = rel['entity2']['text']
                relation = rel['relation']
            else:
                other = rel['entity1']['text']
                relation = rel['relation']
            
            explanation += f"- {other} ({relation})\n"
        
        return explanation

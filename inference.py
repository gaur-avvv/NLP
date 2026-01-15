"""
Inference Script

Command-line interface for extracting biomedical relationships from text.
"""

import argparse
import json
from pathlib import Path
from src.pipeline import BioRelationshipExtractor


def format_output(result, output_format="text"):
    """
    Format extraction result
    
    Args:
        result: Extraction result dictionary
        output_format: Output format (text, json, summary)
        
    Returns:
        Formatted string
    """
    if output_format == "json":
        return json.dumps(result, indent=2)
    
    elif output_format == "summary":
        return result.get("summary", "")
    
    else:  # text format
        lines = []
        lines.append("="*60)
        lines.append("BIOMEDICAL RELATIONSHIP EXTRACTION")
        lines.append("="*60)
        
        lines.append(f"\nInput text: {result['text'][:200]}...")
        
        lines.append(f"\n\nENTITIES ({result['metadata']['num_entities']}):")
        lines.append("-"*60)
        for ent in result['entities']:
            lines.append(f"  • {ent['text']:20s} | Type: {ent['type']:10s} | Score: {ent['score']:.3f}")
        
        lines.append(f"\n\nRELATIONSHIPS ({result['metadata']['num_relationships']}):")
        lines.append("-"*60)
        for rel in result['relationships']:
            e1 = rel['e1']['text']
            e2 = rel['e2']['text']
            rel_type = rel['relation']
            conf = rel['confidence']
            lines.append(f"  • {e1:15s} → {rel_type:20s} → {e2:15s} (conf: {conf:.2f})")
        
        lines.append("\n" + "="*60)
        
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Extract biomedical relationships from text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract from text
  python inference.py --text "BRAF V600E mutation is associated with melanoma"
  
  # Extract from file
  python inference.py --file research_paper.txt
  
  # Save results to JSON
  python inference.py --text "..." --output results.json --format json
  
  # Use custom models
  python inference.py --text "..." --ner_model ./custom_ner --re_model ./custom_re
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Input text for extraction"
    )
    input_group.add_argument(
        "--file",
        type=str,
        help="Input file containing text"
    )
    
    # Model options
    parser.add_argument(
        "--ner_model",
        type=str,
        default="./ner_biobert_final",
        help="Path to NER model (default: ./ner_biobert_final)"
    )
    parser.add_argument(
        "--re_model",
        type=str,
        default=None,
        help="Path to RE model (optional)"
    )
    
    # Output options
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path (default: print to stdout)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["text", "json", "summary"],
        default="text",
        help="Output format (default: text)"
    )
    
    # Extraction parameters
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Confidence threshold for relations (default: 0.5)"
    )
    parser.add_argument(
        "--max_distance",
        type=int,
        default=100,
        help="Maximum distance between entities (default: 100)"
    )
    
    args = parser.parse_args()
    
    # Get input text
    if args.text:
        input_text = args.text
    else:
        with open(args.file, 'r', encoding='utf-8') as f:
            input_text = f.read()
    
    # Initialize pipeline
    print("Loading models...")
    pipeline = BioRelationshipExtractor(
        ner_model_path=args.ner_model,
        re_model_path=args.re_model
    )
    
    # Extract
    print("\nExtracting relationships...\n")
    result = pipeline.extract_from_text(
        input_text,
        confidence_threshold=args.confidence,
        max_distance=args.max_distance
    )
    
    # Format output
    output = format_output(result, args.format)
    
    # Save or print
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output)
        print(f"\n✓ Results saved to {args.output}")
    else:
        print("\n" + output)


if __name__ == "__main__":
    main()

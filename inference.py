#!/usr/bin/env python3
"""
Command-line interface for biomedical relationship extraction
"""

import argparse
import json
from src.pipeline import BioRelationshipExtractor
from src.data_utils import save_results, format_results_for_display


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description='Extract biomedical relationships from text',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract from text
  python inference.py --text "The BRAF V600E mutation causes melanoma."
  
  # Extract from file
  python inference.py --file input.txt --output results.json
  
  # Specify custom model paths
  python inference.py --text "TP53 mutations..." --ner-model ./models/ner --re-model ./models/re
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--text', type=str, help='Input text')
    input_group.add_argument('--file', type=str, help='Input file path')
    
    # Output options
    parser.add_argument('--output', type=str, default='results.json', help='Output file (default: results.json)')
    parser.add_argument('--pretty', action='store_true', help='Print formatted output to console')
    
    # Model options
    parser.add_argument('--ner-model', type=str, default='./ner_biobert_final', 
                       help='Path to NER model (default: ./ner_biobert_final)')
    parser.add_argument('--re-model', type=str, default=None,
                       help='Path to RE model (default: None, uses rules)')
    
    args = parser.parse_args()
    
    # Initialize extractor
    print("Initializing extractor...")
    extractor = BioRelationshipExtractor(
        ner_model_path=args.ner_model,
        re_model_path=args.re_model
    )
    
    # Get input text
    if args.text:
        text = args.text
    elif args.file:
        print(f"Reading from {args.file}...")
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()
    
    # Extract relationships
    print("Extracting relationships...")
    results = extractor.extract_from_text(text)
    
    # Save results
    save_results(results, args.output)
    
    # Print formatted output if requested
    if args.pretty:
        print("\n" + format_results_for_display(results))
    
    # Print summary
    print("\n" + extractor.get_entity_summary(results))
    print(extractor.get_relationship_summary(results))
    
    print(f"\nComplete results saved to {args.output}")


if __name__ == "__main__":
    main()

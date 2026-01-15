"""
Validation Script

Verify that all required files and components are in place.
"""

import os
import sys
from pathlib import Path


def check_file_exists(filepath, description):
    """Check if a file exists"""
    if Path(filepath).exists():
        print(f"✓ {description}")
        return True
    else:
        print(f"✗ {description} - NOT FOUND: {filepath}")
        return False


def check_directory_exists(dirpath, description):
    """Check if a directory exists"""
    if Path(dirpath).is_dir():
        print(f"✓ {description}")
        return True
    else:
        print(f"✗ {description} - NOT FOUND: {dirpath}")
        return False


def main():
    """Run validation checks"""
    print("="*60)
    print("BIOMEDICAL RELATIONSHIP EXTRACTOR - VALIDATION")
    print("="*60)
    
    all_checks = []
    
    # Check directories
    print("\n1. Checking Directory Structure...")
    print("-"*60)
    all_checks.append(check_directory_exists("src", "Source code directory"))
    all_checks.append(check_directory_exists("config", "Configuration directory"))
    all_checks.append(check_directory_exists("examples", "Examples directory"))
    all_checks.append(check_directory_exists("tests", "Tests directory"))
    all_checks.append(check_directory_exists("data", "Data directory"))
    all_checks.append(check_directory_exists("models", "Models directory"))
    
    # Check core modules
    print("\n2. Checking Core Modules...")
    print("-"*60)
    all_checks.append(check_file_exists("src/__init__.py", "Module initializer"))
    all_checks.append(check_file_exists("src/ner_model.py", "NER model wrapper"))
    all_checks.append(check_file_exists("src/relation_extraction.py", "Relation extraction model"))
    all_checks.append(check_file_exists("src/pipeline.py", "End-to-end pipeline"))
    all_checks.append(check_file_exists("src/knowledge_graph.py", "Knowledge graph module"))
    all_checks.append(check_file_exists("src/explainer.py", "Explainer module"))
    all_checks.append(check_file_exists("src/data_utils.py", "Data utilities"))
    
    # Check configuration files
    print("\n3. Checking Configuration Files...")
    print("-"*60)
    all_checks.append(check_file_exists("config/labels.json", "Label definitions"))
    all_checks.append(check_file_exists("config/ner_config.yaml", "NER configuration"))
    all_checks.append(check_file_exists("config/re_config.yaml", "RE configuration"))
    
    # Check scripts
    print("\n4. Checking Scripts...")
    print("-"*60)
    all_checks.append(check_file_exists("train_relation_extraction.py", "Training script"))
    all_checks.append(check_file_exists("inference.py", "Inference CLI"))
    all_checks.append(check_file_exists("evaluate.py", "Evaluation script"))
    all_checks.append(check_file_exists("app.py", "Gradio demo app"))
    
    # Check examples
    print("\n5. Checking Examples...")
    print("-"*60)
    all_checks.append(check_file_exists("examples/example_ner.py", "NER example"))
    all_checks.append(check_file_exists("examples/example_re.py", "RE example"))
    all_checks.append(check_file_exists("examples/example_pipeline.py", "Pipeline example"))
    all_checks.append(check_file_exists("examples/example_knowledge_graph.py", "KG example"))
    all_checks.append(check_file_exists("examples/sample_texts/cancer_research.txt", "Cancer sample"))
    all_checks.append(check_file_exists("examples/sample_texts/covid_research.txt", "COVID sample"))
    all_checks.append(check_file_exists("examples/sample_texts/genetics_paper.txt", "Genetics sample"))
    
    # Check tests
    print("\n6. Checking Tests...")
    print("-"*60)
    all_checks.append(check_file_exists("tests/test_ner.py", "NER tests"))
    all_checks.append(check_file_exists("tests/test_relation_extraction.py", "RE tests"))
    all_checks.append(check_file_exists("tests/test_pipeline.py", "Pipeline tests"))
    
    # Check documentation
    print("\n7. Checking Documentation...")
    print("-"*60)
    all_checks.append(check_file_exists("README.md", "README documentation"))
    all_checks.append(check_file_exists("requirements.txt", "Requirements file"))
    all_checks.append(check_file_exists(".gitignore", "Gitignore file"))
    
    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    passed = sum(all_checks)
    total = len(all_checks)
    
    print(f"\nPassed: {passed}/{total} checks")
    
    if passed == total:
        print("\n✓ All validation checks passed!")
        print("\nNext steps:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Train NER model: Run Untitled10.ipynb")
        print("  3. Launch demo: python app.py")
        print("  4. Or run examples: python examples/example_pipeline.py")
        return 0
    else:
        print(f"\n✗ {total - passed} checks failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

# Contributing to Genetic-Protein-Disease Relationship Extractor

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## 🤝 How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/gaur-avvv/NLP/issues)
2. Create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - Your environment (OS, Python version, etc.)

### Suggesting Features

1. Check existing feature requests
2. Create a new issue describing:
   - The feature and its benefits
   - Use cases
   - Possible implementation approach

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes
4. Add tests if applicable
5. Update documentation
6. Commit with clear messages
7. Push and create a pull request

## 🏗️ Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/NLP.git
cd NLP

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest black flake8 mypy
```

## 📝 Code Style

### Python Style Guide

- Follow [PEP 8](https://pep8.org/)
- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use type hints where possible

### Formatting

```bash
# Format code with black
black src/ tests/ examples/

# Check linting
flake8 src/ tests/ examples/

# Type checking
mypy src/
```

### Naming Conventions

- Classes: `PascalCase` (e.g., `RelationExtractor`)
- Functions/variables: `snake_case` (e.g., `extract_entities`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_LENGTH`)
- Private methods: `_leading_underscore` (e.g., `_process_internal`)

## 🧪 Testing

### Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_pipeline.py

# Run with coverage
python -m pytest --cov=src tests/
```

### Writing Tests

- Place tests in `tests/` directory
- Name test files: `test_<module>.py`
- Name test functions: `test_<functionality>()`
- Use descriptive assertions
- Test edge cases

Example:
```python
def test_entity_extraction():
    """Test that entities are correctly extracted"""
    extractor = NERModel()
    text = "BRAF V600E mutation"
    entities = extractor.extract_entities(text)
    
    assert len(entities) > 0
    assert any(e['type'] == 'GENE' for e in entities)
```

## 📚 Documentation

### Code Documentation

- Add docstrings to all public functions/classes
- Use Google-style docstrings

```python
def extract_entities(self, text: str) -> List[Dict]:
    """
    Extract entities from text.
    
    Args:
        text: Input text to process
        
    Returns:
        List of entities with text, position, and type
        
    Raises:
        ValueError: If text is empty
    """
```

### Documentation Files

- Update README.md for user-facing changes
- Update ARCHITECTURE.md for structural changes
- Add examples for new features

## 🔍 Code Review Process

### What Reviewers Look For

1. **Correctness**: Does the code work as intended?
2. **Tests**: Are there adequate tests?
3. **Documentation**: Is it well documented?
4. **Style**: Does it follow project conventions?
5. **Performance**: Are there any bottlenecks?
6. **Security**: Are there any vulnerabilities?

### Review Guidelines

- Be respectful and constructive
- Ask questions if something is unclear
- Suggest improvements, not just point out problems
- Approve if changes are minor and non-blocking

## 🚀 Release Process

### Version Numbers

We follow [Semantic Versioning](https://semver.org/):
- MAJOR.MINOR.PATCH (e.g., 1.2.3)
- MAJOR: Breaking changes
- MINOR: New features (backward compatible)
- PATCH: Bug fixes

### Creating a Release

1. Update version in `src/__init__.py`
2. Update CHANGELOG.md
3. Create a tag: `git tag -a v1.2.3 -m "Release v1.2.3"`
4. Push tag: `git push origin v1.2.3`

## 🎯 Areas for Contribution

### High Priority

- [ ] Improve relation extraction accuracy
- [ ] Add more relation types
- [ ] Optimize for longer documents
- [ ] Add batch processing UI
- [ ] Improve visualization

### Good First Issues

- [ ] Add more example texts
- [ ] Improve error messages
- [ ] Add input validation
- [ ] Write more unit tests
- [ ] Fix typos in documentation

### Advanced Features

- [ ] Multi-language support
- [ ] REST API wrapper
- [ ] Database integration
- [ ] Model fine-tuning UI
- [ ] Export to different formats

## 📦 Module Guidelines

### Adding New Modules

1. Place in appropriate directory (`src/`, `examples/`, etc.)
2. Follow existing module structure
3. Add comprehensive docstrings
4. Include unit tests
5. Update imports in `src/__init__.py`
6. Document in README.md

### Module Structure

```python
"""
Module description
Brief explanation of what this module does
"""

# Imports
import standard_library
from third_party import module
from .local import helper

# Constants
CONSTANT_VALUE = 100

# Classes
class MyClass:
    """Class description"""
    
    def __init__(self):
        """Initialize the class"""
        pass
    
    def public_method(self):
        """Public method description"""
        pass
    
    def _private_method(self):
        """Private method description"""
        pass

# Functions
def helper_function(arg):
    """Helper function description"""
    pass
```

## 🐛 Debugging Tips

### Common Issues

1. **Import errors**: Check Python path and installed packages
2. **Model not found**: Verify model paths in config
3. **Out of memory**: Reduce batch size or text length
4. **Slow performance**: Profile code, check GPU usage

### Debugging Tools

```python
# Add logging
import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
logger.debug("Debug message")

# Use debugger
import pdb; pdb.set_trace()

# Profile code
import cProfile
cProfile.run('my_function()')
```

## 📧 Communication

- **GitHub Issues**: Bug reports, feature requests
- **Pull Requests**: Code contributions, discussions
- **Discussions**: General questions, ideas

## 🙏 Recognition

Contributors will be:
- Listed in AUTHORS.md
- Mentioned in release notes
- Credited in relevant documentation

## ⚖️ License

By contributing, you agree that your contributions will be licensed under the MIT License.

## 📖 Resources

- [Project README](README.md)
- [Architecture Documentation](ARCHITECTURE.md)
- [Quick Start Guide](QUICKSTART.md)
- [Python Style Guide](https://pep8.org/)
- [Git Best Practices](https://git-scm.com/book/en/v2)

---

Thank you for contributing to advancing biomedical NLP research! 🧬

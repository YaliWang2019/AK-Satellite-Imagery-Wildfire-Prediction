# Contributing to Alaska Wildfire Prediction

Thank you for your interest in contributing to the Alaska Wildfire Prediction project. This document provides guidelines and instructions for contributing.

## Getting Started

### Prerequisites
- Python 3.8 or higher
- Git for version control
- GDAL and geospatial libraries
- Basic understanding of satellite imagery and machine learning

### Development Environment Setup
Please refer to our [Setup & Environment Guide](docs/setup.md) for detailed instructions on setting up your development environment.

## How to Contribute

### 1. Fork and Clone
```bash
# Fork the repository on GitHub
# Clone your fork
git clone https://github.com/YOUR_USERNAME/AK-Satellite-Imagery-Wildfire-Prediction.git
cd AK-Satellite-Imagery-Wildfire-Prediction
```

### 2. Create a Branch
```bash
git checkout -b feature/your-feature-name
```

### 3. Make Changes
- Write clean, readable code
- Follow existing code style and conventions
- Add comments for complex logic
- Update documentation as needed

### 4. Test Your Changes
- Ensure your code runs without errors
- Test with sample data if applicable
- Verify geospatial operations produce expected results

### 5. Commit Your Changes
```bash
git add .
git commit -m "type: brief description of changes"
```

**Commit Message Format:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `refactor:` Code refactoring
- `test:` Adding tests
- `chore:` Maintenance tasks

### 6. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
```
Then create a Pull Request on GitHub with a clear description of your changes.

## Code Guidelines

### Python Style
- Follow PEP 8 style guide
- Use meaningful variable and function names
- Keep functions focused and modular
- Maximum line length: 100 characters

### Geospatial Data
- Always verify coordinate reference systems (CRS)
- Use Alaska Albers (EPSG:3338) as default projection
- Handle memory efficiently for large raster datasets
- Document data sources and preprocessing steps

### Documentation
- Update relevant documentation for any changes
- Include docstrings for functions and classes
- Provide examples for complex functionality

## Pull Request Process

1. Ensure your PR description clearly explains the changes
2. Reference any related issues
3. Wait for review from project mentors
4. Address review comments promptly
5. Once approved, your PR will be merged

## Areas for Contribution

### Documentation
- Improve setup guides
- Add tutorials and examples
- Document data sources and formats
- Create troubleshooting guides

### Data Pipeline
- Satellite image preprocessing
- SAR data analysis
- Weather data integration
- Feature engineering

### Model Development
- Implement baseline models
- Experiment with architectures
- Hyperparameter optimization
- Model evaluation metrics

### Visualization
- Create data exploration notebooks
- Build interactive maps
- Develop dashboard components

## Getting Help

- **GitHub Discussions**: Ask questions and share ideas
- **Issues**: Report bugs or request features
- **Mentors**: Contact Yali Wang (ywang35@alaska.edu) or Arghya Kusum Das (akdas@alaska.edu)

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the technical merits
- Help create a welcoming environment

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.

Thank you for contributing to wildfire prediction research!

# Contributing to Tiny-ML

Thank you for your interest in contributing to Tiny-ML! This document provides guidelines and instructions for contributing.

## Code of Conduct

Please be respectful and constructive in all interactions.

## How to Contribute

### Reporting Bugs

Before creating a bug report, check the issue list to ensure it hasn't been reported. When filing a bug report, include:

- **Title**: Clear and descriptive
- **Description**: Detailed explanation of the bug
- **Steps to reproduce**: Specific steps to reproduce the behavior
- **Expected behavior**: What you expected to happen
- **Actual behavior**: What actually happened
- **Screenshots/logs**: If applicable
- **Environment**: OS, Node/Python versions, etc.

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When suggesting an enhancement:

- **Title**: Clear and concise summary
- **Description**: Detailed description of the enhancement
- **Use case**: Explain why this would be useful
- **Alternatives**: Describe alternatives you've considered

### Pull Requests

1. **Fork the repository** and create your feature branch from `master`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following the code style guidelines

3. **Write or update tests** as needed

4. **Test your changes locally**
   ```bash
   npm run type-check
   npm run build:frontend
   npm run build:backend
   ```

5. **Commit your changes** with clear commit messages
   ```bash
   git commit -m 'Add feature: description of changes'
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Create a Pull Request** with:
   - Clear title and description
   - Reference to related issues
   - List of changes made
   - Any breaking changes

## Development Setup

See the README.md for detailed setup instructions.

## Code Style Guidelines

### TypeScript/JavaScript
- Use TypeScript for type safety
- Follow the existing code style
- Use camelCase for variables and functions
- Use PascalCase for classes and components
- Add comments for complex logic
- Maximum line length: 100 characters

### Python
- Follow PEP 8 style guide
- Use type hints where applicable
- Write docstrings for functions and classes
- Run formatters: `black`, `flake8`

### Git Commits
- Use present tense ("Add feature" not "Added feature")
- Use imperative mood ("Move file to..." not "Moves file to...")
- Limit the first line to 72 characters
- Reference issues when applicable: "Fixes #123"

## Testing

- Write tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage

## Documentation

- Update README.md if you change functionality
- Add comments to complex code sections
- Update type definitions in shared-types if needed

## Review Process

1. Code review by maintainers
2. Automated checks (linting, type checking, tests)
3. Discussion and iterations if needed
4. Merge once approved

## Questions?

Feel free to open an issue or start a discussion on GitHub.

---

Thank you for contributing to Tiny-ML! 🎉

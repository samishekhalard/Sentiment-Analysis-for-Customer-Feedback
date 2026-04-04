# Contributing

Contributions are welcome! Here's how to get started.

## Setup

```bash
git clone https://github.com/samishekhalard/Sentiment-Analysis-for-Customer-Feedback.git
cd Sentiment-Analysis-for-Customer-Feedback
make install
make generate-data
make test
```

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make changes and add tests
3. Run `make lint` and `make test`
4. Commit and push
5. Open a pull request

## Code Style

- **Python**: Black formatter (line length 120), flake8 linter
- **Type hints**: Use for all function signatures
- **Tests**: pytest, aim for >80% coverage
- **Commits**: Conventional commits (`feat:`, `fix:`, `docs:`)

## Project Structure

- `src/` — Core library code (preprocessing, features, models, pipeline, monitoring)
- `api/` — FastAPI REST API
- `dashboard/` — Streamlit web dashboard
- `tests/` — pytest test suite
- `scripts/` — Utility scripts (data generation)

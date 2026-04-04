# Changelog

## [1.0.0] - 2026-04-04

### Added
- Complete ML pipeline: preprocess, train, evaluate, report
- FastAPI REST API with 7 endpoints (analyze, batch, insights, drift, model info, health)
- Interactive Streamlit dashboard (4 pages)
- MLflow experiment tracking integration
- Data drift monitoring with chi-squared and JS divergence tests
- SHAP model explainability
- Synthetic data generator (10,000 realistic reviews across 5 categories)
- TF-IDF + multi-model comparison (Logistic Regression, Random Forest, XGBoost, SVM)
- Auto-generated HTML business report with KPIs and charts
- Docker + docker-compose for full-stack deployment
- CI/CD with GitHub Actions (Python 3.10/3.11 matrix)
- 25+ comprehensive tests (preprocessing, features, models, API, monitoring)
- Professional project structure with modular source code

### Changed
- Restructured from 3 Jupyter notebooks to production-grade platform
- Replaced VADER-only analysis with multi-model ML pipeline
- Added business context and revenue impact analysis

# Changelog

## [2.0.0] - 2026-04-04

### Added
- Realistic synthetic data with sarcasm, mixed signals, and cross-vocabulary reviews
- Rate limiting with slowapi (100/min analyze, 10/min batch)
- Postman collection with 7 pre-configured requests and automated tests
- Real-world test fixtures (positive, negative, neutral, sarcastic examples)
- Drift monitoring endpoint tests
- Professional dark-theme documentation site (docs/index.html)

### Changed
- Model accuracy now realistic 85-92% (was 100% due to perfectly separable templates)
- API version bumped to 2.0.0
- All endpoints now use slowapi decorator-based rate limiting
- Expanded test suite from 40 to 44 tests
- Updated README with realistic model metrics

### Fixed
- Overfitting red flag: added 15% ambiguous reviews to prevent perfect TF-IDF separation
- Rate limiting now uses proper slowapi instead of custom middleware

## [1.0.0] - 2026-04-04

### Added
- Complete ML pipeline: preprocess, train, evaluate, report
- FastAPI REST API (7 endpoints)
- Streamlit dashboard (4 pages)
- MLflow experiment tracking
- 40 tests with CI/CD
- Docker + docker-compose
- Data drift monitoring
- SHAP explainability
- Synthetic data generator (10,000 reviews across 5 categories)
- TF-IDF + multi-model comparison (Logistic Regression, Random Forest, XGBoost, SVM)
- Auto-generated HTML business report with KPIs and charts

### Changed
- Restructured from 3 Jupyter notebooks to production-grade platform

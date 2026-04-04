.PHONY: install generate-data pipeline test test-cov lint format api dashboard mlflow-ui run-all report clean

install:
	pip install -r requirements.txt -r requirements-dev.txt
	python -m spacy download en_core_web_sm

generate-data:
	python scripts/generate_data.py

pipeline:
	python pipeline.py --run-all

test:
	PYTHONPATH=. pytest tests/ -v --tb=short

test-cov:
	PYTHONPATH=. pytest tests/ --cov=src --cov-report=html --cov-report=term

lint:
	flake8 src/ api/ tests/ --max-line-length=120 --ignore=E501,W503,E203,E402
	black src/ api/ tests/ --check --line-length=120

format:
	black src/ api/ tests/ --line-length=120
	isort src/ api/ tests/

api:
	PYTHONPATH=. uvicorn api.main:app --reload --port 8000

dashboard:
	PYTHONPATH=. streamlit run dashboard/app.py

mlflow-ui:
	mlflow ui --port 5000

run-all:
	docker-compose up --build

report:
	open reports/sentiment_report.html

clean:
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov .coverage coverage.xml .pytest_cache

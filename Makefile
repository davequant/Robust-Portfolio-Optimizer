# One-command entry points. `make all` sets everything up and reproduces the study.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: all setup data study report app notebook web test lint clean

all: setup data study               ## setup + download + full study + report

$(BIN)/rpo:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev,app]"

setup: $(BIN)/rpo                   ## create .venv and install the package

data: setup                         ## download prices (Yahoo), T-bill (FRED), VIX (CBOE), sibling forecasts (GitHub)
	$(BIN)/rpo download

study: setup                        ## stock-book race + four profiles + attribution (about 5 min on 4 cores) -> reports/
	$(BIN)/rpo study

report: setup                       ## rebuild reports/RESULTS.md from saved outputs
	$(BIN)/rpo report

app: setup                          ## Streamlit app at http://localhost:8501
	$(BIN)/rpo app

notebook: setup                     ## re-run the research notebook in place
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace notebooks/research_walkthrough.ipynb

web: setup                          ## static results page -> web/build/index.html at http://localhost:8000
	$(BIN)/python scripts/build_results_page.py web/build/index.html
	cd web/build && ../../$(BIN)/python -m http.server 8000

test: setup                         ## offline unit tests, including look-ahead tests
	$(BIN)/pytest

lint: setup
	$(BIN)/ruff check src tests scripts views streamlit_app.py

clean:
	rm -rf $(VENV) web/build

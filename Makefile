# Makefile for Python project

# Variables
PYTHON := python3
PIP := $(PYTHON) -m pip
MAIN := main.py
VENV := .venv

# Default target
.DEFAULT_GOAL := run

# Create virtual environment
$(VENV)/bin/activate: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

# Run the project
run: $(VENV)/bin/activate
	$(VENV)/bin/python $(MAIN)

calib: $(VENV)/bin/activate
	$(VENV)/bin/python -m core.calibration

# Install dependencies
install:
	$(PIP) install -r requirements.txt

# Run tests (pytest)
test:
	$(VENV)/bin/pytest tests/

# Linting (flake8)
lint:
	$(VENV)/bin/flake8 main.py core/

# Remove caches and venv
clean:
	rm -rf __pycache__ .pytest_cache $(VENV)
	find . -type d -name "__pycache__" -exec rm -r {} +


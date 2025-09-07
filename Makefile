# -----------------------------------------------------------------------------
# Makefile for Environment Setup, Running Scripts, and Cleaning Up
#
# This Makefile provides targets for creating a conda environment, installing
# system dependencies, running various Python scripts, and cleaning build files
# and caches.
# -----------------------------------------------------------------------------

.PHONY: help create_env run clean help

.DEFAULT_GOAL := help

# -----------------------------------------------------------------------------
# Variables
# -----------------------------------------------------------------------------
VENV_DIR       := ./wsc_simulation_2025_env
REQUIREMENTS   := requirements.txt
PYTHON         := python -u

# -----------------------------------------------------------------------------
# Target: create_env
# Creates a conda environment with Python 3.9 and installs dependencies.
# -----------------------------------------------------------------------------
create_env:
	@echo "Creating conda environment in $(VENV_DIR)..."
	conda create --prefix $(VENV_DIR) python=3.9 -y
	@echo "Activating environment and installing dependencies..."
	@bash -c "source $$(conda info --base)/etc/profile.d/conda.sh && conda activate $(VENV_DIR) && pip install --upgrade pip && pip install -r $(REQUIREMENTS) && echo 'Done.'"

# -----------------------------------------------------------------------------
# Target: run
# Runs the main script of the project.
# -----------------------------------------------------------------------------
run:
	@echo "Running the main script..."
	$(PYTHON) ./__init__.py 


# -----------------------------------------------------------------------------
# Target: clean
# Cleans generated files and caches.
# -----------------------------------------------------------------------------
clean:
	@echo "Cleaning build files and caches..."
	rm -rf $(VENV_DIR) ./.pytest_cache
	find . -type f -name '*.py[co]' -delete
	find . -type d -name __pycache__ -delete
	@echo "Clean complete."

# -----------------------------------------------------------------------------
# Target: help
# Displays this help message.
# -----------------------------------------------------------------------------
help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'
# PDI Analysis Makefile

.PHONY: help install data pairs train score leaderboards clean

help:
	@echo "PDI Analysis Commands:"
	@echo "  install     - Install dependencies"
	@echo "  data        - Download and clean Statcast data"
	@echo "  pairs       - Build pitch pairs"
	@echo "  train       - Train contrastive model"
	@echo "  score       - Calculate PDI scores"
	@echo "  leaderboards- Generate leaderboards and visualizations"
	@echo "  clean       - Clean temporary files"

install:
	pip install -r requirements.txt

data:
	python -m src.cli data --seasons 2024

pairs:
	python -m src.cli pairs --season 2024

train:
	python -m src.cli train-contrastive --season 2024

score:
	python -m src.cli score-pdi --season 2024

leaderboards:
	python -m src.cli leaderboards --season 2024

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

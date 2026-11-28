# Usage: make all RAW=/path/to/evwatts.public
RAW ?= data/evwatts.public
PY  := PYTHONPATH=src python

.PHONY: install panel train explain analysis temporal readme all test lint smoke

install:            ## install runtime + dev dependencies
	pip install -r requirements-dev.txt

panel:              ## raw CSVs -> outputs/panel.parquet
	$(PY) -m evplug.build_panel $(RAW) outputs

train: panel        ## fit all models (~15 min on a laptop CPU)
	$(PY) -m evplug.train outputs | tee outputs/train_log.txt

smoke: panel        ## 2-minute end-to-end check
	$(PY) -m evplug.train outputs --fast

explain:            ## SHAP + figures
	$(PY) -m evplug.explain outputs figures

analysis:           ## calibration, segments, fleet-level forecast
	$(PY) -m evplug.analysis outputs figures

temporal:           ## train pre-2023, test 2023 on unseen vehicles
	$(PY) -m evplug.temporal outputs

readme:             ## regenerate README numbers from outputs
	$(PY) -m evplug.make_readme outputs README.md

all: train explain analysis temporal readme

test:
	pytest

lint:
	ruff check src tests

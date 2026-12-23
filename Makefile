PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 1

.PHONY: setup data profile check features baselines estimate smoke run report

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

# 2.7 GB download; the dump is rebuilt daily, so numbers move a little with the date
data:
	python3 -I src/download.py
	$(PY) src/prepare.py

profile:
	$(PY) src/profile.py

check:
	$(PY) src/check_task.py

# TabPFN-Rel's feature matrices for both schemas, and the hand-built table (no API calls)
features:
	$(PY) src/features_dfs.py --schema plain
	$(PY) src/features_dfs.py --schema unrolled
	$(PY) src/features_hand.py

baselines:
	OMP_NUM_THREADS=8 $(PY) src/baselines.py

estimate:
	$(PY) src/run.py --dry-run

smoke:
	$(PY) src/run.py --smoke

run:
	$(PY) src/run.py

report:
	$(PY) src/report.py

PY ?= .venv/bin/python
export OMP_NUM_THREADS ?= 1
# the three tasks, and the same three tested a year earlier
EARLIER = lapse@2024-12-14 adoption@2024-12-14 growth@2024-12-14
TASKS = lapse adoption growth $(EARLIER)

.PHONY: setup data profile check features baselines gnn estimate smoke run forecast report

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

# 2.7 GB download; the dump is rebuilt daily, so numbers move a little with the date
data:
	python3 -I src/download.py
	$(PY) src/prepare.py

profile:
	$(PY) src/profile_data.py

check:
	$(PY) src/check_task.py

# TabPFN-Rel's feature matrices for both schemas, and the hand-built table (no API calls)
features:
	$(PY) src/features_dfs.py $(TASKS) --schema plain
	$(PY) src/features_dfs.py $(TASKS) --schema unrolled
	$(PY) src/features_hand.py $(TASKS)

baselines:
	OMP_NUM_THREADS=8 $(PY) src/baselines.py $(TASKS)

# GraphSAGE needs its own environment: PyTorch Geometric's sampler is built per torch version
gnn:
	uv venv -p 3.12 .venv-gnn
	uv pip install -p .venv-gnn -r requirements-gnn.txt -f https://data.pyg.org/whl/torch-2.15.0+cpu.html
	for t in lapse adoption growth; do OMP_NUM_THREADS=6 .venv-gnn/bin/python src/gnn.py $$t; done

estimate:
	$(PY) src/run.py --dry-run

smoke:
	$(PY) src/run.py --smoke

run:
	$(PY) src/run.py

forecast:
	$(PY) src/forecast.py

report:
	$(PY) src/report.py

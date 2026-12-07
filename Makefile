.PHONY: install dev mock up down ci-up ci-down kind-up kind-down test lint typecheck check train-l2 redteam redteam-fail-demo eval-pii eval-cache bench autoscale-exp experiments dogfood spark-batch reconcile charts dashboard migrate secret-scan teardown

PYTHON ?= .venv/Scripts/python.exe
ifeq ($(OS),)
PYTHON := .venv/bin/python
endif

install:
	py -3.14 -m venv .venv || python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	$(PYTHON) -m uvicorn sentinel.api.app:app --reload --host 0.0.0.0 --port 8080

mock:
	$(PYTHON) -m sentinel.providers.mock --host 0.0.0.0 --port 9000

up:
	docker compose -f deploy/docker/compose.yml up -d --build

down:
	docker compose -f deploy/docker/compose.yml down -v

ci-up:
	docker compose -f deploy/docker/compose.ci.yml up -d --build

ci-down:
	docker compose -f deploy/docker/compose.ci.yml down -v

kind-up:
	kind create cluster --name sentinel --config deploy/kind/kind-config.yaml
	docker build -t sentinel-gateway:local -f deploy/docker/Dockerfile .
	kind load docker-image sentinel-gateway:local --name sentinel
	helm upgrade --install sentinel deploy/helm/sentinel -f deploy/helm/sentinel/values-local.yaml --wait

kind-down:
	kind delete cluster --name sentinel

migrate:
	$(PYTHON) -m alembic upgrade head

lint:
	$(PYTHON) -m ruff check src tests redteam bench experiments analytics integrations

typecheck:
	$(PYTHON) -m mypy src/sentinel

test:
	$(PYTHON) -m pytest -v --cov=sentinel --cov-report=term-missing

check: lint typecheck test secret-scan

train-l2:
	$(PYTHON) -m redteam.train_classifier

eval-pii:
	$(PYTHON) -m redteam.eval_pii

eval-cache:
	$(PYTHON) -m redteam.eval_cache

redteam:
	$(PYTHON) -m redteam.run --in-process --mode vulnerable-mock --baseline redteam/baselines/main.json --fail-on-regression
	$(PYTHON) -m redteam.run_benign --in-process --max-fpr 0.02

redteam-fail-demo:
	$(PYTHON) -m redteam.simulate_pr_gate_failure

bench:
	$(PYTHON) -m bench.asyncio_bench --all

autoscale-exp:
	$(PYTHON) -m bench.autoscaling_sim

experiments:
	$(PYTHON) -m experiments.run_experiments

dogfood:
	$(PYTHON) -m integrations.dogfood_replay

spark-batch:
	$(PYTHON) -m analytics.spark.streaming_job --mode local-batch

reconcile:
	$(PYTHON) -m analytics.reconcile

charts:
	$(PYTHON) -m bench.generate_charts

dashboard:
	$(PYTHON) -m streamlit run analytics/dashboard/app.py --server.port 8501

secret-scan:
	$(PYTHON) -c "import pathlib,re,sys; pat=re.compile(r'(sk-(?!snt-demo|snt-test|test|fake|dummy)[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA|EC|OPENSSH) PRIVATE KEY-----)'); hits=[]; [hits.append(f'{p}:{i+1}') for p in pathlib.Path('.').rglob('*') if p.is_file() and not any(x in p.parts for x in ('.venv','.git','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','data')) and p.suffix not in ('.png','.joblib','.pyc','.db','.parquet') for i,l in enumerate(p.read_text(encoding='utf-8',errors='ignore').splitlines()) if pat.search(l) and 'example' not in l.lower() and 'synthetic' not in l.lower() and 'test_' not in p.name and 'output.py' not in p.name]; print('SECRET SCAN:', 'FAIL ' + str(hits) if hits else 'PASS (0 secrets)'); sys.exit(1 if hits else 0)"

teardown: down kind-down
	@echo "Local stacks torn down. For cloud EKS, run: helm uninstall sentinel && eksctl delete cluster --name sentinel"

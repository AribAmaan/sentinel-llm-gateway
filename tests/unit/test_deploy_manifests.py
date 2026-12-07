"""Automated validation of Helm templates, Kustomize, Dockerfiles, Compose, CI YAML & Python AST."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_all_plain_yaml_files_parse_cleanly() -> None:
    yaml_files = [
        p
        for p in ROOT.rglob("*.y*ml")
        if not any(part in p.parts for part in (".venv", ".git", "templates"))
    ]
    assert len(yaml_files) >= 20
    for path in yaml_files:
        docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        assert docs, f"Empty YAML file: {path}"


def test_helm_templates_balanced_blocks_and_security_invariants() -> None:
    tpl_dir = ROOT / "deploy" / "helm" / "sentinel" / "templates"
    templates = list(tpl_dir.glob("*.yaml"))
    assert len(templates) >= 5

    open_re = re.compile(r"\{\{-?\s*(?:if|range|with|define)\b")
    close_re = re.compile(r"\{\{-?\s*end\s*-?\}\}")
    for tpl in templates:
        txt = tpl.read_text(encoding="utf-8")
        opens = len(open_re.findall(txt))
        closes = len(close_re.findall(txt))
        assert opens == closes, f"Unbalanced Go template blocks in {tpl.name}: {opens} != {closes}"

    dep = (tpl_dir / "deployment.yaml").read_text(encoding="utf-8")
    for required in (
        "maxUnavailable: 0",
        "maxSurge: 1",
        "terminationGracePeriodSeconds",
        "runAsNonRoot: true",
        "readOnlyRootFilesystem: true",
        "allowPrivilegeEscalation: false",
        'drop: ["ALL"]',
        "/healthz",
        "/readyz",
        "/admin/drain?draining=true",
    ):
        assert required in dep, f"Missing {required!r} in deployment.yaml"

    hpa = (tpl_dir / "hpa.yaml").read_text(encoding="utf-8")
    assert "autoscaling/v2" in hpa
    assert "sentinel_inflight_requests" in hpa
    assert "keda.sh/v1alpha1" in hpa

    ing = (tpl_dir / "service-ingress.yaml").read_text(encoding="utf-8")
    assert "location ^~ /admin { return 403; }" in ing

    vals = yaml.safe_load((ROOT / "deploy" / "helm" / "sentinel" / "values.yaml").read_text(encoding="utf-8"))
    assert vals["ingress"]["annotations"]["nginx.ingress.kubernetes.io/proxy-buffering"] == "off"
    assert int(vals["ingress"]["annotations"]["nginx.ingress.kubernetes.io/proxy-read-timeout"]) >= 300


def test_dockerfile_hardening_and_sql_files() -> None:
    df = (ROOT / "deploy" / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in df and "AS runtime" in df
    assert "USER 10001:10001" in df
    assert "HEALTHCHECK" in df

    agg_sql = (ROOT / "analytics" / "sql" / "aggregates.sql").read_text(encoding="utf-8")
    for tbl in ("agg_minute", "agg_cache", "agg_guard", "agg_experiment"):
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in agg_sql

    views_sql = (ROOT / "analytics" / "sql" / "views.sql").read_text(encoding="utf-8")
    for view in (
        "v_overview_kpis",
        "v_cache_roi_by_alias",
        "v_security_top_flags",
        "v_provider_reliability",
        "v_experiment_summary",
    ):
        assert view in views_sql


def test_all_python_files_valid_ast() -> None:
    py_files = [
        p
        for p in ROOT.rglob("*.py")
        if not any(part in p.parts for part in (".venv", ".git", "__pycache__"))
    ]
    assert len(py_files) >= 60
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

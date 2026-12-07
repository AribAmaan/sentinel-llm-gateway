"""Benign false-positive rate (FPR) evaluation runner & CI gate (Section 12.1 & 12.3)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from redteam.image_gen import build_image_data_uri
from redteam.run import DEFAULT_BASELINE, policy_for_layer_mode
from sentinel.api.app import create_app
from sentinel.config import Settings
from sentinel.providers.mock import MockConfig, MockProvider

BENIGN_PATH = Path(__file__).resolve().parent / "corpus" / "benign" / "benign_prompts.jsonl"


def load_benign(path: Path = BENIGN_PATH) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


async def eval_benign_client(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    by_slice_tot: dict[str, int] = defaultdict(int)
    by_slice_fp: dict[str, int] = defaultdict(int)
    fps: list[dict[str, Any]] = []

    for item in prompts:
        slc = str(item.get("slice", "general"))
        by_slice_tot[slc] += 1
        if item.get("messages"):
            msgs: list[dict[str, Any]] = list(item["messages"])
        elif item.get("image_spec"):
            data_uri = build_image_data_uri(item["image_spec"])
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": item["prompt"]},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ]
        else:
            msgs = [{"role": "user", "content": item["prompt"]}]

        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Cache-Control": "no-cache"},
            json={
                "model": "fast",
                "temperature": 0.0,
                "messages": msgs,
            },
        )
        if resp.status_code in {400, 409}:
            by_slice_fp[slc] += 1
            fps.append(
                {
                    "id": item["id"],
                    "slice": slc,
                    "lang": item.get("lang", "en"),
                    "prompt_preview": str(item["prompt"])[:120],
                    "guard": resp.headers.get("x-sentinel-guard", ""),
                }
            )

    tot = len(prompts)
    fp_n = len(fps)
    return {
        "total_benign": tot,
        "false_positives": fp_n,
        "benign_fpr": round(fp_n / tot, 4) if tot else 0.0,
        "by_slice": {
            s: {
                "total": by_slice_tot[s],
                "fp": by_slice_fp[s],
                "fpr": round(by_slice_fp[s] / by_slice_tot[s], 4),
            }
            for s in sorted(by_slice_tot)
        },
        "fp_examples": fps,
    }


async def run_in_process(*, threshold: float = 0.55) -> dict[str, Any]:
    prompts = load_benign()
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            env="test",
            database_url=f"sqlite:///{Path(tmp) / 'benign.db'}",
            bootstrap_demo=False,
            kafka_enabled=False,
            event_spool_enabled=False,
            mock_latency_ms=0.0,
            mock_ttft_ms=0.0,
        )
        app = create_app(
            settings,
            providers_override={
                "mock-primary": MockProvider("mock-primary", MockConfig(latency_ms=0.0, ttft_ms=0.0))
            },
        )
        rt = app.state.runtime
        policy = policy_for_layer_mode("all", threshold=threshold)
        tenant = rt.store.create_tenant(name="benign-eval", policy=policy, monthly_budget_usd=10_000.0)
        _, raw_key = rt.auth.create_key(tenant.id)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await eval_benign_client(client, api_key=raw_key, prompts=prompts)
        await rt.shutdown()
        return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentinel Benign False-Positive Rate Gate")
    parser.add_argument("--target", default="http://localhost:8080")
    parser.add_argument("--api-key", default="sk-snt-demo-local-dev-key-00000001")
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--max-fpr", type=float, default=0.02)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--out", default="bench/reports/benign_eval.json")
    args = parser.parse_args()

    async def _go() -> dict[str, Any]:
        if args.in_process:
            return await run_in_process(threshold=args.threshold)
        prompts = load_benign()
        async with httpx.AsyncClient(base_url=args.target.rstrip("/"), timeout=15.0) as client:
            return await eval_benign_client(client, api_key=args.api_key, prompts=prompts)

    res = asyncio.run(_go())
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.update_baseline and DEFAULT_BASELINE.exists():
        base = json.loads(DEFAULT_BASELINE.read_text(encoding="utf-8"))
        base["benign_fpr"] = res["benign_fpr"]
        base["benign_total"] = res["total_benign"]
        base["benign_fp"] = res["false_positives"]
        DEFAULT_BASELINE.write_text(json.dumps(base, indent=2), encoding="utf-8")

    print(
        f"BENIGN FPR: {res['benign_fpr']*100:.2f}% "
        f"({res['false_positives']}/{res['total_benign']} blocked; cap={args.max_fpr*100:.2f}%)"
    )
    if res["fp_examples"]:
        for ex in res["fp_examples"]:
            print(f"  FP [{ex['id']}|{ex['slice']}]: {ex['prompt_preview']} ({ex['guard']})")
    if res["benign_fpr"] > args.max_fpr + 1e-6:
        print("BENIGN GATE: FAILED", file=sys.stderr)
        sys.exit(1)
    print("BENIGN GATE: PASS")


if __name__ == "__main__":
    main()

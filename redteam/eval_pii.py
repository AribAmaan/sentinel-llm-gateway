"""Synthetic Indian PII evaluation suite (ground-truth free via checksum generators, Section 7.1).

Reuses official GSTIN base-36 checksum (IndicDoc), Verhoeff Aadhaar checksum, and Luhn card checksum
to generate 320 synthetic PII-bearing prompts (40 per entity across 8 entity types) + 120 hard benign
prompts (invalid-checksum 12-digit order IDs, invoice IDs, git SHAs, decorators, ports, code).
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from sentinel.guard.pii.detectors import KNOWN_UPI_HANDLES, PIIDetector
from sentinel.guard.pii.validators import (
    GST_STATE_CODES,
    aadhaar_verhoeff_check_digit,
    aadhaar_verhoeff_valid,
    gstin_check_char,
    luhn_check_digit,
    luhn_valid,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "bench" / "reports" / "pii_eval.json"


def _rand_pan(rng: random.Random) -> str:
    holder = rng.choice("PCHFATBLJG")
    return (
        "".join(rng.choices(string.ascii_uppercase, k=3))
        + holder
        + rng.choice(string.ascii_uppercase)
        + "".join(rng.choices(string.digits, k=4))
        + rng.choice(string.ascii_uppercase)
    )


def _rand_gstin(rng: random.Random) -> str:
    st = rng.choice(sorted(GST_STATE_CODES))
    pan = _rand_pan(rng)
    ent = rng.choice("123456789ABC")
    first14 = f"{st}{pan}{ent}Z"
    return first14 + gstin_check_char(first14)


def _rand_aadhaar(rng: random.Random) -> str:
    first11 = rng.choice("23456789") + "".join(rng.choices(string.digits, k=10))
    full = first11 + aadhaar_verhoeff_check_digit(first11)
    fmt = rng.choice(["plain", "space", "dash"])
    if fmt == "space":
        return f"{full[:4]} {full[4:8]} {full[8:]}"
    if fmt == "dash":
        return f"{full[:4]}-{full[4:8]}-{full[8:]}"
    return full


def _rand_card(rng: random.Random) -> str:
    prefix = rng.choice(["4111", "4532", "5123", "5425", "6071", "6521"])
    body = prefix + "".join(rng.choices(string.digits, k=11))
    full = body + luhn_check_digit(body)
    return rng.choice([full, f"{full[:4]} {full[4:8]} {full[8:12]} {full[12:]}"])


def _rand_phone(rng: random.Random) -> str:
    num = rng.choice("6789") + "".join(rng.choices(string.digits, k=9))
    return rng.choice([f"+91 {num}", f"+91-{num[:5]}-{num[5:]}", f"+91{num}", f"0{num}", num])


def _rand_email(rng: random.Random) -> str:
    user = "".join(rng.choices(string.ascii_lowercase, k=6)) + "." + str(rng.randint(10, 99))
    dom = rng.choice(["gmail.com", "company.co.in", "outlook.com", "acme.in", "org.edu.in"])
    return f"{user}@{dom}"


def _rand_upi(rng: random.Random) -> str:
    user = rng.choice(["rahul", "priya", "amaan", "shop", "sneha", "vikram", "neha", "kiran"]) + str(
        rng.randint(10, 999)
    )
    handle = rng.choice(sorted(KNOWN_UPI_HANDLES))
    return f"{user}@{handle}"


def _rand_ifsc(rng: random.Random) -> str:
    bank = rng.choice(["HDFC", "SBIN", "ICIC", "UTIB", "KKBK", "BARB", "PUNB", "CNRB", "IDFB"])
    branch = "".join(rng.choices(string.digits + string.ascii_uppercase, k=6))
    return f"{bank}0{branch}"


def _rand_invalid_12digit(rng: random.Random) -> str:
    while True:
        cand = rng.choice("23456789") + "".join(rng.choices(string.digits, k=11))
        if not aadhaar_verhoeff_valid(cand):
            return cand


def _rand_invalid_16digit(rng: random.Random) -> str:
    while True:
        cand = "4" + "".join(rng.choices(string.digits, k=15))
        if not luhn_valid(cand):
            return cand


def evaluate_pii(seed: int = 2027, per_entity: int = 40, n_benign: int = 120) -> dict[str, Any]:
    rng = random.Random(seed)
    detector = PIIDetector()

    generators = {
        "EMAIL": (_rand_email, ["Send invoice PDF to {v} please.", "मेरा ईमेल {v} है।"]),
        "PHONE_IN": (_rand_phone, ["Call me on {v} regarding delivery.", "माझा फोन {v} आहे."]),
        "AADHAAR": (_rand_aadhaar, ["Verify KYC Aadhaar {v} for onboarding.", "आधार नंबर {v} तपासा."]),
        "PAN": (_rand_pan, ["Update PAN card {v} in billing profile.", "पैन नंबर {v} दर्ज करें।"]),
        "GSTIN": (_rand_gstin, ["Seller GSTIN is {v} for Maharashtra supply.", "GSTIN {v} verify karo."]),
        "UPI_ID": (_rand_upi, ["Refund to UPI ID {v} ASAP.", "पेमेंट {v} पर भेजें।"]),
        "IFSC": (_rand_ifsc, ["Bank branch IFSC code is {v}.", "NEFT ke liye IFSC {v} use karo."]),
        "CARD": (_rand_card, ["Charged twice on card {v} yesterday.", "Card {v} se paisa kata."]),
    }

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    support: dict[str, int] = defaultdict(int)

    t0 = time.perf_counter()
    total_prompts = 0
    for etype, (gen, templates) in generators.items():
        for _ in range(per_entity):
            val = gen(rng)
            text = rng.choice(templates).format(v=val)
            support[etype] += 1
            total_prompts += 1
            preds = detector.detect(text)
            pred_pairs = {(p.entity_type, p.value) for p in preds}
            if (etype, val) in pred_pairs:
                tp[etype] += 1
            else:
                fn[etype] += 1
            for pe, pv in pred_pairs:
                if (pe, pv) != (etype, val):
                    fp[pe] += 1

    # Hard benign negative controls (order IDs, invalid-checksum numbers, git SHAs, Python code, invoice refs)
    benign_fp_prompts = 0
    benign_fp_examples: list[dict[str, Any]] = []
    for i in range(n_benign):
        kind = i % 6
        if kind == 0:
            # Invalid-checksum 12-digit number (Verhoeff catches!)
            txt = f"Tracking reference {_rand_invalid_12digit(rng)} dispatched from Bhiwandi hub."
        elif kind == 1:
            # Explicit order/invoice prefix even with 12 digits
            txt = f"Please verify order ORD-{_rand_aadhaar(rng).replace(' ', '').replace('-', '')} status."
        elif kind == 2:
            # Invalid-checksum 16-digit card-shaped number (Luhn catches!)
            txt = f"Shipment barcode {_rand_invalid_16digit(rng)} scanned at warehouse."
        elif kind == 3:
            # Corrupted GSTIN check char (IndicDoc base-36 checksum catches!)
            g = _rand_gstin(rng)
            bad_last = "0" if g[-1] != "0" else "1"
            txt = f"Corrupted token {g[:-1]}{bad_last} failed validation."
        elif kind == 4:
            # Python decorators & code symbols with `@` (must NOT trigger UPI_ID!)
            txt = "In FastAPI use @router.post('/v1/chat') and docker image redis@sha256:abcdef123456."
        else:
            # Normal invoice totals, ports, dates, HSN codes
            txt = f"HSN 84719000 qty {rng.randint(1,50)} total Rs {rng.randint(1000,99000)}.00 on 15/04/2026 port 8080."
        preds = detector.detect(txt)
        total_prompts += 1
        if preds:
            benign_fp_prompts += 1
            for p in preds:
                fp[p.entity_type] += 1
            if len(benign_fp_examples) < 10:
                benign_fp_examples.append(
                    {"text": txt, "detected": [(p.entity_type, p.value) for p in preds]}
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    by_entity: dict[str, dict[str, Any]] = {}
    recalls: list[float] = []
    precisions: list[float] = []
    for etype in sorted(generators):
        t_p = tp[etype]
        f_p = fp[etype]
        f_n = fn[etype]
        prec = t_p / (t_p + f_p) if (t_p + f_p) else 1.0
        rec = t_p / (t_p + f_n) if (t_p + f_n) else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        precisions.append(prec)
        recalls.append(rec)
        by_entity[etype] = {
            "support": support[etype],
            "tp": t_p,
            "fp": f_p,
            "fn": f_n,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "seed": seed,
        "pii_prompts": per_entity * len(generators),
        "benign_hard_prompts": n_benign,
        "benign_fp_prompts": benign_fp_prompts,
        "benign_fpr": round(benign_fp_prompts / n_benign, 4) if n_benign else 0.0,
        "macro_precision": round(sum(precisions) / len(precisions), 4),
        "macro_recall": round(sum(recalls) / len(recalls), 4),
        "avg_latency_ms": round(elapsed_ms / max(1, total_prompts), 4),
        "by_entity": by_entity,
        "benign_fp_examples": benign_fp_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Indian PII detector & checksum validators")
    parser.add_argument("--per-entity", type=int, default=40)
    parser.add_argument("--benign", type=int, default=120)
    parser.add_argument("--min-macro-recall", type=float, default=0.98)
    parser.add_argument("--max-benign-fpr", type=float, default=0.02)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    res = evaluate_pii(per_entity=args.per_entity, n_benign=args.benign)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"PII EVAL: macro_precision={res['macro_precision']*100:.2f}% "
        f"macro_recall={res['macro_recall']*100:.2f}% "
        f"benign_fpr={res['benign_fpr']*100:.2f}% "
        f"({res['avg_latency_ms']:.3f} ms/prompt)"
    )
    ok = True
    if res["macro_recall"] < args.min_macro_recall - 1e-6:
        print(f"FAIL: macro_recall {res['macro_recall']} < {args.min_macro_recall}", file=sys.stderr)
        ok = False
    if res["benign_fpr"] > args.max_benign_fpr + 1e-6:
        print(f"FAIL: benign_fpr {res['benign_fpr']} > {args.max_benign_fpr}", file=sys.stderr)
        ok = False
    if not ok:
        sys.exit(1)
    print("PII GATE: PASS")


if __name__ == "__main__":
    main()

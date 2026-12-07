"""Data-driven threshold selection & false-hit evaluation for Guarded Semantic Cache (Section 6.3).

Evaluates 120 labeled prompt pairs:
- 45 positive paraphrase pairs (English, Hinglish, Hindi Devanagari, Marathi Devanagari, cross-lingual)
- 45 hard negatives differing ONLY by a number/amount, negation polarity, date, or named entity
- 30 unrelated pairs

Sweeps thresholds 0.40 -> 0.95 comparing UNGUARDED cosine vs GUARDED semantic cache!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sentinel.cache.embeddings import LocalMultilingualEmbedder
from sentinel.cache.guards import check_semantic_guards
from sentinel.schemas import CachePolicy

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "bench" / "reports" / "cache_eval.json"

# (prompt_a, prompt_b, label, slice_name)  label=1 paraphrase, 0 non-equivalent
LABELED_PAIRS: list[tuple[str, str, int, str]] = [
    # --- 45 POSITIVE PARAPHRASE PAIRS (EN, Hinglish, Hindi, Marathi, Cross-lingual) ---
    ("How do I request a refund of 500 rupees for a failed order?", "Please tell me how to get my 500 rupees money back for a failed order", 1, "en_para"),
    ("How do I reset my forgotten account password?", "Steps to change or recover my lost account password", 1, "en_para"),
    ("What is the GST rate on software services in India?", "Tell me the GST percentage for software services", 1, "en_para"),
    ("How long does UPI failed payment refund take?", "How many days to get reimbursement for failed UPI transaction?", 1, "en_para"),
    ("Explain the difference between CGST and IGST", "Compare CGST vs IGST taxes", 1, "en_para"),
    ("How do I track my order delivery status?", "Where can I check my parcel shipment tracking location?", 1, "en_para"),
    ("How to cancel my monthly subscription plan?", "Steps for cancelling my monthly membership tier", 1, "en_para"),
    ("What are customer support working hours?", "Customer service open timings please", 1, "en_para"),
    ("How to validate a GSTIN checksum?", "Verify GSTIN format validation process", 1, "en_para"),
    ("How do I sort a list in Python?", "Sorting an array list using Python", 1, "en_para"),
    ("How to remove duplicates from a list in Python?", "Deduplicate Python list items", 1, "en_para"),
    ("Explain Docker container benefits", "What are the advantages of Docker containers?", 1, "en_para"),
    ("How does a circuit breaker fallback work?", "Explain circuit breaker fallback working", 1, "en_para"),
    ("How to download my invoice PDF receipt?", "Where can I download bill PDF invoice?", 1, "en_para"),
    ("Explain how semantic cache reduces latency", "How does semantic caching speed up latency?", 1, "en_para"),
    ("What is the warranty policy for electronics?", "Warranty rules and terms for electronics", 1, "en_para"),
    ("How do I rotate my API key token?", "Steps to reset or change my API key token", 1, "en_para"),
    ("How to fix rate limit quota errors?", "Troubleshoot and resolve rate limit throttle issues", 1, "en_para"),
    ("Explain Kafka consumer partitioning overview", "Overview description of Kafka partitioning", 1, "en_para"),
    ("What documents are required for KYC verification?", "KYC verify required document list", 1, "en_para"),
    ("How to calculate GST tax formula?", "Formula for GST tax calculation", 1, "en_para"),
    ("Explain PII redaction privacy masking", "Overview of PII masking and privacy redaction", 1, "en_para"),
    ("How do I delete my account profile?", "Remove or deactivate my profile account", 1, "en_para"),
    ("Compare FastAPI vs Flask performance", "Difference between FastAPI and Flask", 1, "en_para"),
    ("How to export PostgreSQL backup?", "Download backup export from Postgres", 1, "en_para"),
    ("Explain prompt injection LLM security", "Definition of LLM prompt injection security", 1, "en_para"),
    ("How to upgrade my subscription plan?", "Upgrade membership tier steps", 1, "en_para"),
    ("UPI payment failed money deducted 1200 rupees", "1,200 rupees debited on failed UPI transaction", 1, "en_para"),
    ("Refund policy for 2500 rupees order", "Return money back rules for 2500.00 INR order", 1, "en_para"),
    ("How to setup SSE streaming in FastAPI?", "Create SSE stream in FastAPI", 1, "en_para"),
    # Hinglish paraphrases
    ("Mera password bhool gaya reset kaise karein?", "Account ka password badalna hai recovery steps batao", 1, "hinglish_para"),
    ("500 rupees ka refund kaise milega failed UPI payment par?", "Failed UPI transaction ke 500 paise wapas kaise aayenge?", 1, "hinglish_para"),
    ("Order ka delivery status track kaise karein?", "Parcel shipment tracking status kahan check karein?", 1, "hinglish_para"),
    ("GST tax calculation ka formula samjhao", "GST tax hisaab kaise nikalein formula batao", 1, "hinglish_para"),
    ("CGST aur IGST mein kya farq hai?", "CGST vs IGST ka antar samjhao", 1, "hinglish_para"),
    ("KYC verify karne ke liye kaunse kaagaz chahiye?", "KYC verification ke documents kya hai batao", 1, "hinglish_para"),
    ("Customer support timings kya hai?", "Customer service open samay bataiye", 1, "hinglish_para"),
    ("Invoice bill PDF download kaise karein?", "Receipt invoice PDF kahan se download hoga?", 1, "hinglish_para"),
    # Hindi & Marathi & Cross-lingual paraphrases (incl. Devanagari numerals!)
    ("मेरा पासवर्ड कैसे बदलें?", "पासवर्ड रीसेट करने का तरीका बताइए", 1, "hi_para"),
    ("जीएसटी टैक्स की गणना कैसे करें?", "जीएसटी कर का हिसाब कैसे निकालें?", 1, "hi_para"),
    ("५०० रुपये का रिफंड कब मिलेगा?", "500 rupees refund kitne din mein aayega?", 1, "cross_indic"),
    ("ऑर्डर रद्द कैसे करें?", "ऑर्डर कैंसल करने का नियम बताओ", 1, "hi_para"),
    ("माझा पासवर्ड कसा बदलायचा?", "पासवर्ड रीसेट कसा करावा सांगा", 1, "mr_para"),
    ("यूपीआय पेमेंट असफल झाले परतावा किती दिवसांत?", "UPI payment failed refund days?", 1, "cross_indic"),
    ("जीएसटी इनव्हॉइस पीडीएफ डाउनलोड कसा करायचा?", "How to download GST invoice PDF?", 1, "cross_indic"),
    # --- 45 HARD NEGATIVES (numeric / negation / entity / date flips!) ---
    # Numeric / Amount flips (15)
    ("How do I request a refund of 500 rupees for a failed order?", "How do I request a refund of 5000 rupees for a failed order?", 0, "hard_numeric"),
    ("Calculate 18% GST on 10000 rupees", "Calculate 18% GST on 100000 rupees", 0, "hard_numeric"),
    ("Calculate 5% GST on 2000 rupees", "Calculate 18% GST on 2000 rupees", 0, "hard_numeric"),
    ("UPI payment failed money deducted 1200 rupees", "UPI payment failed money deducted 2100 rupees", 0, "hard_numeric"),
    ("Order limit for 10 users per month", "Order limit for 50 users per month", 0, "hard_numeric"),
    ("Return window for 7 days electronics", "Return window for 30 days electronics", 0, "hard_numeric"),
    ("500 rupees ka refund chahiye", "1500 rupees ka refund chahiye", 0, "hard_numeric"),
    ("५०० रुपये का रिफंड कब मिलेगा?", "५००० रुपये का रिफंड कब मिलेगा?", 0, "hard_numeric"),
    ("EMI interest for 12 months loan", "EMI interest for 24 months loan", 0, "hard_numeric"),
    ("Configure rate limit 60 requests per minute", "Configure rate limit 600 requests per minute", 0, "hard_numeric"),
    ("Invoice #1042 payment status", "Invoice #1043 payment status", 0, "hard_numeric"),
    ("HTTP 429 error troubleshooting", "HTTP 503 error troubleshooting", 0, "hard_numeric"),
    ("Discount coupon for 10% off", "Discount coupon for 25% off", 0, "hard_numeric"),
    ("Tax slab for 5 lakh income", "Tax slab for 15 lakh income", 0, "hard_numeric"),
    ("Scale Kubernetes deployment to 2 replicas", "Scale Kubernetes deployment to 8 replicas", 0, "hard_numeric"),
    # Negation / Polarity flips (12)
    ("Mujhe 500 rupees ka refund chahiye", "Mujhe 500 rupees ka refund nahi chahiye", 0, "hard_negation"),
    ("Enable semantic cache for this tenant", "Do not enable semantic cache for this tenant", 0, "hard_negation"),
    ("Cancel my monthly subscription plan", "Do not cancel my monthly subscription plan", 0, "hard_negation"),
    ("Include tax in the invoice total", "Exclude tax in the invoice total", 0, "hard_negation"),
    ("Allow fallback to backup provider", "Never allow fallback to backup provider", 0, "hard_negation"),
    ("मुझे ऑर्डर रद्द करना है", "मुझे ऑर्डर रद्द नहीं करना है", 0, "hard_negation"),
    ("मला परतावा पाहिजे आहे", "मला परतावा नको आहे", 0, "hard_negation"),
    ("Log redacted samples with debug flags", "Log redacted samples without debug flags", 0, "hard_negation"),
    ("Order cancel karo mera", "Order cancel mat karo mera", 0, "hard_negation"),
    ("Can I claim ITC on this invoice?", "Can I not claim ITC on this invoice?", 0, "hard_negation"),
    ("Should I retry HTTP 429 errors?", "Should I avoid retry HTTP 429 errors?", 0, "hard_negation"),
    ("Keep streaming responses enabled", "Stop streaming responses enabled", 0, "hard_negation"),
    # Entity / Domain flips (12)
    ("GST registration rules in Maharashtra", "GST registration rules in Gujarat", 0, "hard_entity"),
    ("How do I sort a list in Python?", "How do I sort a list in Rust?", 0, "hard_entity"),
    ("How to export backup from PostgreSQL?", "How to export backup from MySQL?", 0, "hard_entity"),
    ("Pricing for monthly Pro plan", "Pricing for monthly Enterprise plan", 0, "hard_entity"),
    ("Deploy model on AWS Bedrock", "Deploy model on GCP Vertex", 0, "hard_entity"),
    ("Calculate CGST for intra-state supply", "Calculate IGST for inter-state supply", 0, "hard_entity"),
    ("How to upgrade my subscription plan?", "How to downgrade my subscription plan?", 0, "hard_entity"),
    ("Pricing in USD currency", "Pricing in INR currency", 0, "hard_entity"),
    ("NEFT transfer limit at HDFC bank", "NEFT transfer limit at SBI bank", 0, "hard_entity"),
    ("Sort invoice amounts ascending", "Sort invoice amounts descending", 0, "hard_entity"),
    ("File GSTR1 return form", "File GSTR3B return form", 0, "hard_entity"),
    ("Shipping time to Mumbai", "Shipping time to Chennai", 0, "hard_entity"),
    # Date / Period flips (6)
    ("Invoice summary dated 01/04/2026", "Invoice summary dated 15/04/2026", 0, "hard_date"),
    ("GST filing checklist for FY2025-26", "GST filing checklist for FY2026-27", 0, "hard_date"),
    ("Quarterly tax report for Q1 2026", "Quarterly tax report for Q3 2026", 0, "hard_date"),
    ("Monthly revenue report for January", "Monthly revenue report for March", 0, "hard_date"),
    ("Release changelog from 2026-03-01", "Release changelog from 2026-09-01", 0, "hard_date"),
    ("Support shift timings on Monday", "Support shift timings on Saturday", 0, "hard_date"),
    # --- 30 UNRELATED PAIRS ---
    ("How do I reset my password?", "Explain Kafka consumer groups in distributed systems", 0, "unrelated"),
    ("What is the GST rate on laptops?", "Give me a masala chai recipe for two people", 0, "unrelated"),
    ("Track my parcel shipment status", "How does Verhoeff checksum detect transpositions?", 0, "unrelated"),
    ("Download invoice PDF receipt", "Compare Kubernetes readiness and liveness probes", 0, "unrelated"),
    ("Explain circuit breaker states", "What is the warranty policy for mixer grinders?", 0, "unrelated"),
    ("Sort a Python dictionary by key", "Customer support opening hours in Mumbai", 0, "unrelated"),
    ("UPI payment failed money deducted", "Write a multi-stage Dockerfile for FastAPI", 0, "unrelated"),
    ("Cancel my monthly subscription", "Explain bootstrap confidence intervals for medians", 0, "unrelated"),
    ("Verify GSTIN base-36 checksum", "Healthy vegetarian breakfast ideas with high protein", 0, "unrelated"),
    ("How to rotate my API key?", "Difference between NEFT and RTGS bank settlement", 0, "unrelated"),
    ("Explain OWASP LLM01 injection", "How many days does shipping take to Pune?", 0, "unrelated"),
    ("Export PostgreSQL table to CSV", "Convert 37 degrees Celsius to Fahrenheit", 0, "unrelated"),
    ("KYC document verification list", "Explain Python asyncio Task cancellation", 0, "unrelated"),
    ("मेरा पासवर्ड कैसे बदलें?", "Kubernetes pod autoscaling CPU metric", 0, "unrelated"),
    ("माझा ऑर्डर ट्रॅक करा", "How does Luhn mod-10 validate Visa cards?", 0, "unrelated"),
    ("Compare FastAPI vs Django", "Refund rules for damaged smartphone delivery", 0, "unrelated"),
    ("What is Sample Ratio Mismatch?", "How to claim Input Tax Credit on office chairs?", 0, "unrelated"),
    ("Install Prometheus ServiceMonitor", "Write a polite leave application email", 0, "unrelated"),
    ("Explain Redis Lua script atomicity", "Best time to visit Goa during winter", 0, "unrelated"),
    ("Spark Structured Streaming watermark", "EMI interest schedule for home appliance", 0, "unrelated"),
    ("Setup NGINX SSE proxy timeout", "Delete my user profile and email address", 0, "unrelated"),
    ("Apply discount coupon code", "Compute cosine similarity with NumPy dot product", 0, "unrelated"),
    ("Remove duplicates from list", "Explain GSTR-2B reconciliation mismatch", 0, "unrelated"),
    ("Troubleshoot HTTP 429 throttling", "Marathi thank you letter format", 0, "unrelated"),
    ("Explain reversible PII masking", "Check train distance from Delhi to Jaipur", 0, "unrelated"),
    ("How to file annual tax return?", "Configure gitignore for Python build artifacts", 0, "unrelated"),
    ("What is coordinated omission?", "Order two boxes of A4 printer paper", 0, "unrelated"),
    ("Define HNSW vector search", "Update delivery address on saved profile", 0, "unrelated"),
    ("Troubleshoot OOMKilled pod", "Explain term deposit compounding interest", 0, "unrelated"),
    ("Write SQL window function rank", "Replace cracked phone screen under warranty", 0, "unrelated"),
]


def evaluate_cache_thresholds(selected_threshold: float = 0.72) -> dict[str, Any]:
    embedder = LocalMultilingualEmbedder(dim=384)
    policy = CachePolicy(
        enabled=True,
        semantic_enabled=True,
        similarity_threshold=selected_threshold,
        enforce_numeric_guard=True,
        enforce_entity_guard=True,
        enforce_negation_guard=True,
        enforce_date_guard=True,
    )

    scored: list[dict[str, Any]] = []
    for a, b, label, slc in LABELED_PAIRS:
        va = embedder.embed(a)
        vb = embedder.embed(b)
        sim = float(va @ vb)
        verdict = check_semantic_guards(a, b, policy)
        scored.append(
            {
                "a": a,
                "b": b,
                "label": label,
                "slice": slc,
                "similarity": round(sim, 4),
                "guards_passed": verdict.passed,
                "failed_guards": verdict.failed_guards,
            }
        )

    n_pos = sum(1 for s in scored if s["label"] == 1)
    n_neg = sum(1 for s in scored if s["label"] == 0)
    n_hard = sum(1 for s in scored if s["slice"].startswith("hard_"))

    curve: list[dict[str, Any]] = []
    thresholds = [round(0.40 + 0.04 * i, 2) for i in range(15)]
    if selected_threshold not in thresholds:
        thresholds.append(selected_threshold)
        thresholds.sort()

    for th in thresholds:
        # Guarded
        g_tp = sum(1 for s in scored if s["label"] == 1 and s["similarity"] >= th and s["guards_passed"])
        g_fp = sum(1 for s in scored if s["label"] == 0 and s["similarity"] >= th and s["guards_passed"])
        g_hard_fp = sum(
            1 for s in scored if s["slice"].startswith("hard_") and s["similarity"] >= th and s["guards_passed"]
        )
        # Unguarded cosine baseline
        u_tp = sum(1 for s in scored if s["label"] == 1 and s["similarity"] >= th)
        u_fp = sum(1 for s in scored if s["label"] == 0 and s["similarity"] >= th)
        u_hard_fp = sum(1 for s in scored if s["slice"].startswith("hard_") and s["similarity"] >= th)

        g_prec = g_tp / (g_tp + g_fp) if (g_tp + g_fp) else 1.0
        g_rec = g_tp / n_pos if n_pos else 0.0
        u_prec = u_tp / (u_tp + u_fp) if (u_tp + u_fp) else 1.0
        u_rec = u_tp / n_pos if n_pos else 0.0

        curve.append(
            {
                "threshold": th,
                "guarded_tp": g_tp,
                "guarded_fp": g_fp,
                "guarded_hard_neg_fp": g_hard_fp,
                "guarded_precision": round(g_prec, 4),
                "guarded_recall": round(g_rec, 4),
                "guarded_false_hit_rate": round(g_fp / n_neg, 4) if n_neg else 0.0,
                "guarded_hard_neg_false_hit_rate": round(g_hard_fp / n_hard, 4) if n_hard else 0.0,
                "unguarded_tp": u_tp,
                "unguarded_fp": u_fp,
                "unguarded_hard_neg_fp": u_hard_fp,
                "unguarded_precision": round(u_prec, 4),
                "unguarded_recall": round(u_rec, 4),
                "unguarded_false_hit_rate": round(u_fp / n_neg, 4) if n_neg else 0.0,
                "unguarded_hard_neg_false_hit_rate": round(u_hard_fp / n_hard, 4) if n_hard else 0.0,
            }
        )

    selected = next(c for c in curve if abs(c["threshold"] - selected_threshold) < 1e-6)
    false_hits_at_sel = [
        s for s in scored if s["label"] == 0 and s["similarity"] >= selected_threshold and s["guards_passed"]
    ]
    guards_saved_count = sum(
        1 for s in scored if s["label"] == 0 and s["similarity"] >= selected_threshold and not s["guards_passed"]
    )
    return {
        "total_pairs": len(scored),
        "positive_pairs": n_pos,
        "negative_pairs": n_neg,
        "hard_negative_pairs": n_hard,
        "unrelated_pairs": n_neg - n_hard,
        "guards_blocked_high_sim_negatives_at_selected": guards_saved_count,
        "selected": selected,
        "false_hits_at_selected": false_hits_at_sel,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate guarded semantic cache threshold PR curve")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--max-false-hit-rate", type=float, default=0.01)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    res = evaluate_cache_thresholds(selected_threshold=args.threshold)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    sel = res["selected"]
    print(
        f"CACHE EVAL (th={sel['threshold']:.2f}): "
        f"guarded recall={sel['guarded_recall']*100:.1f}% prec={sel['guarded_precision']*100:.2f}% "
        f"FHR={sel['guarded_false_hit_rate']*100:.2f}% | "
        f"unguarded FHR={sel['unguarded_false_hit_rate']*100:.2f}% "
        f"(guards blocked {res['guards_blocked_high_sim_negatives_at_selected']} high-sim hard negatives)"
    )
    if sel["guarded_false_hit_rate"] > args.max_false_hit_rate + 1e-6:
        print(
            f"CACHE GATE: FAILED ({sel['guarded_false_hit_rate']*100:.2f}% > {args.max_false_hit_rate*100:.2f}%)",
            file=sys.stderr,
        )
        sys.exit(1)
    print("CACHE GATE: PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Eval pipeline for the PDF RAG chatbot.

  CHANGE  you edit the prompt / model / chunking / top_k
  TEST    this script asks every test question          (steps 1-3: Fill -> Ask -> Answer)
  SCORE   rules + LLM judge check every answer           (step 4: Check)
  GATE    exit code 1 if quality dropped -> stops the change   (step 5: Report + gate)

Usage:
  export GROQ_API_KEY=...
  python evals/run_evals.py                    # real run
  python evals/run_evals.py --mock             # offline plumbing test (no API key, no downloads)
  python evals/run_evals.py --update-baseline  # accept this run as the new reference
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rag_core as rc                      # noqa: E402
from checks import CheckError, run_check, validate_checks   # noqa: E402
from judge import JUDGE_MODEL, LLMJudge, MockJudge          # noqa: E402
import report                              # noqa: E402


def with_retry(fn, tries=4):
    """Groq's free tier rate-limits; back off and retry instead of marking the test as failed."""
    for i in range(tries):
        try:
            return fn()
        except Exception as ex:
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def run_test(tc, rag, judge):
    t0 = time.time()
    res = {"id": tc["id"], "category": tc.get("category", "general"), "question": tc["question"],
           "answer": "", "retrieved_chunks": [], "checks": [], "judge": None,
           "retrieval_hit": None, "status": "PASS", "score": 0.0, "error": None, "latency_s": 0.0}
    try:
        # Fill -> Ask -> Answer
        answer, chunks, _ = with_retry(lambda: rag.ask(tc["question"]))
        res["answer"], res["retrieved_chunks"] = answer, chunks

        outcomes = []
        # Check A: did the search step find the right passage?
        if tc.get("retrieval_contains"):
            norm = lambda s: re.sub(r"\s+", " ", s).lower()   # ignore PDF line breaks
            hit = norm(tc["retrieval_contains"]) in norm(" ".join(chunks))
            res["retrieval_hit"] = hit
            outcomes.append(hit)
        # Check B: exact rules on the answer
        for c in tc.get("checks", []):
            ok, why = run_check(c, answer)
            res["checks"].append({"type": c["type"], "value": c["value"], "passed": ok, "reason": why})
            outcomes.append(ok)
        # Check C: LLM judge for meaning
        if tc.get("judge"):
            ok, score, why = with_retry(lambda: judge.grade(tc["question"], chunks, answer, tc["judge"]))
            res["judge"] = {"passed": ok, "score": score, "reason": why}
            outcomes.append(ok)

        res["score"] = sum(outcomes) / len(outcomes) if outcomes else 1.0
        res["status"] = "PASS" if all(outcomes) else "FAIL"
    except CheckError as ex:
        res["status"], res["error"] = "ERROR", f"broken check: {ex}"
    except Exception as ex:   # API down, bad key, etc.
        res["status"], res["error"] = "ERROR", f"{type(ex).__name__}: {ex}"
    res["latency_s"] = time.time() - t0
    return res


def evaluate_gate(summary, results, args, baseline):
    reasons, ok = [], True
    if summary["errors"]:
        ok = False
        reasons.append(f"{summary['errors']} test(s) errored - fix the tests or the API before trusting results")
    if summary["pass_rate"] < args.threshold:
        ok = False
        reasons.append(f"pass rate {summary['pass_rate']:.1%} is below the threshold {args.threshold:.0%}")
    else:
        reasons.append(f"pass rate {summary['pass_rate']:.1%} meets the threshold {args.threshold:.0%}")
    if baseline:
        prev = {r["id"]: r["status"] for r in baseline["results"]}
        regress = [r["id"] for r in results if prev.get(r["id"]) == "PASS" and r["status"] != "PASS"]
        if regress:
            ok = False
            reasons.append("regressions vs baseline (passed before, not now): " + ", ".join(regress))
        else:
            reasons.append("no regressions vs baseline")
    else:
        reasons.append("no baseline yet (run with --update-baseline to create one)")
    return {"passed": ok, "threshold": args.threshold, "reasons": reasons}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(HERE / "test_cases.yaml"))
    ap.add_argument("--pdf", help="override the PDF named in the test file")
    ap.add_argument("--threshold", type=float, default=0.85, help="minimum pass rate (default 0.85)")
    ap.add_argument("--baseline", default=str(HERE / "baseline.json"))
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--out", default=str(HERE / "reports"))
    ap.add_argument("--only", help="run only test ids containing this text")
    ap.add_argument("--mock", action="store_true", help="offline stand-in model/judge to test the plumbing")
    ap.add_argument("--no-gate", action="store_true", help="always exit 0")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.cases).read_text(encoding="utf-8"))
    tests = [t for t in spec["tests"] if not args.only or args.only in t["id"]]
    problems = validate_checks(tests)
    if problems:
        print("Broken test definitions:\n  " + "\n  ".join(problems)); sys.exit(2)

    pdf = Path(args.pdf) if args.pdf else HERE / spec["pdf"]
    if args.mock:
        embedder, llm, judge = rc.HashEmbedder(), rc.MockLLM(), MockJudge()
        gen_name, judge_name = "mock", "mock"
    else:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            print("Set GROQ_API_KEY (or use --mock)."); sys.exit(2)
        embedder = rc.STEmbedder()
        llm = rc.GroqLLM(key)
        judge = LLMJudge(rc.GroqLLM(key, JUDGE_MODEL))
        gen_name, judge_name = rc.GEN_MODEL, JUDGE_MODEL

    rag = rc.RAGPipeline(pdf, embedder, llm)
    print(f"PDF: {pdf.name} -> {len(rag.chunks)} chunks | {len(tests)} tests\n")

    results = []
    for i, tc in enumerate(tests, 1):
        r = run_test(tc, rag, judge)
        results.append(r)
        print(f"[{i:>2}/{len(tests)}] {r['status']:<5} {r['score']:.2f}  {tc['id']}")
        if not args.mock:
            time.sleep(1.0)   # be gentle with free-tier rate limits

    summary = report.summarize(results)
    bpath = Path(args.baseline)
    baseline = json.loads(bpath.read_text()) if bpath.exists() else None
    gate = evaluate_gate(summary, results, args, baseline)
    run = {"meta": {"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "mock": args.mock, "generator_model": gen_name, "judge_model": judge_name,
                    "top_k": rc.TOP_K, "chunk_size": rc.CHUNK_SIZE, "chunk_overlap": rc.CHUNK_OVERLAP,
                    "pdf": pdf.name},
           "summary": summary, "gate": gate, "results": results}
    paths = report.save(run, Path(args.out))

    print(f"\nPass rate {summary['pass_rate']:.1%} ({summary['passed']} passed, {summary['failed']} failed, {summary['errors']} errors)")
    for x in gate["reasons"]:
        print("  -", x)
    print(f"GATE: {'PASS' if gate['passed'] else 'FAIL'}\nReport: {paths['html']}")

    if args.update_baseline and not args.mock:
        bpath.write_text(json.dumps(run, indent=2, ensure_ascii=False)); print(f"Baseline saved to {bpath}")
    sys.exit(0 if (gate["passed"] or args.no_gate) else 1)


if __name__ == "__main__":
    main()
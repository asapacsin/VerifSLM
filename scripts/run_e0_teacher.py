#!/usr/bin/env python3
"""Run independent teacher predictions on the E0 50-case candidate pilots.

Reads the frozen dev-only E0 manifest (generated from train splits; never holdouts),
calls an OpenAI-compatible chat completions API with greedy decoding (temperature=0),
and scores responses with the exact deterministic verifiers used for the base student.

Refuses Alibaba Token/Coding Plan subscription keys ('sk-sp-') by default.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def validate_key(key: str, *, allow_subscription_key: bool = False) -> str:
    cleaned = key.strip()
    if not cleaned:
        raise SystemExit("Missing teacher API key. Set the environment variable named by --api-key-env.")
    if cleaned.startswith("sk-sp-") and not allow_subscription_key:
        raise SystemExit(
            "Refused Alibaba Token/Coding Plan key ('sk-sp-'). Use a standard API key "
            "(or pass --allow-subscription-key only if authorized)."
        )
    return cleaned


def call_teacher(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {detail}") from exc
    elapsed = time.perf_counter() - t0
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    usage = body.get("usage") or {}
    return {
        "text": str(msg.get("content") or ""),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "elapsed_s": round(elapsed, 3),
    }


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key: {k}")
        out[k] = v
    return out


def _norm_ext(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = re.sub(r"\s+", " ", v.strip()).lower()
        return None if s in ("", "null", "none", "n/a") else s
    if isinstance(v, list):
        return [_norm_ext(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm_ext(val) for k, val in sorted(v.items())}
    return v


def score_extract(raw: str, gold: dict[str, Any]) -> dict[str, Any]:
    s = raw.strip()
    fmt = "clean_json"
    if s.startswith("```"):
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
        if not m:
            return {"strict_clean_pass": False, "parsed_pass": False, "field_hits": 0, "field_total": len(gold), "error": "fenced_invalid_json"}
        s = m.group(1)
        fmt = "fenced_json"
    try:
        obj = json.loads(s, object_pairs_hook=_unique_pairs)
    except Exception:
        return {"strict_clean_pass": False, "parsed_pass": False, "field_hits": 0, "field_total": len(gold), "error": "invalid_json"}
    if not isinstance(obj, dict):
        return {"strict_clean_pass": False, "parsed_pass": False, "field_hits": 0, "field_total": len(gold), "error": "not_object"}
    keys = list(gold.keys())
    hits = sum(1 for k in keys if k in obj and _norm_ext(obj[k]) == _norm_ext(gold[k]))
    if set(obj.keys()) != set(keys):
        return {"strict_clean_pass": False, "parsed_pass": False, "field_hits": hits, "field_total": len(keys), "error": "key_mismatch"}
    if hits == len(keys):
        return {
            "strict_clean_pass": fmt == "clean_json",
            "parsed_pass": True,
            "field_hits": hits,
            "field_total": len(keys),
            "error": "ok" if fmt == "clean_json" else "fenced_wrapper",
        }
    return {"strict_clean_pass": False, "parsed_pass": False, "field_hits": hits, "field_total": len(keys), "error": "value_mismatch"}


def _norm_qa(text: str) -> str:
    s = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def score_qa(raw: str, golds: list[str]) -> dict[str, Any]:
    pred_n = _norm_qa(raw.strip())
    is_unans = len(golds) == 0
    if is_unans:
        ok = pred_n == "unanswerable"
        return {"strict_em": ok, "error": "ok" if ok else "hallucinated_answer"}
    if any(pred_n == _norm_qa(g) for g in golds):
        return {"strict_em": True, "error": "ok"}
    if pred_n in ("unanswerable", "not answerable", "cannot be answered"):
        return {"strict_em": False, "error": "false_abstention"}
    if any(_norm_qa(g) in pred_n for g in golds if len(_norm_qa(g)) >= 3):
        return {"strict_em": False, "error": "verbose_or_paraphrase_match"}
    return {"strict_em": False, "error": "wrong_answer"}


def _norm_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    out = []
    for row in rows:
        nr = []
        for v in row:
            if isinstance(v, float):
                nr.append(round(v, 4))
            elif type(v).__name__ == "Decimal":
                f = float(v)
                nr.append(int(f) if f.is_integer() else round(f, 4))
            else:
                nr.append(v)
        out.append(nr)
    return out


def score_sql_batch(cases: list[dict[str, Any]], outputs: list[str]) -> list[dict[str, Any]]:
    import duckdb
    from scripts.check_sql_mvp import LEGACY, make_fixture, rows_for

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = rows_for(17)
        clean_db = root / "shop-17.duckdb"
        legacy_db = root / "legacy-17.duckdb"
        make_fixture(clean_db, rows, {})
        make_fixture(legacy_db, rows, LEGACY)
        dbs = {
            "shop_clean": duckdb.connect(str(clean_db), read_only=True, config={"enable_external_access": False}),
            "shop_legacy": duckdb.connect(str(legacy_db), read_only=True, config={"enable_external_access": False}),
        }
        try:
            for case, raw in zip(cases, outputs, strict=True):
                s = raw.strip()
                fmt = "clean_sql"
                if "```" in s:
                    m = re.search(r"```(?:sql)?\s*(.*?)\s*```", s, re.S | re.I)
                    if m:
                        s = m.group(1).strip()
                        fmt = "fenced_sql"
                gold_sql = case["gold_sql"]
                ordered = "ORDER BY" in gold_sql.upper()
                sl = case["slice"]
                if sl in dbs:
                    con = dbs[sl]
                    close_after = False
                else:
                    con = duckdb.connect(":memory:", config={"enable_external_access": False})
                    con.execute(case["sql_context"])
                    close_after = True
                try:
                    gold_res = _norm_rows(con.execute(gold_sql).fetchall())
                    if not s.upper().lstrip().startswith(("SELECT", "WITH")):
                        results.append({"ex_pass": False, "strict_clean_pass": False, "error": "non_select_output"})
                    else:
                        pred_res = _norm_rows(con.execute(s).fetchall())
                        eq = pred_res == gold_res if ordered else sorted(json.dumps(r) for r in pred_res) == sorted(json.dumps(r) for r in gold_res)
                        if eq:
                            results.append({"ex_pass": True, "strict_clean_pass": fmt == "clean_sql", "error": "ok" if fmt == "clean_sql" else "fenced_wrapper"})
                        else:
                            results.append({"ex_pass": False, "strict_clean_pass": False, "error": "wrong_result"})
                except Exception as exc:
                    results.append({"ex_pass": False, "strict_clean_pass": False, "error": f"sql_error:{type(exc).__name__}"})
                finally:
                    if close_after:
                        con.close()
        finally:
            for db in dbs.values():
                db.close()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "docs/e0-pilot-manifest.json")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "docs/e0-teacher-pilot.json")
    ap.add_argument("--base-url", default="https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--model", required=True, help="Pinned teacher model id (e.g. gpt-4.1, qwen4-max, deepseek-v4-pro)")
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--tasks", nargs="+", default=["structured_extraction", "context_grounded_qa", "text_to_sql"])
    ap.add_argument("--limit", type=int, default=0, help="Optional cap per task for smoke testing (0 = all 50)")
    ap.add_argument("--allow-subscription-key", action="store_true")
    args = ap.parse_args()

    api_key = validate_key(os.environ.get(args.api_key_env, ""), allow_subscription_key=args.allow_subscription_key)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher_model": args.model,
        "base_url": args.base_url,
        "manifest": str(args.manifest),
        "results": {},
    }

    for task in args.tasks:
        cases = manifest["tasks"][task]
        if args.limit > 0:
            cases = cases[: args.limit]
        max_tok = 64 if task == "context_grounded_qa" else 128
        raw_calls = []
        for idx, c in enumerate(cases, 1):
            resp = call_teacher(args.base_url, api_key, args.model, c["system"], c["user"], max_tok)
            raw_calls.append(resp)
            if idx % 10 == 0 or idx == len(cases):
                print(f"[{task}] {idx}/{len(cases)} complete", flush=True)

        tot_in = sum(x["prompt_tokens"] for x in raw_calls)
        tot_out = sum(x["completion_tokens"] for x in raw_calls)
        if task == "structured_extraction":
            scores = [score_extract(r["text"], c["gold"]) for r, c in zip(raw_calls, cases, strict=True)]
            n = len(scores)
            summary = {
                "n": n,
                "strict_clean_json_pass": f"{sum(s['strict_clean_pass'] for s in scores)}/{n}",
                "parsed_json_pass": f"{sum(s['parsed_pass'] for s in scores)}/{n}",
                "field_accuracy": f"{sum(s['field_hits'] for s in scores)}/{sum(s['field_total'] for s in scores)}",
                "error_categories": dict(Counter(s["error"] for s in scores)),
            }
        elif task == "context_grounded_qa":
            scores = [score_qa(r["text"], c["golds"]) for r, c in zip(raw_calls, cases, strict=True)]
            n = len(scores)
            summary = {
                "n": n,
                "overall_strict_em": f"{sum(s['strict_em'] for s in scores)}/{n}",
                "error_categories": dict(Counter(s["error"] for s in scores)),
            }
        else:
            scores = score_sql_batch(cases, [r["text"] for r in raw_calls])
            n = len(scores)
            by_slice = {}
            for sl in ("shop_clean", "shop_legacy", "cross_schema_gretel"):
                sub = [s for c, s in zip(cases, scores, strict=True) if c["slice"] == sl]
                if sub:
                    by_slice[sl] = f"{sum(s['ex_pass'] for s in sub)}/{len(sub)}"
            summary = {
                "n": n,
                "overall_ex_pass": f"{sum(s['ex_pass'] for s in scores)}/{n}",
                "strict_clean_pass": f"{sum(s['strict_clean_pass'] for s in scores)}/{n}",
                "by_slice": by_slice,
                "error_categories": dict(Counter(s["error"] for s in scores)),
            }

        summary["prompt_tokens"] = tot_in
        summary["completion_tokens"] = tot_out
        report["results"][task] = {
            "summary": summary,
            "records": [
                {"id": c["id"], "score": s, "elapsed_s": r["elapsed_s"], "raw_output": r["text"]}
                for c, s, r in zip(cases, scores, raw_calls, strict=True)
            ],
        }
        print(f"=== {task} summary ===\n{json.dumps(summary, indent=2)}", flush=True)

    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

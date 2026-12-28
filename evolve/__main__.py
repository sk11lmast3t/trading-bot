"""Command line entry point for the paper-only strategy evolution workflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

from evolve.costs import learn_costs
from core.fills import FILL_MODEL_VERSION
from evolve.evaluate import (constraint_failures, evaluate_candidate, load_costs,
                             evaluation_identity_hash, validate_candidate_source)
from evolve.gates import validation_verdict
from evolve.ledger import append_entry, holdout_attempted, latest_candidate, read_entries, reserve_holdout
from evolve.propose import load_research_idea, propose_candidate
from evolve.report import (DEFAULT_MAX_CANDIDATES, DEFAULT_TOKEN_BUDGET,
                           write_cycle)


def _safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Candidate name may contain only letters, numbers, underscore, and hyphen")
    return name


def _settings(maker_fee=None, taker_fee=None, slippage=None, long_only=False):
    costs = load_costs(maker_fee, taker_fee, slippage)
    return {"maker_fee": costs["maker_fee"], "taker_fee": costs["taker_fee"],
            "slippage": costs["slippage"], "long_only": bool(long_only),
            "fill_model_version": FILL_MODEL_VERSION}


def _row_settings(row):
    params = row.get("params") or {}
    costs = params.get("costs") or {}
    def value(key, fallback):
        raw = row.get(key)
        if raw is None:
            raw = costs.get(key, fallback)
        return float(raw)
    return {
        "maker_fee": value("maker_fee", 0.0002),
        "taker_fee": value("taker_fee", 0.0005),
        "slippage": value("slippage", 0.0003),
        "long_only": bool(row.get("long_only", params.get("long_only", False))),
        "fill_model_version": row.get("fill_model_version", "legacy"),
    }


def _trial_count(entries, settings):
    # All attempted candidates contribute to selection, including prior settings.
    return sum(1 for row in entries if row.get("event", "candidate") == "candidate")


def _candidate_identity_context(params):
    """Return generation constraints that define the candidate's evaluation."""
    return {
        "stop_pct": float(params.get("stop_pct", 0.02)),
        "min_target_pct": float(params.get("min_target_pct", 0.05)),
        "max_leverage": float(params.get("max_leverage", 1.0)),
    }


def cycle(max_candidates=DEFAULT_MAX_CANDIDATES, token_budget=DEFAULT_TOKEN_BUDGET,
          llm_client=None, data_dir="data", maker_fee=None, taker_fee=None,
          slippage=None, long_only=False, stop_pct=0.02,
          min_target_pct=0.05, max_leverage=1.0, eval_timeout=1800,
          hold_minutes=30.0, idea_file=None):
    if max_candidates < 1 or max_candidates > 3:
        raise ValueError("A cycle may create between 1 and 3 candidates")
    if isinstance(eval_timeout, bool) or not isinstance(eval_timeout, int) or eval_timeout <= 0:
        raise ValueError("eval_timeout must be a positive integer")
    if (isinstance(hold_minutes, bool) or not isinstance(hold_minutes, (int, float))
            or not 0 < hold_minutes < float("inf")):
        raise ValueError("hold_minutes must be a positive finite number")
    hold_minutes = float(hold_minutes)
    idea_kwargs = {}
    idea_params = {}
    if idea_file is not None:
        idea_text = load_research_idea(idea_file)
        idea_kwargs = {"research_idea": idea_text}
        idea_params = {"idea_sha256": hashlib.sha256(idea_text.encode("utf-8")).hexdigest(),
                       "idea_chars": len(idea_text)}
    learn_costs()
    settings = _settings(maker_fee, taker_fee, slippage, long_only)
    costs = {key: settings[key] for key in ("maker_fee", "taker_fee", "slippage")}
    print("Cycle settings: " + ", ".join(f"{key}={value}" for key, value in settings.items())
          + f", max_candidates={max_candidates}, token_budget={token_budget}"
          + f", hold_minutes={hold_minutes}")
    records = []
    spent = 0
    entries = read_entries()
    candidate_count = sum(1 for entry in entries
                          if entry.get("event", "candidate") == "candidate")
    from evolve import evaluate as evolve_evaluate
    candidate_dir = evolve_evaluate.CANDIDATE_DIR
    reserved_names = set()
    for offset in range(max_candidates):
        number = candidate_count + offset + 1
        while True:
            name = f"evolve_{number:04d}"
            if name not in reserved_names and not os.path.exists(
                    os.path.join(candidate_dir, name + ".py")):
                reserved_names.add(name)
                break
            print(f"Skipping candidate name {name}: already used or file exists")
            number += 1
        row = {"event": "candidate", "name": name, "parent": "baseline",
               "code_hash": None,
               **settings,
               "params": {"costs": costs, "long_only": settings["long_only"],
                          "stop_pct": stop_pct, "min_target_pct": min_target_pct,
                          "max_leverage": max_leverage, "hold_minutes": hold_minutes,
                          "data_dir": os.path.abspath(data_dir),
                          "partitions": ["search", "validation"], **idea_params},
               "search": {}, "validation": {}}
        identity_context = _candidate_identity_context(row["params"])
        try:
            path, used, _ = propose_candidate(name, llm_client=llm_client,
                                               token_budget=token_budget, already_spent=spent,
                                               stop_pct=stop_pct, min_target_pct=min_target_pct,
                                               max_leverage=max_leverage, data_dir=data_dir,
                                               hold_minutes=hold_minutes, **idea_kwargs)
            spent += used
            with open(path, encoding="utf-8") as stream:
                source = stream.read()
            row["code_hash"] = hashlib.sha256(source.encode()).hexdigest()
            trials = _trial_count(entries, settings) + 1
            row["search"] = evaluate_candidate(name, "search", data_dir=data_dir, fees=costs,
                                               trials=trials, stress_factor=1.5,
                                               long_only=settings["long_only"],
                                               timeout=eval_timeout, hold_minutes=hold_minutes,
                                               identity_context=identity_context)
            row["binding"] = row["search"]["binding"]
            if row["binding"]["code_sha256"] != row["code_hash"]:
                raise ValueError("Candidate changed before search evaluation")
            row["validation"] = evaluate_candidate(name, "validation", data_dir=data_dir, fees=costs,
                                                   trials=trials, stress_factor=1.5,
                                                   long_only=settings["long_only"],
                                                   timeout=eval_timeout, hold_minutes=hold_minutes,
                                                   expected_binding=row["binding"],
                                                   identity_context=identity_context)
            gate = validation_verdict(row["search"], row["validation"], trials)
            geometry_failures = []
            for partition in ("search", "validation"):
                geometry_failures.extend(
                    f"{partition}: {reason}"
                    for reason in constraint_failures(row[partition], stop_pct)
                )
            if geometry_failures:
                gate["reason_failed"].extend(geometry_failures)
                gate["verdict"] = "failed"
            row.update(gate)
            row["what"] = "one fixed candidate rule set evaluated on SEARCH, then VALIDATION"
        except KeyboardInterrupt:
            row.update(verdict="failed",
                       reason_failed=["cycle error: KeyboardInterrupt: run interrupted"])
            append_entry(row)
            raise
        except Exception as exc:
            row.update(verdict="failed", reason_failed=[f"cycle error: {type(exc).__name__}: {exc}"])
        append_entry(row)
        entries.append(row)
        records.append(row)
    report_path = write_cycle(records, settings={**settings, "stop_pct": stop_pct, "min_target_pct": min_target_pct, "max_leverage": max_leverage, "hold_minutes": hold_minutes}, max_candidates=max_candidates,
                              token_budget=token_budget)
    print(f"Wrote {report_path}")
    return records


def holdout(name, data_dir="data", maker_fee=None, taker_fee=None,
            slippage=None, long_only=False, hold_minutes=None):
    name = _safe_name(name)
    settings = _settings(maker_fee, taker_fee, slippage, long_only)
    fees = {key: settings[key] for key in ("maker_fee", "taker_fee", "slippage")}
    if holdout_attempted(name):
        append_entry({"event": "holdout_refused", "name": name,
                      **settings, "params": {"costs": fees, "long_only": settings["long_only"]},
                      "reason": "a holdout attempt is already recorded"})
        raise RuntimeError(f"Holdout already attempted for {name}; second run refused")
    candidate = latest_candidate(name)
    if not candidate or candidate.get("verdict") != "passed":
        raise RuntimeError("Candidate must pass validation before its one holdout run")
    if candidate.get("fill_model_version", "legacy") != FILL_MODEL_VERSION:
        raise RuntimeError("Candidate validation used a different fill model; reevaluate it first")
    if _row_settings(candidate) != settings:
        raise RuntimeError("Holdout settings differ from candidate validation")
    binding = candidate.get("binding")
    if (not isinstance(binding, dict) or not binding.get("code_sha256")
            or not binding.get("data_sha256") or not binding.get("evaluation_sha256")):
        raise RuntimeError("Candidate lacks bound source and data identity; reevaluate it first")
    recorded_hold = float((candidate.get("params") or {}).get("hold_minutes", 30.0))
    if hold_minutes is not None and float(hold_minutes) != recorded_hold:
        raise RuntimeError(f"Holdout hold_minutes {hold_minutes} differs from the {recorded_hold} used in validation")
    hold_minutes = recorded_hold
    identity_context = _candidate_identity_context(candidate.get("params") or {})
    expected_evaluation_hash = evaluation_identity_hash(
        fees, hold_minutes, 1.5, settings["long_only"], identity_context)
    if binding["evaluation_sha256"] != expected_evaluation_hash:
        raise RuntimeError("Holdout evaluation settings differ from candidate validation")
    reserve_holdout(name, {"event": "holdout_attempt", "name": name, **settings, "binding": binding,
                  "params": {"costs": fees, "long_only": settings["long_only"],
                             "hold_minutes": hold_minutes}}, candidate)
    try:
        result = evaluate_candidate(name, "holdout", data_dir=data_dir,
                                    fees=fees, trials=max(1, _trial_count(read_entries(), settings)),
                                    long_only=settings["long_only"], hold_minutes=hold_minutes,
                                    stress_factor=1.5, expected_binding=binding,
                                    identity_context=identity_context)
        verdict = validation_verdict(candidate.get("search", {}), result, max(1, _trial_count(read_entries(), settings)))
        geometry = constraint_failures(result, float(candidate["params"]["stop_pct"]))
        if geometry:
            verdict["verdict"] = "failed"
            verdict["reason_failed"].extend(geometry)
        append_entry({"event": "holdout_result", "name": name, **settings,
                      "binding": binding, **verdict,
                      "params": {"costs": fees, "long_only": settings["long_only"],
                                 "hold_minutes": hold_minutes},
                      "result": result})
        print(json.dumps(result, indent=2))
        return result
    except Exception as exc:
        append_entry({"event": "holdout_failure", "name": name, **settings,
                      "params": {"costs": fees, "long_only": settings["long_only"]},
                      "reason": f"{type(exc).__name__}: {exc}"})
        raise


def promote(name, data_dir=None):
    name = _safe_name(name)
    candidate = latest_candidate(name)
    if not candidate or candidate.get("verdict") != "passed":
        raise RuntimeError("Promotion refused: candidate has not passed validation")
    if candidate.get("fill_model_version", "legacy") != FILL_MODEL_VERSION:
        raise RuntimeError("Promotion refused: candidate validation used a different fill model")
    if not holdout_attempted(name):
        raise RuntimeError("Promotion refused: candidate has not had its single holdout run")
    outcomes = [r for r in read_entries() if r.get("name") == name and r.get("event") == "holdout_result"]
    if (not outcomes or outcomes[-1].get("verdict") != "passed"
            or not candidate.get("binding") or outcomes[-1].get("binding") != candidate["binding"]
            or _row_settings(outcomes[-1]) != _row_settings(candidate)):
        raise RuntimeError("Promotion refused: no passing bound holdout result")
    from evolve.evaluate import candidate_path, validated_history_fingerprint
    with open(candidate_path(name), encoding="utf-8") as stream:
        current_hash = hashlib.sha256(stream.read().encode()).hexdigest()
    if current_hash != candidate["binding"]["code_sha256"]:
        raise RuntimeError("Promotion refused: candidate source changed")
    selected_data_dir = data_dir or (candidate.get("params") or {}).get("data_dir") or "data"
    if validated_history_fingerprint(selected_data_dir) != candidate["binding"].get("data_sha256"):
        raise RuntimeError("Promotion refused: validated research history differs from holdout binding")
    os.makedirs("config", exist_ok=True)
    path = os.path.join("config", "paper_candidates.json")
    from core.feedback_outbox import _journal_lock
    import tempfile
    with _journal_lock(path):
        try:
            with open(path, encoding="utf-8") as stream:
                registry = json.load(stream)
        except FileNotFoundError:
            registry = {"paper_only": []}
        if name not in registry.setdefault("paper_only", []):
            registry["paper_only"].append(name)
        registry.setdefault("bindings", {})[name] = candidate["binding"]
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir="config",
                                         prefix="paper_candidates_", suffix=".tmp",
                                         delete=False) as stream:
            json.dump(registry, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, path)
    print(f"Registered {name} for paper mode only. Run: python main.py --strategy candidate:{name}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evolve")
    sub = parser.add_subparsers(dest="command", required=True)
    cyc = sub.add_parser("cycle")
    cyc.add_argument("--max-candidates", type=int, default=3)
    cyc.add_argument("--token-budget", type=int, default=12000)
    cyc.add_argument("--data", default="data")
    cyc.add_argument("--maker-fee", type=float)
    cyc.add_argument("--taker-fee", type=float)
    cyc.add_argument("--slippage", type=float)
    cyc.add_argument("--long-only", action="store_true")
    cyc.add_argument("--stop-pct", type=float, default=0.02)
    cyc.add_argument("--min-target-pct", type=float, default=0.05)
    cyc.add_argument("--max-leverage", type=float, default=1.0)
    cyc.add_argument("--eval-timeout", type=int, default=1800,
                     help="Maximum seconds allowed for each search/validation evaluation")
    cyc.add_argument("--hold-minutes", type=float, default=30.0,
                     help="Maximum minutes a trade may be held before a time exit")
    cyc.add_argument("--idea-file", default=None,
                     help="Optional plain-text research idea (max 6000 characters), shown to the LLM as untrusted data")
    hold = sub.add_parser("holdout")
    hold.add_argument("name")
    hold.add_argument("--data", default="data")
    hold.add_argument("--maker-fee", type=float)
    hold.add_argument("--taker-fee", type=float)
    hold.add_argument("--slippage", type=float)
    hold.add_argument("--long-only", action="store_true")
    prom = sub.add_parser("promote")
    prom.add_argument("name")
    prom.add_argument("--data", default=None,
                      help="Research data directory; defaults to the candidate's recorded directory")
    args = parser.parse_args(argv)
    if args.command == "cycle":
        cycle(args.max_candidates, args.token_budget, data_dir=args.data,
              maker_fee=args.maker_fee, taker_fee=args.taker_fee,
              slippage=args.slippage, long_only=args.long_only,
              stop_pct=args.stop_pct, min_target_pct=args.min_target_pct,
              max_leverage=args.max_leverage, eval_timeout=args.eval_timeout,
              hold_minutes=args.hold_minutes, idea_file=args.idea_file)
    elif args.command == "holdout":
        holdout(args.name, args.data, maker_fee=args.maker_fee,
                taker_fee=args.taker_fee, slippage=args.slippage,
                long_only=args.long_only)
    else:
        promote(args.name, data_dir=args.data)


if __name__ == "__main__":
    main()

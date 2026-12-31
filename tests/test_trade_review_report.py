import json
import sqlite3

import pytest

from core.trade_review_report import load_jobs_readonly, render_markdown, summarize_jobs


def _job(status, created_at, *, report=None):
    return {"status": status, "created_at": created_at,
            "report_json": json.dumps(report) if report is not None else None}


def test_daily_report_counts_statuses_and_repeated_hypotheses_without_causal_claims():
    jobs = [
        _job("completed", "2026-12-29T08:00:00", report={
            "observed_facts": {"net_pnl": 1.2},
            "possible_factors": ["recorded pullback setup"],
            "unknowns": ["order book unavailable"],
        }),
        _job("completed", "2026-12-29T09:00:00+00:00", report={
            "observed_facts": {"net_pnl": -0.4},
            "possible_factors": ["recorded pullback setup"],
            "unknowns": ["order book unavailable"],
        }),
        _job("analysis_unknown", "2026-12-29T10:00:00"),
        _job("completed", "2026-12-28T23:59:59", report={"observed_facts": {"net_pnl": 99}}),
    ]
    report = summarize_jobs(jobs, period="daily", today="2026-12-29")
    assert report["jobs_created"] == 3
    assert report["statuses"] == {"analysis_unknown": 1, "completed": 2}
    assert report["outcome_counts_from_recorded_net_pnl"] == {"negative": 1, "positive": 1}
    assert report["repeated_hypothesis_wording"] == [("recorded pullback setup", 2)]
    assert "causality" in " ".join(report["limitations"])
    assert "hypotheses" in render_markdown(report)


def test_weekly_report_uses_monday_utc_and_counts_malformed_reports():
    jobs = [
        _job("completed", "2026-12-28T00:00:00Z", report={"observed_facts": {"net_pnl": 0}}),
        _job("completed", "2027-01-03T23:59:59Z", report={"broken": True}),
        _job("pending", "2027-01-04T00:00:00Z"),
    ]
    report = summarize_jobs(jobs, period="weekly", today="2027-01-03")
    assert report["start_utc"].startswith("2026-12-28")
    assert report["jobs_created"] == 2
    assert report["completed_reports_read"] == 1
    assert report["malformed_completed_reports"] == 1
    assert report["outcome_counts_from_recorded_net_pnl"] == {"flat": 1}


def test_readonly_loader_reads_existing_table_without_creating_missing_database(tmp_path):
    database = tmp_path / "reviews.sqlite"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE trade_review_jobs (trade_id TEXT,status TEXT,report_json TEXT,created_at TEXT)")
        conn.execute("INSERT INTO trade_review_jobs VALUES ('t1','pending',NULL,'2026-12-29T08:00:00')")
    assert load_jobs_readonly(database)[0]["trade_id"] == "t1"

    missing = tmp_path / "must-not-be-created.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        load_jobs_readonly(missing)
    assert not missing.exists()

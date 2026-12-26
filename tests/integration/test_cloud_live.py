"""Explicitly enabled live Sandcovery smoke test.

Normal development and mocked test runs never execute this module's test body.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import replace

import pytest

from trainkit.cloud import CloudJob, CloudResourceConfig, SandcoveryRunner

pytestmark = pytest.mark.skipif(
    os.environ.get("TRAINKIT_CLOUD_LIVE_TESTS") != "1",
    reason="live Sandcovery tests require TRAINKIT_CLOUD_LIVE_TESTS=1",
)


def _confirm_live_creation(details: dict) -> None:
    keys = (
        "provider",
        "payer",
        "sandbox_size",
        "ttl_seconds",
        "estimated_vcpu_hours",
        "estimated_cost_usd",
        "potential_cost_usd",
        "quota_verified",
    )
    print(
        "Sandcovery live creation preflight:", json.dumps({key: details.get(key) for key in keys})
    )
    if os.environ.get("TRAINKIT_CLOUD_LIVE_CONFIRM") == "1":
        return
    if not sys.stdin.isatty():
        pytest.skip("set TRAINKIT_CLOUD_LIVE_CONFIRM=1 after reviewing the preflight")
    answer = input("Create the confirmed Sandcovery sandbox? [y/N] ")
    if answer.strip().lower() not in {"y", "yes"}:
        pytest.skip("live sandbox creation was not confirmed")


def test_live_sandcovery_bounded_smoke() -> None:
    runner = SandcoveryRunner()
    job = CloudJob(
        name="trainkit-live-smoke",
        command="python3 -c \"print('trainkit-live-smoke')\"",
        config=CloudResourceConfig(cost_confirmed=False),
    )
    try:
        details = runner.preview_job(job)
        _confirm_live_creation(details)
        confirmed = replace(
            job,
            job_id=str(uuid.uuid4()),
            config=job.config.model_copy(update={"cost_confirmed": True}),
        )
        runner.submit_job(confirmed)
        deadline = time.monotonic() + confirmed.config.ttl_seconds + 30
        status = runner.get_job_status(confirmed.job_id)
        while status.status not in {"completed", "failed", "cancelled"}:
            if time.monotonic() >= deadline:
                raise AssertionError(f"live cloud job did not terminate: {status}")
            time.sleep(0.2)
            status = runner.get_job_status(confirmed.job_id)
        assert status.status == "completed", status.error
    finally:
        runner.close()

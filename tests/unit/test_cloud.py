"""Mocked Sandcovery tests; no network or real credentials are used."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from trainkit.cloud import (
    CloudArtifact,
    CloudConfigurationError,
    CloudJob,
    CloudJobService,
    CloudJobStatus,
    CloudLimits,
    CloudPaidFallbackError,
    CloudQuotaError,
    CloudResourceConfig,
    SandcoveryRunner,
)
from trainkit.cloud.errors import (
    CloudAuthenticationError,
    CloudConfirmationRequired,
)


@pytest.fixture(autouse=True)
def _isolate_cloud_artifacts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)


class ProviderError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class FakeSandboxes:
    def __init__(self, *, payer: str = "vcpu_hours", artifact_error: bool = False) -> None:
        self.payer = payer
        self.artifact_error = artifact_error
        self.created: list[dict] = []
        self.destroyed: list[str] = []
        self.commands: list[str] = []
        self.uploads: dict[str, bytes] = {}
        self.sandbox: SimpleNamespace | None = None
        self.block_execution = False
        self.execution_started = threading.Event()
        self.release_execution = threading.Event()

    def create(self, **kwargs):
        self.created.append(kwargs)
        self.sandbox = SimpleNamespace(
            id="sbx_test",
            status="running",
            provider="fake-provider",
            end_reason=None,
            cost=SimpleNamespace(
                estimated_micro_usd=500_000,
                hourly_micro_usd=1_000_000,
                payer=self.payer,
                rate_card_version="test",
            ),
        )
        return self.sandbox

    def get(self, sandbox_id: str):
        return self.sandbox

    def write_file(self, sandbox_id: str, path: str, content: bytes) -> None:
        self.uploads[path] = bytes(content)

    def exec_stream(self, sandbox_id: str, command: str, **kwargs):
        self.commands.append(command)
        if self.block_execution:
            self.execution_started.set()
            self.release_execution.wait(timeout=3)
        if self.destroyed:
            yield SimpleNamespace(type="error", message="sandbox destroyed", provider="fake")
            return
        yield SimpleNamespace(
            type="stdout",
            data='{"event_type":"epoch_end","metrics":{"accuracy":0.75}}\n',
        )
        yield SimpleNamespace(type="exit", exit_code=0, timed_out=False)

    def exec(self, sandbox_id: str, command: str, **kwargs):
        self.commands.append(command)
        return SimpleNamespace(exit_code=0, stdout="ok", stderr="", timed_out=False)

    def read_file(self, sandbox_id: str, path: str, *, max_bytes: int | None = None) -> bytes:
        if self.artifact_error:
            raise ProviderError("unavailable", "artifact transfer failed")
        return b"checkpoint"

    def download_dir(self, sandbox_id: str, remote: str, destination: str) -> None:
        target = Path(destination)
        target.mkdir(parents=True, exist_ok=True)
        (target / "final.pt").write_bytes(b"checkpoint")

    def destroy(self, sandbox_id: str) -> None:
        self.destroyed.append(sandbox_id)
        if self.sandbox is not None:
            self.sandbox.status = "destroyed"
        self.release_execution.set()


class FakeProviders:
    def preview_route(self, **kwargs):
        return SimpleNamespace(
            candidates=[SimpleNamespace(price_micros=1_000_000)],
            proof=SimpleNamespace(cheapest=SimpleNamespace(price_micros=1_000_000)),
        )


class FakeBilling:
    def __init__(self, remaining: float = 10.0) -> None:
        self.remaining = remaining

    def balance(self):
        return SimpleNamespace(remaining_vcpu_hours=self.remaining)


class FakeUsage:
    def __init__(self, payer: str) -> None:
        self.payer = payer

    def estimate(self, **spec):
        slug = spec["slug"]
        if slug.startswith("sandworm/"):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(
                        slug=slug,
                        provider="fake-provider",
                        payer=["vcpu_hours"],
                        capacity=["free"],
                        ttl_micro_usd=0,
                        hourly_micro_usd=0,
                    )
                ]
            )
        payer = self.payer if self.payer in {"own", "credits", "plan"} else "credits"
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    slug=slug,
                    provider="fake-provider",
                    payer=[payer],
                    capacity=["own" if payer == "own" else "sandcovery"],
                    ttl_micro_usd=500_000,
                    hourly_micro_usd=1_000_000,
                )
            ]
        )


class FakeClient:
    def __init__(
        self, *, payer: str = "vcpu_hours", remaining: float = 10.0, artifact_error: bool = False
    ) -> None:
        self.sandboxes = FakeSandboxes(payer=payer, artifact_error=artifact_error)
        self.providers = FakeProviders()
        self.billing = FakeBilling(remaining)
        self.usage = FakeUsage(payer)


def make_job(**config_values) -> CloudJob:
    config_values.setdefault("cost_confirmed", True)
    return CloudJob(
        name="mock-cloud",
        command="python3 -u train.py",
        config=CloudResourceConfig(**config_values),
        artifacts=(CloudArtifact("/workspace/artifacts/final.pt"),),
    )


def wait_terminal(runner: SandcoveryRunner, job_id: str, timeout: float = 4.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = runner.get_job_status(job_id)
        if status.status in {"completed", "failed", "cancelled"} and (
            status.sandbox_destroyed or not status.sandbox_id
        ):
            return status
        time.sleep(0.02)
    raise AssertionError(f"job did not terminate: {runner.get_job_status(job_id)}")


def test_default_job_is_short_lived_free_cpu_without_egress() -> None:
    config = CloudResourceConfig()
    assert config.sandbox_size == "2x4"
    assert config.ttl_seconds == 600
    assert config.egress_mode == "deny_all"
    assert config.free_hours_only is True
    assert config.cpu_cores == 2
    assert config.memory_gib == 4
    assert config.estimated_vcpu_hours == pytest.approx(2 * 600 / 3600)


def test_missing_api_key_is_structured_and_not_logged(monkeypatch) -> None:
    monkeypatch.delenv("SANDCOVERY_API_KEY", raising=False)
    runner = SandcoveryRunner()
    with pytest.raises(CloudAuthenticationError) as caught:
        runner.submit_job(make_job())
    assert "SANDCOVERY_API_KEY" in str(caught.value)
    assert "ak_" not in str(caught.value)


def test_free_job_streams_metrics_persists_artifacts_and_cleans_up(tmp_path: Path) -> None:
    client = FakeClient()
    runner = SandcoveryRunner(client=client, artifact_root=tmp_path)
    job = make_job()
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)

    assert final.status == "completed"
    assert final.metrics["accuracy"] == 0.75
    assert final.sandbox_destroyed is True
    assert client.sandboxes.created[0]["slug"] == "sandworm/2x4"
    assert client.sandboxes.created[0]["egress"] == {"mode": "deny_all"}
    assert len(client.sandboxes.destroyed) == 1
    artifacts = list((tmp_path / job.job_id).rglob("final.pt"))
    assert artifacts and artifacts[0].read_bytes() == b"checkpoint"
    logs = list(runner.stream_logs(job.job_id))
    assert any("accuracy" in item.data for item in logs)
    assert "SANDCOVERY_API_KEY" not in json.dumps(final.to_dict())


def test_paid_payer_is_rejected_before_command_and_sandbox_is_destroyed() -> None:
    client = FakeClient(payer="credits")
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudPaidFallbackError):
        runner.submit_job(make_job())
    assert client.sandboxes.commands == []
    assert len(client.sandboxes.destroyed) == 1


def test_personal_credentials_require_explicit_confirmation() -> None:
    client = FakeClient(payer="own")
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudPaidFallbackError):
        runner.submit_job(make_job())
    assert client.sandboxes.commands == []


def test_explicit_paid_route_requires_budget_and_confirmation(tmp_path: Path) -> None:
    client = FakeClient(payer="credits")
    runner = SandcoveryRunner(
        client=client,
        limits=CloudLimits(max_budget_usd=10),
        artifact_root=tmp_path,
    )
    job = make_job(
        free_hours_only=False,
        allow_paid=True,
        cost_confirmed=True,
        budget_usd=1.0,
    )
    runner.submit_job(job)
    assert wait_terminal(runner, job.job_id).status == "completed"


def test_paid_route_without_confirmation_creates_nothing() -> None:
    client = FakeClient(payer="credits")
    runner = SandcoveryRunner(client=client, limits=CloudLimits(max_budget_usd=10))
    with pytest.raises(CloudConfirmationRequired):
        runner.submit_job(
            make_job(
                free_hours_only=False,
                allow_paid=True,
                cost_confirmed=False,
                budget_usd=1.0,
            )
        )
    assert client.sandboxes.created == []


def test_authentication_failure_is_structured() -> None:
    client = FakeClient()

    def fail_create(**kwargs):
        raise ProviderError("unauthorized", "bad credentials")

    client.sandboxes.create = fail_create
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudAuthenticationError) as caught:
        runner.submit_job(make_job())
    assert caught.value.details["provider_code"] == "unauthorized"
    assert "bad credentials" in str(caught.value)


def test_quota_exhaustion_prevents_create() -> None:
    client = FakeClient(remaining=0)
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudQuotaError):
        runner.submit_job(make_job())
    assert client.sandboxes.created == []


def test_sandbox_creation_failure_is_structured() -> None:
    client = FakeClient()

    def fail_create(**kwargs):
        raise ProviderError("no_provider_available", "quota exhausted")

    client.sandboxes.create = fail_create
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudQuotaError):
        runner.submit_job(make_job())


def test_execution_timeout_fails_and_cleans_up() -> None:
    client = FakeClient()

    def timeout_stream(sandbox_id, command, **kwargs):
        yield SimpleNamespace(type="exit", exit_code=137, timed_out=True)

    client.sandboxes.exec_stream = timeout_stream
    runner = SandcoveryRunner(client=client)
    job = make_job()
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)
    assert final.status == "failed"
    assert final.error["code"] == "cloud_execution_timeout"
    assert client.sandboxes.destroyed


def test_unexpected_termination_fails_and_cleans_up() -> None:
    client = FakeClient()

    def interrupted_stream(sandbox_id, command, **kwargs):
        yield SimpleNamespace(type="error", message="provider interrupted", provider="fake")

    client.sandboxes.exec_stream = interrupted_stream
    runner = SandcoveryRunner(client=client)
    job = make_job()
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)
    assert final.status == "failed"
    assert final.error["code"] == "cloud_unexpected_termination"
    assert client.sandboxes.destroyed


def test_artifact_transfer_failure_is_reported_and_cleaned_up() -> None:
    client = FakeClient(artifact_error=True)
    runner = SandcoveryRunner(client=client)
    job = make_job()
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)
    assert final.status == "failed"
    assert final.error["code"] == "cloud_artifact_transfer_failed"
    assert client.sandboxes.destroyed


def test_cancellation_destroys_blocked_sandbox() -> None:
    client = FakeClient()
    client.sandboxes.block_execution = True
    runner = SandcoveryRunner(client=client)
    job = make_job()
    runner.submit_job(job)
    assert client.sandboxes.execution_started.wait(timeout=2)
    status = runner.cancel_job(job.job_id)
    assert status.status == "cancelled"
    assert status.sandbox_destroyed is True
    wait_terminal(runner, job.job_id)


def test_concurrent_job_limit_is_enforced() -> None:
    client = FakeClient()
    client.sandboxes.block_execution = True
    runner = SandcoveryRunner(client=client, limits=CloudLimits(max_concurrent_jobs=1))
    first = make_job()
    runner.submit_job(first)
    assert client.sandboxes.execution_started.wait(timeout=2)
    with pytest.raises(CloudQuotaError):
        runner.submit_job(make_job())
    runner.cancel_job(first.job_id)


def test_fallback_and_paid_configuration_are_rejected() -> None:
    with pytest.raises(ValueError):
        CloudResourceConfig(allow_fallbacks=True)
    with pytest.raises(ValueError):
        CloudResourceConfig(free_hours_only=False, allow_paid=True, budget_usd=0)
    with pytest.raises(ValueError):
        CloudResourceConfig(egress_mode="allowlist")


def test_job_command_cannot_contain_api_key_variable() -> None:
    with pytest.raises(CloudConfigurationError):
        CloudJob(name="bad", command="echo $SANDCOVERY_API_KEY")


def test_environment_key_is_rejected_and_redacted_from_metrics(monkeypatch, tmp_path: Path) -> None:
    secret = "s3cr3t-value"
    monkeypatch.setenv("SANDCOVERY_API_KEY", secret)
    with pytest.raises(CloudConfigurationError):
        CloudJob(name="bad", command=f"echo {secret}")

    client = FakeClient()

    def emit_secret(sandbox_id, command, **kwargs):
        yield SimpleNamespace(
            type="stdout",
            data=json.dumps({"metrics": {"credential": secret}}) + "\n",
        )
        yield SimpleNamespace(type="exit", exit_code=0, timed_out=False)

    client.sandboxes.exec_stream = emit_secret
    runner = SandcoveryRunner(client=client, artifact_root=tmp_path)
    job = make_job()
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)
    assert final.status == "completed"
    assert final.metrics["credential"] == "[REDACTED]"
    assert secret not in json.dumps(final.to_dict())
    assert secret not in (tmp_path / job.job_id / "job-config.json").read_text(encoding="utf-8")


def test_active_job_recovers_and_can_be_cancelled_after_restart(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    client = FakeClient()
    client.sandboxes.create()
    job = make_job()
    initial = CloudJobService(
        workspace,
        runner=SandcoveryRunner(client=client, artifact_root=workspace / "cloud_artifacts"),
    )
    initial.store.create(job)
    initial.store.update(
        CloudJobStatus(
            job_id=job.job_id,
            status="running",
            sandbox_id="sbx_test",
            sandbox_status="running",
        )
    )

    restarted = CloudJobService(
        workspace,
        runner=SandcoveryRunner(client=client, artifact_root=workspace / "cloud_artifacts"),
    )
    assert restarted.get_job_status(job.job_id).status == "running"
    assert restarted.cancel_job(job.job_id).status == "cancelled"
    assert client.sandboxes.destroyed == ["sbx_test"]


def test_recovered_destroyed_sandbox_is_marked_failed(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    client = FakeClient()
    sandbox = client.sandboxes.create()
    sandbox.status = "destroyed"
    job = make_job()
    initial = CloudJobService(
        workspace,
        runner=SandcoveryRunner(client=client, artifact_root=workspace / "cloud_artifacts"),
    )
    initial.store.create(job)
    initial.store.update(
        CloudJobStatus(
            job_id=job.job_id,
            status="running",
            sandbox_id="sbx_test",
            sandbox_status="running",
        )
    )
    restarted = CloudJobService(
        workspace,
        runner=SandcoveryRunner(client=client, artifact_root=workspace / "cloud_artifacts"),
    )
    status = restarted.get_job_status(job.job_id)
    assert status.status == "failed"
    assert status.error["code"] == "cloud_unexpected_termination"


def test_artifact_retry_does_not_double_count_budget(tmp_path: Path) -> None:
    client = FakeClient()
    runner = SandcoveryRunner(client=client, artifact_root=tmp_path)
    job = make_job(max_artifact_bytes=10)
    runner.submit_job(job)
    assert wait_terminal(runner, job.job_id).status == "completed"
    files = runner.download_artifacts(job.job_id, tmp_path / job.job_id)
    assert len(files) == 1
    assert files[0].stat().st_size == 10


def test_partial_artifact_manifest_survives_later_failure(tmp_path: Path) -> None:
    client = FakeClient()

    def read_file(sandbox_id, path, *, max_bytes=None):
        if path.endswith("second.pt"):
            raise ProviderError("unavailable", "second artifact failed")
        return b"first"

    client.sandboxes.read_file = read_file
    runner = SandcoveryRunner(client=client, artifact_root=tmp_path)
    job = CloudJob(
        name="partial-artifacts",
        command="python3 -u train.py",
        config=CloudResourceConfig(cost_confirmed=True),
        artifacts=(
            CloudArtifact("/workspace/artifacts/first.pt"),
            CloudArtifact("/workspace/artifacts/second.pt"),
        ),
    )
    runner.submit_job(job)
    final = wait_terminal(runner, job.job_id)
    assert final.status == "failed"
    manifest = tmp_path / job.job_id / "artifacts.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))
    assert [Path(item["local_path"]).name for item in records] == ["first.pt"]


def test_directory_artifacts_keep_individual_remote_paths(tmp_path: Path) -> None:
    client = FakeClient()

    def download_dir(sandbox_id, remote, destination):
        target = Path(destination)
        (target / "checkpoints").mkdir(parents=True, exist_ok=True)
        (target / "checkpoints" / "final.pt").write_bytes(b"checkpoint")
        (target / "cloud_result.json").write_text('{"experiment_id": "exp-1"}', encoding="utf-8")

    client.sandboxes.download_dir = download_dir
    runner = SandcoveryRunner(client=client, artifact_root=tmp_path)
    job = CloudJob(
        name="directory-artifacts",
        command="python3 -u train.py",
        config=CloudResourceConfig(cost_confirmed=True),
        artifacts=(CloudArtifact("/workspace/artifacts", is_directory=True),),
    )
    runner.submit_job(job)
    assert wait_terminal(runner, job.job_id).status == "completed"

    records = json.loads((tmp_path / job.job_id / "artifacts.json").read_text(encoding="utf-8"))
    assert {item["remote_path"] for item in records} == {
        "/workspace/artifacts/checkpoints/final.pt",
        "/workspace/artifacts/cloud_result.json",
    }


def test_confirmation_details_are_required_before_create() -> None:
    client = FakeClient()
    runner = SandcoveryRunner(client=client)
    preview = runner.preview_job(make_job(cost_confirmed=False))
    assert preview["route"] == "sandworm/2x4"
    assert client.sandboxes.created == []
    with pytest.raises(CloudConfirmationRequired) as caught:
        runner.submit_job(make_job(cost_confirmed=False))

    details = caught.value.details
    assert details["provider"] == "fake-provider"
    assert details["payer"] == "vcpu_hours"
    assert details["sandbox_size"] == "2x4"
    assert details["ttl_seconds"] == 600
    assert details["estimated_vcpu_hours"] == pytest.approx(2 * 600 / 3600)
    assert details["potential_cost_usd"] == 0.0
    assert details["quota_verified"] is True
    assert client.sandboxes.created == []


def test_paid_preview_uses_worst_case_candidate_cost() -> None:
    client = FakeClient(payer="credits")
    client.usage.estimate = lambda **spec: SimpleNamespace(
        data=[
            SimpleNamespace(
                slug=spec["slug"],
                provider="provider-a",
                payer=["credits"],
                capacity=["sandcovery"],
                ttl_micro_usd=500_000,
            ),
            SimpleNamespace(
                slug=spec["slug"],
                provider="provider-b",
                payer=["credits"],
                capacity=["sandcovery"],
                ttl_micro_usd=1_500_000,
            ),
        ]
    )
    runner = SandcoveryRunner(client=client, limits=CloudLimits(max_budget_usd=10))
    details = runner.preview_job(make_job(free_hours_only=False, allow_paid=True, budget_usd=2.0))
    assert details["potential_cost_usd"] == 1.5
    assert details["providers"] == ["provider-a", "provider-b"]
    assert len(details["candidates"]) == 2
    assert client.sandboxes.created == []


def test_unreadable_free_quota_fails_closed_even_with_confirmation() -> None:
    client = FakeClient()

    def fail_balance():
        raise ProviderError("forbidden", "billing is not available")

    client.billing.balance = fail_balance
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudQuotaError):
        runner.submit_job(make_job(cost_confirmed=True))
    assert client.sandboxes.created == []


def test_free_estimate_with_paid_payer_fails_closed() -> None:
    client = FakeClient()
    client.usage.estimate = lambda **spec: SimpleNamespace(
        data=[
            SimpleNamespace(
                slug=spec["slug"],
                provider="fake-provider",
                payer=["vcpu_hours"],
                capacity=["free"],
                ttl_micro_usd=0,
            ),
            SimpleNamespace(
                slug=spec["slug"],
                provider="fake-provider",
                payer=["credits"],
                capacity=["sandcovery"],
                ttl_micro_usd=500_000,
            ),
        ]
    )
    runner = SandcoveryRunner(client=client)
    with pytest.raises(CloudQuotaError):
        runner.submit_job(make_job(cost_confirmed=True))
    assert client.sandboxes.created == []


def test_unconfirmed_personal_payer_is_not_selected() -> None:
    client = FakeClient(payer="own")
    runner = SandcoveryRunner(client=client, limits=CloudLimits(max_budget_usd=10))
    with pytest.raises(CloudConfirmationRequired):
        runner.submit_job(make_job(free_hours_only=False, allow_paid=True, budget_usd=1.0))
    assert client.sandboxes.created == []


def test_creating_sandbox_is_not_executed_before_running() -> None:
    client = FakeClient()
    original_create = client.sandboxes.create
    original_get = client.sandboxes.get

    def create(**kwargs):
        sandbox = original_create(**kwargs)
        sandbox.status = "creating"
        sandbox.provider = None
        return sandbox

    def get(sandbox_id):
        sandbox = original_get(sandbox_id)
        sandbox.status = "running"
        sandbox.provider = "fake-provider"
        return sandbox

    client.sandboxes.create = create
    client.sandboxes.get = get
    runner = SandcoveryRunner(client=client)
    job = make_job()
    runner.submit_job(job)
    assert wait_terminal(runner, job.job_id).status == "completed"
    assert client.sandboxes.commands


def test_free_route_rejects_undocumented_resource_combinations() -> None:
    for values in (
        {"sandbox_size": "4x8"},
        {"egress_mode": "allow_all"},
        {"ttl_seconds": 3601},
        {"provider_only": ["ec2"]},
    ):
        with pytest.raises(ValueError):
            CloudResourceConfig(**values)

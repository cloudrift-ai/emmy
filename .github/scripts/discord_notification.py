"""Post a compact, non-pinging nightly refresh, prior gate or model onboarding summary to Discord."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LOGGER = logging.getLogger(__name__)

SUCCESS_COLOR = 5_763_719
FAILURE_COLOR = 15_548_997
CANCELLED_COLOR = 16_705_372
NEUTRAL_COLOR = 9_807_270
FIELD_VALUE_LIMIT = 1024

LIFECYCLE_LABELS = {
    "maintained": "Maintained",
    "best-effort": "Best effort",
    "obsolete": "Obsolete",
    "onboarding": "Onboarding",
}


def _run_url(environment: Mapping[str, str]) -> str:
    return f"{environment['GITHUB_SERVER_URL']}/{environment['GITHUB_REPOSITORY']}/actions/runs/{environment['GITHUB_RUN_ID']}"


def _pull_request_field(environment: Mapping[str, str]) -> dict[str, Any] | None:
    number = environment.get("PR_NUMBER", "")
    if not number.isdigit():
        return None
    url = f"{environment['GITHUB_SERVER_URL']}/{environment['GITHUB_REPOSITORY']}/pull/{number}"
    return {"name": "Rolling PR", "value": f"[#{number}]({url})", "inline": True}


def _line_fields(name: str, lines: list[str]) -> list[dict[str, Any]]:
    fields = []
    chunk = []
    length = 0
    for line in lines:
        added = len(line) + (1 if chunk else 0)
        if chunk and length + added > FIELD_VALUE_LIMIT:
            fields.append({"name": name if not fields else f"{name} (continued)", "value": "\n".join(chunk), "inline": False})
            chunk = []
            length = 0
        chunk.append(line[:FIELD_VALUE_LIMIT])
        length += len(chunk[-1]) + (1 if len(chunk) > 1 else 0)
    if chunk:
        fields.append({"name": name if not fields else f"{name} (continued)", "value": "\n".join(chunk), "inline": False})
    return fields


def _modified_model_fields(raw_changes: str) -> list[dict[str, Any]]:
    if not raw_changes:
        return [{"name": "Modified models", "value": "None; the lifecycle review produced no recipe changes.", "inline": False}]
    try:
        changes = json.loads(raw_changes)
    except json.JSONDecodeError:
        changes = None
    if not isinstance(changes, list):
        return [{"name": "Modified models", "value": "Summary unavailable; open the rolling PR for the diff.", "inline": False}]
    if not changes:
        return [{"name": "Modified models", "value": "None; the lifecycle review produced no recipe changes.", "inline": False}]

    grouped = {lifecycle: [] for lifecycle in LIFECYCLE_LABELS}
    for change in changes:
        if not isinstance(change, dict):
            continue
        model_id = change.get("model_id")
        lifecycle = change.get("lifecycle")
        if isinstance(model_id, str) and lifecycle in grouped:
            heat = change.get("heat")
            heat_suffix = f" · heat **{heat}**" if isinstance(heat, int) and not isinstance(heat, bool) else ""
            grouped[lifecycle].append(f"• `{model_id}`{heat_suffix}")

    fields = []
    for lifecycle, label in LIFECYCLE_LABELS.items():
        if grouped[lifecycle]:
            fields.extend(_line_fields(label, grouped[lifecycle]))
    return fields or [{"name": "Modified models", "value": "Summary unavailable; open the rolling PR for the diff.", "inline": False}]


def _onboard_summary(environment: Mapping[str, str]) -> tuple[str, str, int, list[dict[str, Any]]]:
    result = environment.get("WORKFLOW_RESULT", "failure")
    selected = environment.get("SELECTED", "")
    mode = environment.get("ONBOARD_MODE", "")
    model_id = environment.get("MODEL_ID") or "Automatic selection"
    gpu = environment.get("TARGET_GPU") or "Automatic selection"
    gpu_count = environment.get("TARGET_GPU_COUNT", "")
    target = f"{gpu} x{gpu_count}" if gpu_count else gpu

    if result == "success" and selected == "false":
        title = "No eligible model deployment"
        description = "The nightly selector found no onboarding or maintained recipe with available hardware."
        color = NEUTRAL_COLOR
    elif result == "success":
        operation = "verification" if mode == "verification" else "onboarding"
        title = f"Model {operation} completed"
        description = "The model lifecycle artifacts were pushed and the rolling pull request was updated."
        color = SUCCESS_COLOR
    elif result == "cancelled":
        title = "Model onboarding workflow cancelled"
        description = "The model lifecycle workflow was cancelled before it completed."
        color = CANCELLED_COLOR
    elif environment.get("FAILURE_KIND") == "regression":
        title = "Model regression needs attention"
        description = "A previously qualified behavior regressed and the onboarding agent could not restore it."
        color = FAILURE_COLOR
    else:
        operation = f" {mode}" if mode else ""
        title = f"Model{operation} failed"
        description = "The model lifecycle workflow failed. Open the run for the failing step and logs."
        color = FAILURE_COLOR

    fields: list[dict[str, Any]] = [
        {"name": "Model", "value": f"`{model_id[:1000]}`", "inline": False},
        {"name": "Target", "value": f"`{target[:1000]}`", "inline": False},
    ]
    deployment_summary = environment.get("DEPLOYMENT_SUMMARY", "").strip()
    performance_summary = environment.get("PERFORMANCE_SUMMARY", "").strip()
    if result == "success" and selected != "false":
        if deployment_summary:
            fields.append({"name": "Deployment", "value": deployment_summary[:FIELD_VALUE_LIMIT], "inline": False})
        if performance_summary:
            fields.append({"name": "Performance", "value": performance_summary[:FIELD_VALUE_LIMIT], "inline": False})
    failure_summary = environment.get("FAILURE_SUMMARY", "").strip()
    if result not in {"success", "cancelled"} and failure_summary:
        label = "Regression" if environment.get("FAILURE_KIND") == "regression" else "Failure"
        fields.append({"name": label, "value": failure_summary[:FIELD_VALUE_LIMIT], "inline": False})
    if mode:
        fields.append({"name": "Mode", "value": f"`{mode[:1000]}`", "inline": True})
    return title, description, color, fields


def _job_status(result: str, success: str) -> str:
    if result == "success":
        return success
    if result == "cancelled":
        return "Cancelled."
    if result == "skipped":
        return "Skipped."
    return "Failed; open the run for the failing step and logs."


def _nightly_summary(environment: Mapping[str, str]) -> tuple[str, str, int, list[dict[str, Any]]]:
    jobs = ("DURATIONS", "DISCOVER", "GAPS", "FILL", "GOLDENS", "CANDIDATES")
    results = {job: environment.get(f"{job}_RESULT", "") for job in jobs}
    if "cancelled" in results.values():
        title = "Nightly refresh cancelled"
        description = "The nightly refresh was cancelled before every job completed."
        color = CANCELLED_COLOR
    elif all(result == "success" for result in results.values()):
        title = "Nightly refresh completed"
        description = (
            "CPU test durations and the recipe lifecycle were refreshed on main; "
            "the compiler gaps were listed, every card's goldens held, the hardware goldens filled "
            "and the candidate files pruned."
        )
        color = SUCCESS_COLOR
    else:
        title = "Nightly refresh failed"
        description = "A nightly refresh job failed. Open the run for the failing step and logs."
        color = FAILURE_COLOR

    durations = "Updated on main." if environment.get("DURATIONS_UPDATED") == "true" else "No change on main."
    fields = [{"name": "CPU test durations", "value": _job_status(results["DURATIONS"], durations), "inline": False}]
    gaps = environment.get("COMPILER_GAPS", "").strip() if results["GAPS"] == "success" else ""
    value = gaps or _job_status(results["GAPS"], "No listing reported; open the run.")
    fields.append({"name": "Compiler gaps", "value": value[:FIELD_VALUE_LIMIT], "inline": False})
    # A failed fill can still have committed what it measured, so its own summary leads the job result.
    fill = environment.get("GOLDEN_FILL", "").strip()
    status = _job_status(results["FILL"], "")
    value = fill if results["FILL"] == "success" else " ".join(part for part in (status, fill) if part)
    fields.append({"name": "Golden fill", "value": (value or "No fill reported; open the run.")[:FIELD_VALUE_LIMIT], "inline": False})
    fields.append({"name": "Other cards' goldens", "value": _job_status(results["GOLDENS"], "Held."), "inline": False})
    realized = environment.get("CANDIDATES_REALIZED", "").strip() if results["CANDIDATES"] == "success" else ""
    value = realized or _job_status(results["CANDIDATES"], "No report; open the run.")
    fields.append({"name": "Candidate files", "value": value[:FIELD_VALUE_LIMIT], "inline": False})
    if results["DISCOVER"] == "success":
        fields.extend(_modified_model_fields(environment.get("MODIFIED_MODELS", "")))
    else:
        # An unfinished agent reports how far it got; the job result alone says only that it stopped.
        value = _job_status(results["DISCOVER"], "")
        if partial := environment.get("DISCOVER_PARTIAL", "").strip():
            value = f"{value} {partial}"
        fields.append({"name": "Modified models", "value": value[:FIELD_VALUE_LIMIT], "inline": False})
    return title, description, color, fields


def _prior_summary(environment: Mapping[str, str]) -> tuple[str, str, int, list[dict[str, Any]]]:
    """The prior gate's message: its one-line summary under the job's result. A red gate fails the job."""
    result = environment.get("WORKFLOW_RESULT", "")
    description = environment.get("PRIOR_GATE", "").strip() or "No gate report; open the run."
    if result == "success":
        return "Prior reproduction gate held", description, SUCCESS_COLOR, []
    if result == "cancelled":
        return "Prior reproduction gate cancelled", description, CANCELLED_COLOR, []
    return "Prior reproduction gate red", description, FAILURE_COLOR, []


def build_payload(environment: Mapping[str, str], *, now: datetime | None = None) -> dict[str, Any]:
    """Build the Discord webhook body from a GitHub Actions environment."""
    workflow_kind = environment.get("WORKFLOW_KIND", "")
    if workflow_kind == "onboard":
        title, description, color, fields = _onboard_summary(environment)
    elif workflow_kind == "nightly":
        title, description, color, fields = _nightly_summary(environment)
    elif workflow_kind == "prior":
        title, description, color, fields = _prior_summary(environment)
    else:
        raise ValueError(f"Unsupported WORKFLOW_KIND: {workflow_kind!r}")

    pull_request = _pull_request_field(environment)
    if pull_request is not None:
        fields.append(pull_request)
    timestamp = now or datetime.now(UTC)
    payload = {
        "username": "Emmy Robots",
        "allowed_mentions": {"parse": []},
        "embeds": [
            {
                "title": title,
                "url": _run_url(environment),
                "description": description,
                "color": color,
                "fields": fields,
                "footer": {"text": f"{environment['GITHUB_REPOSITORY']} · run {environment['GITHUB_RUN_ID']}"},
                "timestamp": timestamp.astimezone(UTC).isoformat(),
            }
        ],
    }
    if workflow_kind == "onboard" and environment.get("WORKFLOW_RESULT") == "failure" and environment.get("FAILURE_KIND") == "regression":
        payload["content"] = "🚨 **Model regression needs attention**"
    return payload


def send_notification(
    webhook_url: str,
    payload: Mapping[str, Any],
    *,
    opener: Callable[..., Any] = urlopen,
    sleeper: Callable[[float], None] = time.sleep,
) -> bool:
    """Send a webhook payload, retrying transient delivery failures three times."""
    separator = "&" if "?" in webhook_url else "?"
    request = Request(
        f"{webhook_url}{separator}wait=true",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "emmy-github-actions"},
        method="POST",
    )
    for attempt in range(1, 4):
        try:
            with opener(request, timeout=15) as response:
                response.read()
                if response.status != 200:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
            return True
        except (HTTPError, URLError, TimeoutError, RuntimeError) as error:
            if attempt == 3:
                LOGGER.warning(
                    "::warning::Discord notification failed after three attempts: %s",
                    type(error).__name__,
                )
                return False
            sleeper(attempt)
    return False


def main(environment: Mapping[str, str] | None = None) -> int:
    """Send the configured notification without making its workflow fail."""
    values = os.environ if environment is None else environment
    webhook_url = values.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        LOGGER.warning("::warning::DISCORD_EMMY_ROBOTS_WEBHOOK_URL is not configured; skipping Discord notification")
        return 0
    if send_notification(webhook_url, build_payload(values)):
        LOGGER.info("Discord notification delivered")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())

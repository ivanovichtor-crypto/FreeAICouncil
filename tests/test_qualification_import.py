import asyncio
import json
import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

from app.ai import AIError
from app.config import (
    ModelIdentityEntry,
    ModelRouteCapabilities,
    Settings,
)
from app.qualification.cli import main
from app.qualification.importer import (
    ReportImportError,
    apply_import_plan,
    build_import_plan,
    load_report,
)
from app.qualification.inventory import select_fixed_route
from app.qualification.report import report_json
from app.qualification.runner import run_probe
from test_qualification_cli import FIXED_AT, FakeProbeClient


ROUTE = ("groq", "openai/gpt-oss-20b")
OTHER_ROUTE = ("openrouter", "google/gemma-4-31b-it:free")
CANONICAL = "canonical/groq-gpt-oss-20b"


def partial_settings(*, canonical=CANONICAL, with_other=False, missing_caps=False):
    catalog = (
        ModelIdentityEntry(
            provider=ROUTE[0],
            model=ROUTE[1],
            canonical_id=canonical,
            source="fixture identity evidence",
        ),
    )
    capabilities = []
    if not missing_caps:
        capabilities.append(ModelRouteCapabilities(
            provider=ROUTE[0],
            model=ROUTE[1],
            context_window=100_000,
            max_output_tokens=10_000,
            source="fixture capability evidence",
        ))
    if with_other:
        capabilities.append(ModelRouteCapabilities(
            provider=OTHER_ROUTE[0],
            model=OTHER_ROUTE[1],
            context_window=200_000,
            max_output_tokens=20_000,
            source="other fixture capability evidence",
        ))
    return Settings(
        _env_file=None,
        groq_api_key="SECRET_GROQ_KEY",
        openrouter_api_key="SECRET_OPENROUTER_KEY",
        model_identity_catalog=catalog,
        model_route_capabilities=tuple(capabilities),
    )


def make_report(settings, outcomes=None):
    entry = select_fixed_route(
        settings, provider=ROUTE[0], model=ROUTE[1]
    )
    return asyncio.run(run_probe(
        settings,
        entry,
        FakeProbeClient(outcomes),
        created_at=FIXED_AT,
    ))


def write_report(tmp_path, report):
    path = tmp_path / "report.json"
    path.write_text(report_json(report), encoding="utf-8")
    return path


def write_env(tmp_path, settings, *, name=".env"):
    capabilities = [
        capability.model_dump(mode="json")
        for capability in settings.model_route_capabilities
    ]
    path = tmp_path / name
    path.write_text(
        "# keep this comment\n"
        "GROQ_API_KEY=SECRET_GROQ_KEY\n"
        "UNRELATED_SETTING=keep-me\n"
        "MODEL_IDENTITY_CATALOG='[{\"keep\":\"unchanged\"}]'\n"
        f"MODEL_ROUTE_CAPABILITIES='{json.dumps(capabilities)}'\n"
        "TRAILING_SETTING=still-here\n",
        encoding="utf-8",
    )
    return path


def updated_settings(settings, env_path):
    values = dotenv_values(env_path, interpolate=False)
    capabilities = json.loads(values["MODEL_ROUTE_CAPABILITIES"])
    return Settings(
        _env_file=None,
        groq_api_key="SECRET_GROQ_KEY",
        openrouter_api_key="SECRET_OPENROUTER_KEY",
        model_identity_catalog=settings.model_identity_catalog,
        model_route_capabilities=tuple(capabilities),
    )


def test_import_preview_apply_updates_only_allowed_fields_and_qualifies(
    monkeypatch, capsys, tmp_path
):
    settings = partial_settings(with_other=True)
    report = make_report(settings)
    report_path = write_report(tmp_path, report)
    env_path = write_env(tmp_path, settings)
    original_env = env_path.read_text(encoding="utf-8")
    replacements = []
    real_replace = os.replace

    def record_replace(source, destination):
        replacements.append((source, destination))
        return real_replace(source, destination)

    monkeypatch.setattr(
        "app.qualification.importer.os.replace", record_replace
    )

    assert main(
        [
            "import",
            str(report_path),
            "--config",
            str(env_path),
        ],
        settings=settings,
    ) == 0
    captured = capsys.readouterr()
    preview = json.loads(captured.out)
    assert preview["mode"] == "import"
    assert preview["applied"] is False
    assert preview["changes"]
    assert {change["field"] for change in preview["changes"]} == {
        "reported_identities", "input_calibration"
    }
    identity_change = next(
        change for change in preview["changes"]
        if change["field"] == "reported_identities"
    )
    assert identity_change["old"] == []
    assert identity_change["new"][0]["evidence_kind"] == "live_verified"
    assert identity_change["new"][0]["configuration_fingerprint"] == report.fingerprint
    calibration_change = next(
        change for change in preview["changes"]
        if change["field"] == "input_calibration"
    )
    assert calibration_change["old"] is None
    assert calibration_change["new"]["allowance_tokens"] == 7
    assert "old:" in captured.err and "new:" in captured.err
    assert env_path.read_text(encoding="utf-8") == original_env
    assert replacements == []

    assert main(
        [
            "import",
            "--report",
            str(report_path),
            "--config",
            str(env_path),
            "--apply",
        ],
        settings=settings,
    ) == 0
    captured = capsys.readouterr()
    applied = json.loads(captured.out)
    assert "old:" in captured.err and "new:" in captured.err
    assert applied["applied"] is True
    assert len(replacements) == 1
    assert Path(replacements[0][1]) == env_path
    assert list(tmp_path.glob(".env.*.tmp")) == []

    text = env_path.read_text(encoding="utf-8")
    assert "# keep this comment" in text
    assert "GROQ_API_KEY=SECRET_GROQ_KEY" in text
    assert "UNRELATED_SETTING=keep-me" in text
    assert "TRAILING_SETTING=still-here" in text
    assert (
        "MODEL_IDENTITY_CATALOG='[{\"keep\":\"unchanged\"}]'"
        in text
    )
    values = json.loads(
        dotenv_values(env_path, interpolate=False)["MODEL_ROUTE_CAPABILITIES"]
    )
    assert len(values) == 2
    by_route = {
        (item["provider"], item["model"]): item for item in values
    }
    updated = by_route[ROUTE]
    assert updated["context_window"] == 100_000
    assert updated["max_output_tokens"] == 10_000
    assert updated["source"] == "fixture capability evidence"
    assert updated["reported_identities"][0]["evidence_kind"] == "live_verified"
    assert updated["reported_identities"][0]["provider"] == ROUTE[0]
    assert updated["reported_identities"][0]["model"] == ROUTE[1]
    assert updated["input_calibration"]["allowance_tokens"] == 7
    assert updated["input_calibration"]["configuration_fingerprint"] == (
        report.fingerprint
    )
    other = by_route[OTHER_ROUTE]
    original_other = settings.route_capability_for(*OTHER_ROUTE).model_dump(
        mode="json"
    )
    assert other == original_other
    reloaded = updated_settings(settings, env_path)
    qualification = reloaded.qualify_route(select_fixed_route(
        reloaded, provider=ROUTE[0], model=ROUTE[1]
    ).route)
    assert qualification.qualified is True


def test_import_interactive_confirmation_decline_and_accept(
    monkeypatch, capsys, tmp_path
):
    settings = partial_settings()
    report_path = write_report(tmp_path, make_report(settings))
    env_path = write_env(tmp_path, settings)
    original = env_path.read_text(encoding="utf-8")

    monkeypatch.setattr("builtins.input", lambda: "n")
    assert main(
        ["import", str(report_path), "--config", str(env_path)],
        settings=settings,
    ) == 0
    declined = json.loads(capsys.readouterr().out)
    assert declined["applied"] is False
    assert env_path.read_text(encoding="utf-8") == original

    def raise_eof():
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    assert main(
        ["import", str(report_path), "--config", str(env_path)],
        settings=settings,
    ) == 0
    assert json.loads(capsys.readouterr().out)["applied"] is False
    assert env_path.read_text(encoding="utf-8") == original

    monkeypatch.setattr("builtins.input", lambda: "y")
    assert main(
        ["import", str(report_path), "--config", str(env_path)],
        settings=settings,
    ) == 0
    accepted = json.loads(capsys.readouterr().out)
    assert accepted["applied"] is True
    assert env_path.read_text(encoding="utf-8") != original


def test_import_rejects_damaged_and_unsupported_reports_without_changes(
    capsys, tmp_path
):
    settings = partial_settings()
    report_path = write_report(tmp_path, make_report(settings))
    env_path = write_env(tmp_path, settings)
    original = env_path.read_text(encoding="utf-8")

    report_path.write_text("{broken json", encoding="utf-8")
    assert main(
        ["import", str(report_path), "--config", str(env_path), "--apply"],
        settings=settings,
    ) == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    payload = json.loads(report_json(make_report(settings)))
    payload["schema_version"] = 1
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(
        ["import", str(report_path), "--config", str(env_path), "--apply"],
        settings=settings,
    ) == 1
    assert "unsupported report schema version" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    payload = json.loads(report_json(make_report(settings)))
    del payload["identity"]
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(
        ["import", str(report_path), "--config", str(env_path), "--apply"],
        settings=settings,
    ) == 1
    assert "invalid report format" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    report_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ReportImportError, match="object"):
        load_report(report_path)


def test_import_rejects_unsuccessful_stale_and_incompatible_reports(
    capsys, tmp_path
):
    settings = partial_settings()
    env_path = write_env(tmp_path, settings)
    original = env_path.read_text(encoding="utf-8")

    incomplete = make_report(
        settings,
        {0: AIError("timeout", "fixture failure")},
    )
    incomplete_path = write_report(tmp_path, incomplete)
    assert main(
        [
            "import", str(incomplete_path),
            "--config", str(env_path), "--apply",
        ],
        settings=settings,
    ) == 1
    assert "not successful" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    report = make_report(settings)
    stale = report.model_dump(mode="json")
    stale_fingerprint = "a" * 64
    stale["fingerprint"] = stale_fingerprint
    stale["fingerprint_after"] = stale_fingerprint
    stale["calibration"]["configuration_fingerprint"] = stale_fingerprint
    stale["manual_import"]["reported_identity"]["configuration_fingerprint"] = (
        stale_fingerprint
    )
    stale["manual_import"]["input_calibration"]["configuration_fingerprint"] = (
        stale_fingerprint
    )
    stale_path = tmp_path / "stale.json"
    stale_path.write_text(json.dumps(stale), encoding="utf-8")
    assert main(
        [
            "import", str(stale_path),
            "--config", str(env_path), "--apply",
        ],
        settings=settings,
    ) == 1
    assert "fingerprint does not match" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    report_path = write_report(tmp_path, report)
    different_catalog = partial_settings(canonical="canonical/other")
    assert main(
        [
            "import", str(report_path),
            "--config", str(env_path), "--apply",
        ],
        settings=different_catalog,
    ) == 1
    assert "canonical identity does not match" in capsys.readouterr().err
    assert env_path.read_text(encoding="utf-8") == original

    missing_caps = partial_settings(missing_caps=True)
    with pytest.raises(ReportImportError, match="capability"):
        build_import_plan(report, missing_caps)


def test_import_reports_no_changes_and_skips_rewrite(capsys, tmp_path):
    settings = partial_settings()
    report = make_report(settings)
    report_path = write_report(tmp_path, report)
    env_path = write_env(tmp_path, settings)
    assert main(
        ["import", str(report_path), "--config", str(env_path), "--apply"],
        settings=settings,
    ) == 0
    capsys.readouterr()

    current = updated_settings(settings, env_path)
    before = env_path.read_text(encoding="utf-8")
    assert main(
        ["import", str(report_path), "--config", str(env_path), "--apply"],
        settings=current,
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is False
    assert payload["changes"] == []
    assert env_path.read_text(encoding="utf-8") == before


def test_import_missing_or_non_file_config_is_rejected_without_creation(
    capsys, tmp_path
):
    settings = partial_settings()
    report_path = write_report(tmp_path, make_report(settings))
    missing = tmp_path / "missing.env"
    assert main(
        ["import", str(report_path), "--config", str(missing), "--apply"],
        settings=settings,
    ) == 1
    assert "configuration file does not exist" in capsys.readouterr().err
    assert not missing.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    directory = tmp_path / "config-dir"
    directory.mkdir()
    assert main(
        ["import", str(report_path), "--config", str(directory), "--apply"],
        settings=settings,
    ) == 1
    assert "not a regular file" in capsys.readouterr().err


def test_report_requires_existing_file_and_import_needs_single_report_path(
    capsys, tmp_path
):
    settings = partial_settings()
    report_path = write_report(tmp_path, make_report(settings))
    env_path = write_env(tmp_path, settings)

    assert main(
        [
            "import", str(report_path), "--report", str(report_path),
            "--config", str(env_path),
        ],
        settings=settings,
    ) == 2
    assert "not both" in capsys.readouterr().err

    assert main(
        ["import", "--config", str(env_path)],
        settings=settings,
    ) == 2
    assert "requires one" in capsys.readouterr().err

    assert main(
        [
            "import", str(tmp_path / "missing.json"),
            "--config", str(env_path),
        ],
        settings=settings,
    ) == 1
    assert "does not exist" in capsys.readouterr().err

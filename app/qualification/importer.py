"""Import successful qualification evidence into route configuration.

The importer reads one closed Stage 6.8 qualification report, verifies that it
still matches the current fixed route configuration, and changes only the
route-capability evidence fields ``reported_identities`` and
``input_calibration``.  All other ``.env`` settings and route entries are
preserved.  Applying writes a same-directory temporary file and atomically
replaces the configuration with :func:`os.replace`.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import ValidationError

from app import fingerprint as route_fingerprint
from app.config import ModelRoute, ModelRouteCapabilities, Settings

from .inventory import build_inventory, dynamic_routes
from .models import QualificationReport, REPORT_SCHEMA_VERSION

DEFAULT_CONFIG_PATH = Path(".env")
CAPABILITIES_ENV_KEY = "MODEL_ROUTE_CAPABILITIES"
ALLOWED_FIELDS = ("reported_identities", "input_calibration")

_LEADING_BLANK_LINES = re.compile(r"^(?:[ \t]*(?:\r?\n))*")


class ReportImportError(ValueError):
    """A report or configuration could not be imported safely."""


@dataclass(frozen=True)
class FieldChange:
    field: str
    old: Any
    new: Any

    def public(self, route_key: str) -> dict:
        return {
            "field": self.field,
            "path": f"{CAPABILITIES_ENV_KEY}[{route_key}].{self.field}",
            "old": self.old,
            "new": self.new,
        }


@dataclass(frozen=True)
class ImportPlan:
    report: QualificationReport
    route: ModelRoute
    changes: tuple[FieldChange, ...]
    new_capability: dict
    updated_capabilities: tuple[dict, ...]

    @property
    def route_key(self):
        return f"{self.route.provider}/{self.route.model}"


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON number {value}")


def load_report(path) -> QualificationReport:
    """Read, strictly parse and validate one qualification report file."""
    report_path = Path(path)
    try:
        text = report_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ReportImportError("report file does not exist") from exc
    except IsADirectoryError as exc:
        raise ReportImportError("report path is a directory") from exc
    except PermissionError as exc:
        raise ReportImportError("report file is not readable") from exc
    except UnicodeDecodeError as exc:
        raise ReportImportError("report is not valid UTF-8 JSON") from exc
    except OSError as exc:
        raise ReportImportError(
            f"report file could not be read ({type(exc).__name__})"
        ) from exc

    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ReportImportError(
            f"report is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from exc
    except ValueError as exc:
        raise ReportImportError(f"report is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ReportImportError("report JSON must be an object")
    if "schema_version" not in data:
        raise ReportImportError("report is missing schema_version")
    version = data.get("schema_version")
    if type(version) is not int or version != REPORT_SCHEMA_VERSION:
        raise ReportImportError(
            f"unsupported report schema version {version!r}; "
            f"expected {REPORT_SCHEMA_VERSION}"
        )

    try:
        return QualificationReport.model_validate_json(text)
    except ValidationError as exc:
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            message = str(first.get("msg", "invalid value"))[:200]
            detail = f"{location}: {message}" if location else message
        else:
            detail = "invalid report structure"
        raise ReportImportError(f"invalid report format ({detail})") from exc


def _find_fixed_route(settings: Settings, provider: str, model: str) -> ModelRoute:
    for entry in build_inventory(settings):
        if (entry.route.provider, entry.route.model) == (provider, model):
            return entry.route
    for route in dynamic_routes(settings):
        if (route.provider, route.model) == (provider, model):
            raise ReportImportError(
                "report route is a dynamic route and cannot be imported"
            )
    raise ReportImportError("report route is not a configured fixed route")


def _require_successful_report(report: QualificationReport) -> None:
    manual = report.manual_import
    if (report.result != "pending_manual_review"
            or manual.status != "ready_for_review"):
        raise ReportImportError(
            f"report qualification was not successful (result: {report.result})"
        )
    if not report.fingerprint_valid:
        raise ReportImportError("report fingerprint is not valid")
    if not report.identity.verified:
        raise ReportImportError("report identity is not verified")
    if report.calibration.status != "measured":
        raise ReportImportError("report calibration is not measured")
    if manual.reported_identity is None or manual.input_calibration is None:
        raise ReportImportError(
            "report does not contain importable identity and calibration evidence"
        )


def build_import_plan(
    report: QualificationReport,
    settings: Settings,
) -> ImportPlan:
    """Validate compatibility and compute the allowed configuration diff."""
    _require_successful_report(report)
    route = _find_fixed_route(
        settings, report.route.provider, report.route.model
    )
    if report.probe_suite_version != route_fingerprint.current_probe_suite_version():
        raise ReportImportError(
            "report probe suite version does not match the current configuration"
        )
    try:
        current_fingerprint = settings.configuration_fingerprint_for(route)
    except route_fingerprint.FingerprintUnavailable as exc:
        raise ReportImportError(
            "current route configuration fingerprint is unavailable"
        ) from exc
    if report.fingerprint != current_fingerprint:
        raise ReportImportError(
            "report fingerprint does not match the current route configuration"
        )

    canonical_id = settings.confirmed_canonical_id(route.provider, route.model)
    if canonical_id is None:
        raise ReportImportError(
            "current configuration does not confirm the report route identity"
        )
    if report.identity.canonical_model_id != canonical_id:
        raise ReportImportError(
            "report canonical identity does not match the current route configuration"
        )
    manual = report.manual_import
    reported = manual.reported_identity
    reported_canonical = settings.confirmed_canonical_id(
        reported.provider, reported.model
    )
    if reported_canonical != canonical_id:
        raise ReportImportError(
            "current identity catalog does not confirm the reported identity"
        )

    current = settings.route_capability_for(route.provider, route.model)
    if current is None:
        raise ReportImportError(
            "current route capability configuration is missing"
        )
    if (manual.context_window != current.context_window
            or manual.max_output_tokens != current.max_output_tokens):
        raise ReportImportError(
            "report capability values do not match the current route configuration"
        )

    old_capability = current.model_dump(mode="json")
    proposed = copy.deepcopy(old_capability)
    identities = list(proposed.get("reported_identities") or [])
    identity = {
        "provider": reported.provider,
        "model": reported.model,
        "evidence_kind": reported.evidence_kind,
        "source": reported.source,
        "observed_at": reported.observed_at.isoformat().replace("+00:00", "Z"),
        "configuration_fingerprint": reported.configuration_fingerprint,
        "probe_suite_version": reported.probe_suite_version,
    }
    for index, existing in enumerate(identities):
        if (existing.get("provider"), existing.get("model")) == (
            identity["provider"], identity["model"]
        ):
            identities[index] = identity
            break
    else:
        identities.append(identity)
    proposed["reported_identities"] = identities
    calibration = manual.input_calibration
    proposed["input_calibration"] = {
        "allowance_tokens": calibration.allowance_tokens,
        "source": calibration.source,
        "observed_at": calibration.observed_at.isoformat().replace("+00:00", "Z"),
        "configuration_fingerprint": calibration.configuration_fingerprint,
        "probe_suite_version": calibration.probe_suite_version,
    }

    try:
        validated = ModelRouteCapabilities.model_validate(proposed)
    except ValidationError as exc:
        raise ReportImportError(
            "report evidence would produce an invalid route capability entry"
        ) from exc
    new_capability = validated.model_dump(mode="json")

    changes = []
    for field in ALLOWED_FIELDS:
        old_value = old_capability.get(field)
        new_value = new_capability.get(field)
        if field == "reported_identities":
            old_value = old_value or []
            new_value = new_value or []
        if old_value != new_value:
            changes.append(FieldChange(field=field, old=old_value, new=new_value))

    updated_capabilities = []
    found = False
    for capability in settings.model_route_capabilities:
        if (capability.provider, capability.model) == (
            route.provider, route.model
        ):
            updated_capabilities.append(copy.deepcopy(new_capability))
            found = True
        else:
            updated_capabilities.append(capability.model_dump(mode="json"))
    if not found:
        raise ReportImportError(
            "current route capability configuration is missing"
        )

    return ImportPlan(
        report=report,
        route=route,
        changes=tuple(changes),
        new_capability=new_capability,
        updated_capabilities=tuple(updated_capabilities),
    )


def _quote_env_value(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _updated_env_text(text: str, key: str, value: str) -> str:
    text = text.removeprefix("\ufeff")
    newline = "\r\n" if "\r\n" in text else "\n"
    rendered = f"{key}={_quote_env_value(value)}"
    output = []
    replaced = False
    for binding in parse_stream(StringIO(text)):
        original = binding.original.string
        if binding.key == key:
            prefix = _LEADING_BLANK_LINES.match(original).group(0)
            ending = newline if original.endswith("\n") else ""
            output.append(prefix + rendered + ending)
            replaced = True
        else:
            output.append(original)
    result = "".join(output)
    if not replaced:
        if result and not result.endswith("\n"):
            result += newline
        result += rendered + newline
    return result


def _atomic_write_text(path: Path, content: str) -> None:
    parent = path.parent
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary_name, path.stat().st_mode)
        except OSError:
            pass
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _json_capabilities(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def _current_capabilities(text: str):
    try:
        values = dotenv_values(stream=StringIO(text), interpolate=False)
    except ValueError as exc:
        raise ReportImportError(
            "current configuration file could not be parsed"
        ) from exc
    raw = values.get(CAPABILITIES_ENV_KEY)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ReportImportError(
            "current MODEL_ROUTE_CAPABILITIES is not valid JSON"
        ) from exc
    if not isinstance(parsed, list):
        raise ReportImportError(
            "current MODEL_ROUTE_CAPABILITIES must be a JSON array"
        )
    return parsed


def _read_config_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError as exc:
        raise ReportImportError("configuration file does not exist") from exc
    except IsADirectoryError as exc:
        raise ReportImportError(
            "configuration path is not a regular file"
        ) from exc
    except UnicodeDecodeError as exc:
        raise ReportImportError(
            "configuration file is not valid UTF-8"
        ) from exc
    except OSError as exc:
        raise ReportImportError(
            f"configuration file could not be read ({type(exc).__name__})"
        ) from exc


def apply_import_plan(
    plan: ImportPlan,
    config_path=DEFAULT_CONFIG_PATH,
) -> bool:
    """Atomically update only allowed fields in the route configuration file."""
    if not plan.changes:
        return False
    path = Path(config_path)
    if not path.exists():
        raise ReportImportError("configuration file does not exist")
    if not path.is_file():
        raise ReportImportError("configuration path is not a regular file")
    existing_text = _read_config_text(path)
    updated = _current_capabilities(existing_text)
    if updated is None:
        updated = copy.deepcopy(list(plan.updated_capabilities))
    else:
        for entry in updated:
            if (isinstance(entry, dict)
                    and entry.get("provider") == plan.route.provider
                    and entry.get("model") == plan.route.model):
                for change in plan.changes:
                    entry[change.field] = copy.deepcopy(change.new)
                try:
                    ModelRouteCapabilities.model_validate(entry)
                except ValidationError as exc:
                    raise ReportImportError(
                        "updated route capability entry is invalid"
                    ) from exc
                break
        else:
            updated.append(copy.deepcopy(plan.new_capability))

    new_text = _updated_env_text(
        existing_text,
        CAPABILITIES_ENV_KEY,
        _json_capabilities(updated),
    )
    try:
        _atomic_write_text(path, new_text)
    except OSError as exc:
        raise ReportImportError(
            f"configuration file could not be written ({type(exc).__name__})"
        ) from exc
    return True


def import_payload(
    plan: ImportPlan,
    *,
    report_path,
    config_path,
    applied: bool,
) -> dict:
    return {
        "mode": "import",
        "report": str(report_path),
        "config": str(config_path),
        "route": {
            "provider": plan.route.provider,
            "model": plan.route.model,
            "route": plan.route_key,
        },
        "result": plan.report.result,
        "fingerprint": plan.report.fingerprint,
        "applied": bool(applied),
        "changes": [
            change.public(plan.route_key) for change in plan.changes
        ],
    }


def preview_text(
    plan: ImportPlan,
    *,
    report_path,
    config_path,
) -> str:
    lines = [
        f"Import preview for {plan.route_key}",
        f"Report: {report_path}",
        f"Configuration: {config_path}",
    ]
    if not plan.changes:
        lines.append("Changes: none")
        return "\n".join(lines)
    lines.append("Changes:")
    for change in plan.changes:
        lines.append(f"  {CAPABILITIES_ENV_KEY}[{plan.route_key}].{change.field}")
        lines.append(
            "    old: " + json.dumps(
                change.old, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        )
        lines.append(
            "    new: " + json.dumps(
                change.new, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        )
    return "\n".join(lines)

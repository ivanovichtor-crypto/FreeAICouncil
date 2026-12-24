"""Administrative CLI for Stage 6.8 route qualification evidence and Stage 6.9
import of successful reports into route configuration.

The CLI is deliberately outside the council lifecycle: list, dry-run and import
previews make no network calls, probe requires an explicit --live flag, and
output reports can only be written inside the confined qualification-reports/
directory.  Only the ``import`` command may edit the target .env file, and only
after interactive confirmation or an explicit --apply flag.
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from app import fingerprint as route_fingerprint
from app.ai import FreeLMClient
from app.config import Settings

from .importer import (
    DEFAULT_CONFIG_PATH,
    ReportImportError,
    apply_import_plan,
    build_import_plan,
    import_payload,
    load_report,
    preview_text,
)
from .inventory import (
    RouteSelectionError,
    build_inventory,
    dynamic_routes,
    select_fixed_route,
)
from .probe_suite import (
    OUTPUT_CAP_TOKENS,
    probe_cases,
    probe_suite_version,
    suite_public,
)
from .report import (
    OutputPathError,
    default_report_path,
    prepare_output_path,
    report_schema,
    resolve_output_path,
    write_report,
)
from .runner import run_probe


LIVE_WARNING = (
    "warning: live probe sends synthetic requests to {route}; external provider "
    "requests may consume free quota or incur charges. This is diagnostic "
    "evidence only and does not qualify or activate the route."
)


class CliError(Exception):
    """A controlled CLI failure with a non-secret message."""


class CliUsageError(CliError):
    """Invalid operator invocation, before any provider request."""


class _UniqueValueAction(argparse.Action):
    """Reject repeated deterministic option arguments instead of last-wins."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise CliUsageError(f"{option_string} may not be repeated")
        setattr(namespace, self.dest, values)


class _UniqueFlagAction(argparse.Action):
    """Reject repeated boolean flags instead of silently accepting them."""

    def __init__(self, option_strings, dest, **kwargs):
        kwargs.setdefault("default", False)
        kwargs["nargs"] = 0
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, False):
            raise CliUsageError(f"{option_string} may not be repeated")
        setattr(namespace, self.dest, True)


def _print_json(payload, stream=None):
    stream = stream or sys.stdout
    print(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        ),
        file=stream,
    )


def _settings_or_error(settings):
    if settings is not None:
        return settings
    try:
        return Settings()
    except Exception as exc:
        raise CliError(
            f"configuration could not be loaded ({type(exc).__name__})"
        ) from exc


def _selection_payload(entry):
    return {
        "provider": entry.route.provider,
        "model": entry.route.model,
        "route": entry.key,
        "slots": list(entry.slots),
        "qualified": entry.qualified,
        "canonical_id": entry.canonical_id,
        "reasons": list(entry.reasons),
    }


def _readiness_payload(settings):
    status = settings.readiness_status()
    assignments = []
    for assignment in status.assignments:
        route = assignment.route
        assignments.append({
            "slot": assignment.slot,
            "provider": route.provider,
            "model": route.model,
            "canonical_id": assignment.canonical_id,
        })
    return {
        "admission_ready": status.admission_ready,
        "complete_ready": status.complete_ready,
        "reason": status.reason,
        "missing_slots": list(status.missing_slots),
        "assignments": assignments,
    }


def _list_payload(settings):
    return {
        "mode": "list",
        "probe_suite_version": probe_suite_version(),
        "fixed_routes": [entry.public() for entry in build_inventory(settings)],
        "dynamic_routes_excluded": [
            {
                "provider": route.provider,
                "model": route.model,
                "route": f"{route.provider}/{route.model}",
                "reason": "dynamic_route",
            }
            for route in dynamic_routes(settings)
        ],
        "readiness": _readiness_payload(settings),
    }


def _output_path(args, entry):
    if args.output is not None:
        # Keep the raw CLI text so path syntax validation sees trailing
        # separators, trailing dots/spaces, and alternate separators.
        return args.output
    return default_report_path(entry.route.provider, entry.route.model)


def _output_error_message(exc):
    if isinstance(exc, FileExistsError):
        return "output file already exists (use --overwrite explicitly)"
    if isinstance(exc, OutputPathError):
        return str(exc)
    if isinstance(exc, IsADirectoryError):
        return "output path is a directory"
    return f"output path is not usable ({type(exc).__name__})"


def _fingerprint_or_error(settings, route):
    try:
        return settings.configuration_fingerprint_for(route)
    except route_fingerprint.FingerprintUnavailable as exc:
        raise CliError("configuration fingerprint unavailable") from exc


def _dry_run_payload(settings, entry, output_path, overwrite):
    route = entry.route
    fingerprint = _fingerprint_or_error(settings, route)
    try:
        roles = route_fingerprint.request_message_roles()
        temperature = route_fingerprint.request_temperature()
    except route_fingerprint.FingerprintUnavailable as exc:
        raise CliError("request format contract unavailable") from exc
    return {
        "mode": "dry-run",
        "route": _selection_payload(entry),
        "fingerprint": fingerprint,
        "probe_suite": suite_public(),
        "request": {
            "message_roles": roles,
            "temperature": temperature,
            "max_tokens": OUTPUT_CAP_TOKENS,
            "stream": False,
            "discovery": False,
            "pinned_model": route.model,
            "fallback": False,
        },
        "output": str(output_path),
        "output_exists": output_path.exists(),
        "overwrite": bool(overwrite),
        "live_requires_flag": "--live",
        "network_requests": 0,
        "warning": (
            "Dry run only: no provider request was made. A live probe requires "
            "--live and may consume provider quota or incur charges."
        ),
    }


def _probe_summary(report, output_path):
    return {
        "mode": "probe",
        "report_path": str(output_path),
        "result": report.result,
        "route": report.route.model_dump(mode="json"),
        "probe_suite_version": report.probe_suite_version,
        "fingerprint_valid": report.fingerprint_valid,
        "identity_verified": report.identity.verified,
        "calibration_status": report.calibration.status,
        "calibration_allowance_tokens": report.calibration.allowance_tokens,
        "manual_import_status": report.manual_import.status,
        "activation": report.activation,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m app.qualification",
        description=(
            "Gather Stage 6.8 fixed-route qualification evidence without "
            "activating routes or writing council history."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "list",
        help="list configured fixed routes and qualification state (no network)",
    )
    subparsers.add_parser(
        "schema",
        help="print the strict JSON report schema (no network)",
    )
    importer = subparsers.add_parser(
        "import",
        help=(
            "preview or apply a successful qualification report to route "
            "configuration (.env)"
        ),
    )
    importer.add_argument(
        "report_path",
        nargs="?",
        help="JSON qualification report path",
    )
    importer.add_argument(
        "--report",
        action=_UniqueValueAction,
        help="JSON qualification report path (alternative to positional path)",
    )
    importer.add_argument(
        "--apply",
        action=_UniqueFlagAction,
        help="apply without interactive confirmation",
    )
    importer.add_argument(
        "--config",
        "--env-file",
        action=_UniqueValueAction,
        dest="config",
        help="configuration file to update (default: .env)",
    )

    for command, help_text in (
        (
            "dry-run",
            "show one route, probes, fingerprint and destination (no network)",
        ),
        (
            "probe",
            "send synthetic probes to exactly one fixed route (requires --live)",
        ),
    ):
        child = subparsers.add_parser(command, help=help_text)
        child.add_argument(
            "--route",
            action=_UniqueValueAction,
            help="exact fixed route as provider/model",
        )
        child.add_argument(
            "--provider",
            action=_UniqueValueAction,
            help="fixed route provider",
        )
        child.add_argument(
            "--model",
            action=_UniqueValueAction,
            help="exact configured model id",
        )
        child.add_argument(
            "--output",
            action=_UniqueValueAction,
            help=(
                "JSON report destination inside qualification-reports/ "
                "(default: qualification-reports/...)"
            ),
        )
        child.add_argument(
            "--overwrite",
            action=_UniqueFlagAction,
            help="explicitly allow replacing an existing report file",
        )
        if command == "probe":
            child.add_argument(
                "--live",
                action=_UniqueFlagAction,
                help="required acknowledgement for external provider requests",
            )
    return parser


def _run_list(settings):
    _print_json(_list_payload(settings))
    return 0


def _run_dry_run(settings, args):
    entry = select_fixed_route(
        settings,
        route=args.route,
        provider=args.provider,
        model=args.model,
    )
    try:
        output_path = resolve_output_path(_output_path(args, entry))
    except (OutputPathError, OSError) as exc:
        raise CliUsageError(_output_error_message(exc)) from exc
    _print_json(_dry_run_payload(settings, entry, output_path, args.overwrite))
    return 0


def _import_report_path(args):
    if args.report_path is not None and args.report is not None:
        raise CliUsageError(
            "use either positional report path or --report, not both"
        )
    path = args.report_path if args.report_path is not None else args.report
    if path is None or not str(path).strip():
        raise CliUsageError("import requires one JSON qualification report path")
    return Path(path)


def _import_config_path(args):
    if args.config is None:
        return DEFAULT_CONFIG_PATH
    if not str(args.config).strip():
        raise CliUsageError("--config must not be blank")
    return Path(args.config)


def _import_settings_or_error(injected_settings, config_path):
    if injected_settings is not None:
        return injected_settings
    if config_path != DEFAULT_CONFIG_PATH:
        if not config_path.exists():
            raise CliError("configuration file does not exist")
        if not config_path.is_file():
            raise CliError("configuration path is not a regular file")
    try:
        if config_path == DEFAULT_CONFIG_PATH:
            return Settings()
        return Settings(_env_file=config_path)
    except Exception as exc:
        raise CliError(
            f"configuration could not be loaded ({type(exc).__name__})"
        ) from exc


def _import_plan_or_error(report, settings):
    try:
        return build_import_plan(report, settings)
    except ReportImportError as exc:
        raise CliError(str(exc)) from exc


def _apply_import_or_error(plan, config_path):
    try:
        return apply_import_plan(plan, config_path)
    except ReportImportError as exc:
        raise CliError(str(exc)) from exc


def _run_import(args, injected_settings):
    report_path = _import_report_path(args)
    config_path = _import_config_path(args)
    try:
        report = load_report(report_path)
    except ReportImportError as exc:
        raise CliError(str(exc)) from exc
    current = _import_settings_or_error(injected_settings, config_path)
    plan = _import_plan_or_error(report, current)

    if args.apply:
        fresh = (
            current
            if injected_settings is not None
            else _import_settings_or_error(None, config_path)
        )
        plan = _import_plan_or_error(report, fresh)
        if plan.changes:
            print(
                preview_text(
                    plan, report_path=report_path, config_path=config_path
                ),
                file=sys.stderr,
            )
        applied = _apply_import_or_error(plan, config_path)
    elif not plan.changes:
        applied = False
    else:
        print(
            preview_text(
                plan, report_path=report_path, config_path=config_path
            ),
            file=sys.stderr,
        )
        print("Apply these changes? [y/N]: ", file=sys.stderr, end="", flush=True)
        try:
            answer = input()
        except (EOFError, OSError):
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            fresh = (
                current
                if injected_settings is not None
                else _import_settings_or_error(None, config_path)
            )
            plan = _import_plan_or_error(report, fresh)
            applied = _apply_import_or_error(plan, config_path)
        else:
            applied = False

    _print_json(
        import_payload(
            plan,
            report_path=report_path,
            config_path=config_path,
            applied=applied,
        )
    )
    return 0


def _run_probe(settings, args, client_factory, now):
    entry = select_fixed_route(
        settings,
        route=args.route,
        provider=args.provider,
        model=args.model,
    )
    if not args.live:
        raise CliUsageError(
            "probe requires the explicit --live flag; use dry-run first"
        )
    try:
        output_path = prepare_output_path(
            _output_path(args, entry), overwrite=args.overwrite
        )
    except (OutputPathError, OSError) as exc:
        raise CliError(_output_error_message(exc)) from exc
    _fingerprint_or_error(settings, entry.route)
    print(
        LIVE_WARNING.format(route=entry.key),
        file=sys.stderr,
    )
    print(
        f"probe suite {probe_suite_version()}: "
        f"{len(probe_cases())} synthetic request(s), output cap "
        f"{OUTPUT_CAP_TOKENS} tokens",
        file=sys.stderr,
    )

    factory = client_factory or FreeLMClient
    try:
        client = factory()
    except Exception as exc:
        raise CliError(
            f"could not create provider client ({type(exc).__name__})"
        ) from exc
    created_at = now if now is not None else datetime.now(timezone.utc)
    try:
        report = asyncio.run(
            run_probe(settings, entry, client, created_at=created_at)
        )
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("probe cancelled; no report written", file=sys.stderr)
        return 130
    except Exception as exc:
        raise CliError(
            f"probe did not complete ({type(exc).__name__})"
        ) from exc

    try:
        write_report(report, output_path, overwrite=args.overwrite)
    except FileExistsError as exc:
        raise CliError(_output_error_message(exc)) from exc
    except OutputPathError as exc:
        raise CliError(str(exc)) from exc
    except ValidationError as exc:
        raise CliError(
            "report validation failed; no report was written"
        ) from exc
    except (ValueError, TypeError, OverflowError) as exc:
        raise CliError(
            f"report serialization failed ({type(exc).__name__}); "
            "no report was written"
        ) from exc
    except OSError as exc:
        raise CliError(
            f"could not write report ({type(exc).__name__})"
        ) from exc
    _print_json(_probe_summary(report, output_path))
    return 0


def main(argv=None, *, settings=None, client_factory=None, now=None):
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        if args.command == "schema":
            _print_json(report_schema())
            return 0
        if args.command == "import":
            return _run_import(args, settings)
        configured = _settings_or_error(settings)
        if args.command == "list":
            return _run_list(configured)
        if args.command == "dry-run":
            return _run_dry_run(configured, args)
        if args.command == "probe":
            return _run_probe(configured, args, client_factory, now)
        raise CliError(f"unknown command: {args.command}")
    except RouteSelectionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CliUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        print(
            f"error: report validation failed ({type(exc).__name__})",
            file=sys.stderr,
        )
        return 1
    except (ValueError, TypeError, OverflowError) as exc:
        print(
            f"error: report processing failed ({type(exc).__name__})",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(
            f"error: file operation failed ({type(exc).__name__})",
            file=sys.stderr,
        )
        return 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("error: operation cancelled", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            f"error: operation failed ({type(exc).__name__})",
            file=sys.stderr,
        )
        return 1

"""Stage 6.8.2 security, atomic-write and diagnostic-integrity tests.

All filesystem operations happen under pytest's temporary directories.  No
provider traffic or live qualification probe is used.
"""
import asyncio
import copy
import ctypes
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import BaseModel, ValidationError

import app.qualification.cli as cli_module
import app.qualification.report as report_module
from app.ai import AIError
from app.config import ModelRouteCapabilities
from app.qualification.cli import main
from app.qualification.inventory import select_fixed_route
from app.qualification.models import (
    CapabilitiesReport,
    IdentityReport,
    InputCalibrationPreview,
    OutputCapProbe,
    QualificationReport,
    REPORT_SCHEMA_VERSION,
    ReportedIdentityPreview,
    UsageReport,
)
from app.qualification.probe_suite import (
    IDENTITY_SOURCE,
    OUTPUT_CAP_TOKENS,
    probe_cases,
    probe_suite_version,
)
from app.qualification.report import (
    OutputPathError,
    prepare_output_path,
    report_json,
    report_schema,
    resolve_output_path,
    write_report,
)
from app.qualification.runner import (
    _calibration,
    _measurement_outcome,
    build_report,
    run_probe,
)
from test_qualification_cli import (
    FIXED_AT,
    GROQ_20B,
    SECRETS,
    FakeProbeClient,
    assert_no_secrets,
    local_tokens,
    make_settings,
    result_for,
)


def report_for(settings, client, provider=GROQ_20B[0], model=GROQ_20B[1]):
    entry = select_fixed_route(settings, provider=provider, model=model)
    report = asyncio.run(
        run_probe(settings, entry, client, created_at=FIXED_AT)
    )
    return entry, report


def valid_report(settings=None):
    settings = settings or make_settings()
    _, report = report_for(settings, FakeProbeClient())
    return settings, report


def _remove_dir_link(link):
    try:
        os.unlink(link)
    except OSError:
        try:
            os.rmdir(link)
        except OSError:
            pass


def _make_directory_link(target, link):
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return "junction"
        pytest.skip("directory symlinks/junctions are unavailable here")


def _same_path_text(left, right):
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


UNSAFE_OUTPUT_PATHS = [
    "report.json",
    "qualification-reports/../report.json",
    "qualification-reports/sub/../../report.json",
    r"qualification-reports\..\report.json",
    r"qualification-reports/..\report.json",
    "../qualification-reports/report.json",
    ".env",
    "app/main.py",
    "tests/test_qualification_cli.py",
    "freeaicouncil.sqlite3",
    "freeaicouncil.sqlite3-wal",
    "freeaicouncil.sqlite3-shm",
    "freeaicouncil.sqlite3.bak",
    "backup.bak",
    r"\\server\share\qualification-reports\report.json",
    "//server/share/qualification-reports/report.json",
    r"\\?\C:\qualification-reports\report.json",
    r"C:\Windows\Temp\qualification-reports\report.json",
    "C:qualification-reports/report.json",
    "qualification-reports/report.txt",
    "qualification-reports/report.json.bak",
    "qualification-reports/.env",
    "qualification-reports/",
    "qualification-reports/report.json/",
    "qualification-reports\\report.json\\",
    "qualification-reports/.",
    "qualification-reports/CON.json",
    "qualification-reports/aux.json",
    "qualification-reports/trailing.json.",
    "qualification-reports/trailing.json ",
    " qualification-reports/report.json",
    "qualification-reports/report.json ",
    "qualification-reports/ads.json:stream",
    "qualification-reports/bad*name.json",
    "qualification-reports/bad?name.json",
    "qualification-reports/line\nbreak.json",
]


@pytest.mark.parametrize("output_path", UNSAFE_OUTPUT_PATHS)
def test_output_path_confinement_rejects_unsafe_forms(
    monkeypatch, tmp_path, output_path
):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(OutputPathError):
        resolve_output_path(output_path)
    with pytest.raises(OutputPathError):
        prepare_output_path(output_path, overwrite=True)
    assert not (tmp_path / "qualification-reports").exists()


def test_output_path_accepts_relative_absolute_nested_and_mixed_forms(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "qualification-reports"
    cases = [
        ("qualification-reports/simple.json", root / "simple.json"),
        (
            "qualification-reports/nested/deeper/report.JSON",
            root / "nested" / "deeper" / "report.JSON",
        ),
        (str(root / "absolute.json"), root / "absolute.json"),
    ]
    if os.name == "nt":
        cases.extend([
            (
                r"qualification-reports\windows\report.json",
                root / "windows" / "report.json",
            ),
            (
                "qualification-reports/mixed\\separator.json",
                root / "mixed" / "separator.json",
            ),
            (
                "QUALIFICATION-REPORTS/CASE.JSON",
                root / "CASE.JSON",
            ),
        ])
    for raw, expected in cases:
        resolved = resolve_output_path(raw)
        assert _same_path_text(resolved, expected)
        assert not resolved.exists()
    assert not root.exists()

    if os.name != "nt":
        with pytest.raises(OutputPathError):
            resolve_output_path(r"qualification-reports\report.json")


def test_protected_project_targets_are_never_touched_even_with_overwrite(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    protected = [
        ".env",
        "app/main.py",
        "freeaicouncil.sqlite3",
        "freeaicouncil.sqlite3-wal",
        "freeaicouncil.sqlite3-shm",
        "backup.bak",
    ]
    markers = {}
    for relative in protected:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        marker = f"MARKER {relative}"
        target.write_text(marker, encoding="utf-8")
        markers[target] = marker
        with pytest.raises(OutputPathError):
            resolve_output_path(str(target))
        with pytest.raises(OutputPathError):
            prepare_output_path(str(target), overwrite=True)
        assert target.read_text(encoding="utf-8") == marker

    fake = FakeProbeClient()
    for target in markers:
        rc = main(
            [
                "probe",
                "--route",
                f"{GROQ_20B[0]}/{GROQ_20B[1]}",
                "--live",
                "--overwrite",
                "--output",
                str(target),
            ],
            settings=settings,
            client_factory=lambda: fake,
        )
        assert rc != 0
    captured = capsys.readouterr()
    assert fake.calls == []
    assert "Traceback" not in captured.err
    for marker in markers.values():
        assert marker not in captured.err
    for target, marker in markers.items():
        assert target.read_text(encoding="utf-8") == marker
    assert not (tmp_path / "qualification-reports").exists()


def test_symlink_and_junction_escapes_rejected_before_provider(
    monkeypatch, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    root_link = tmp_path / "qualification-reports"
    _make_directory_link(outside, root_link)
    try:
        with pytest.raises(OutputPathError):
            resolve_output_path("qualification-reports/escape.json")
        with pytest.raises(OutputPathError):
            prepare_output_path(
                "qualification-reports/escape.json", overwrite=True
            )
        fake = FakeProbeClient()
        rc = main(
            [
                "probe",
                "--route",
                f"{GROQ_20B[0]}/{GROQ_20B[1]}",
                "--live",
                "--overwrite",
                "--output",
                "qualification-reports/escape.json",
            ],
            settings=settings,
            client_factory=lambda: fake,
        )
        assert rc != 0
        assert fake.calls == []
        assert list(outside.iterdir()) == []
    finally:
        _remove_dir_link(root_link)

    sub_case = tmp_path / "sub-case"
    sub_case.mkdir()
    monkeypatch.chdir(sub_case)
    root = sub_case / "qualification-reports"
    root.mkdir()
    outside_sub = tmp_path / "outside-sub"
    outside_sub.mkdir()
    linked_dir = root / "linked"
    _make_directory_link(outside_sub, linked_dir)
    try:
        with pytest.raises(OutputPathError):
            resolve_output_path("qualification-reports/linked/escape.json")
        with pytest.raises(OutputPathError):
            prepare_output_path(
                "qualification-reports/linked/escape.json", overwrite=True
            )
        assert list(outside_sub.iterdir()) == []
    finally:
        _remove_dir_link(linked_dir)

    protected_target = outside_sub / "protected.json"
    protected_target.write_text("old", encoding="utf-8")
    linked_file = root / "linked-file.json"
    try:
        os.symlink(protected_target, linked_file)
    except (OSError, NotImplementedError):
        linked_file = None
    if linked_file is not None:
        try:
            with pytest.raises(OutputPathError):
                resolve_output_path(linked_file)
            with pytest.raises(OutputPathError):
                prepare_output_path(linked_file, overwrite=True)
            assert protected_target.read_text(encoding="utf-8") == "old"
        finally:
            os.unlink(linked_file)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction-specific coverage")
def test_windows_junction_escapes_are_rejected(monkeypatch, tmp_path):
    import _winapi

    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / "junction-outside"
    outside.mkdir()
    root_link = tmp_path / "qualification-reports"
    _winapi.CreateJunction(str(outside), str(root_link))
    try:
        assert root_link.is_junction()
        with pytest.raises(OutputPathError):
            resolve_output_path("qualification-reports/escape.json")
        with pytest.raises(OutputPathError):
            prepare_output_path(
                "qualification-reports/escape.json", overwrite=True
            )
        fake = FakeProbeClient()
        rc = main(
            [
                "probe",
                "--route",
                f"{GROQ_20B[0]}/{GROQ_20B[1]}",
                "--live",
                "--overwrite",
                "--output",
                "qualification-reports/escape.json",
            ],
            settings=settings,
            client_factory=lambda: fake,
        )
        assert rc != 0
        assert fake.calls == []
        assert list(outside.iterdir()) == []
    finally:
        os.rmdir(root_link)

    nested_case = tmp_path / "nested-junction-case"
    nested_case.mkdir()
    monkeypatch.chdir(nested_case)
    root = nested_case / "qualification-reports"
    root.mkdir()
    outside_nested = tmp_path / "junction-outside-nested"
    outside_nested.mkdir()
    linked = root / "jump"
    _winapi.CreateJunction(str(outside_nested), str(linked))
    try:
        assert linked.is_junction()
        with pytest.raises(OutputPathError):
            resolve_output_path("qualification-reports/jump/escape.json")
        with pytest.raises(OutputPathError):
            prepare_output_path(
                "qualification-reports/jump/escape.json", overwrite=True
            )
        assert list(outside_nested.iterdir()) == []
    finally:
        os.rmdir(linked)


def test_nonregular_targets_and_file_root_are_rejected(monkeypatch, tmp_path):
    case = tmp_path / "dir-case"
    case.mkdir()
    monkeypatch.chdir(case)
    root = case / "qualification-reports"
    root.mkdir()
    destination_directory = root / "report.json"
    destination_directory.mkdir()
    with pytest.raises(OutputPathError):
        resolve_output_path(destination_directory)
    with pytest.raises(OutputPathError):
        prepare_output_path(destination_directory, overwrite=True)
    parent_file = root / "parent"
    parent_file.write_text("not a directory", encoding="utf-8")
    with pytest.raises(OutputPathError):
        resolve_output_path(parent_file / "report.json")
    with pytest.raises(OutputPathError):
        prepare_output_path(parent_file / "report.json", overwrite=True)

    file_root_case = tmp_path / "file-root-case"
    file_root_case.mkdir()
    monkeypatch.chdir(file_root_case)
    (file_root_case / "qualification-reports").write_text(
        "not a directory", encoding="utf-8"
    )
    with pytest.raises(OutputPathError):
        resolve_output_path("qualification-reports/report.json")
    with pytest.raises(OutputPathError):
        prepare_output_path(
            "qualification-reports/report.json", overwrite=True
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_preflight_uses_safe_temp_in_allowed_directory_and_cleans_it(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    seen_during_flush = []
    real_flush = report_module._flush_file_handle

    def recording_flush(handle):
        root = tmp_path / "qualification-reports"
        seen_during_flush.append([item.name for item in root.iterdir()])
        return real_flush(handle)

    monkeypatch.setattr(
        report_module, "_flush_file_handle", recording_flush
    )
    resolved = prepare_output_path("qualification-reports/preflight.json")
    expected = tmp_path / "qualification-reports" / "preflight.json"
    assert _same_path_text(resolved, expected)
    assert len(seen_during_flush) == 1
    assert len(seen_during_flush[0]) == 1
    assert seen_during_flush[0][0].startswith(report_module._TEMP_PREFIX)
    assert list((tmp_path / "qualification-reports").iterdir()) == []
    assert not resolved.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_preflight_failure_is_safe_and_happens_before_provider_client(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    calls = []

    def failing_preflight_flush(handle):
        calls.append(handle)
        raise OSError("SECRET_PREFLIGHT_ERROR")

    monkeypatch.setattr(
        report_module, "_flush_file_handle", failing_preflight_flush
    )
    fake = FakeProbeClient()
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            "qualification-reports/fail-preflight.json",
        ],
        settings=settings,
        client_factory=lambda: fake,
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert fake.calls == []
    assert "Traceback" not in captured.err
    assert "SECRET_PREFLIGHT_ERROR" not in captured.err
    assert "report directory is not writable" in captured.err
    root = tmp_path / "qualification-reports"
    assert list(root.iterdir()) == []
    assert not (root / "fail-preflight.json").exists()


def test_preflight_finishes_before_provider_factory(monkeypatch, tmp_path):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "qualification-reports"
    fake = FakeProbeClient()
    seen_during_factory = []

    def factory():
        seen_during_factory.append(
            list(root.iterdir()) if root.exists() else None
        )
        return fake

    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            "qualification-reports/preflight-ok.json",
        ],
        settings=settings,
        client_factory=factory,
    )
    assert rc == 0
    assert seen_during_factory == [[]]
    assert (root / "preflight-ok.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_atomic_write_failures_clean_temp_and_preserve_existing(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    target = root / "new.json"
    real_flush = report_module._flush_file_handle
    calls = []

    def fail_second_flush(handle):
        calls.append(handle)
        if len(calls) == 2:
            raise OSError("SECRET_ATOMIC_FSYNC")
        return real_flush(handle)

    monkeypatch.setattr(
        report_module, "_flush_file_handle", fail_second_flush
    )
    with pytest.raises(OSError):
        write_report(report, target)
    assert not target.exists()
    assert list(root.iterdir()) == []
    monkeypatch.setattr(
        report_module, "_flush_file_handle", real_flush
    )

    target.write_text("old report", encoding="utf-8")
    real_publish = report_module._publish_relative

    def fail_publish(parent, temp_handle, destination, *, replace):
        raise OSError("SECRET_REPLACE_ERROR")

    monkeypatch.setattr(
        report_module, "_publish_relative", fail_publish
    )
    with pytest.raises(OSError):
        write_report(report, target, overwrite=True)
    assert target.read_text(encoding="utf-8") == "old report"
    assert [item.name for item in root.iterdir()] == ["new.json"]

    def cancel_publish(parent, temp_handle, destination, *, replace):
        raise KeyboardInterrupt("SECRET_CANCEL")

    monkeypatch.setattr(
        report_module, "_publish_relative", cancel_publish
    )
    with pytest.raises(KeyboardInterrupt):
        write_report(report, target, overwrite=True)
    assert target.read_text(encoding="utf-8") == "old report"
    assert [item.name for item in root.iterdir()] == ["new.json"]
    monkeypatch.setattr(
        report_module, "_publish_relative", real_publish
    )


def test_no_clobber_publication_refuses_file_appearing_after_preflight(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    target = root / "race.json"
    real_prepare = report_module.prepare_output_path
    armed = {"value": True}

    def racing_prepare(path, *, overwrite=False):
        resolved = real_prepare(path, overwrite=overwrite)
        if armed["value"]:
            armed["value"] = False
            resolved.write_text("competitor", encoding="utf-8")
        return resolved

    monkeypatch.setattr(
        report_module, "prepare_output_path", racing_prepare
    )
    with pytest.raises(FileExistsError):
        write_report(report, target)
    assert target.read_text(encoding="utf-8") == "competitor"
    assert [item.name for item in root.iterdir()] == ["race.json"]

    armed["value"] = True
    write_report(report, target, overwrite=True)
    QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    )
    assert target.read_text(encoding="utf-8") != "competitor"
    assert [item.name for item in root.iterdir()] == ["race.json"]


def test_concurrent_no_clobber_write_has_one_winner_and_no_temp_leaks(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    target = root / "concurrent.json"
    barrier = threading.Barrier(2)

    def attempt():
        barrier.wait(timeout=10)
        try:
            write_report(report, target)
            return "written"
        except FileExistsError:
            return "exists"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(attempt) for _ in range(2)]
        outcomes = [future.result(timeout=20) for future in futures]

    assert sorted(outcomes) == ["exists", "written"]
    QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    )
    assert [item.name for item in root.iterdir()] == ["concurrent.json"]


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_prepare_then_root_swapped_to_link_fails_closed_before_temp(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    outside = tmp_path / "junction-outside-swap"
    outside.mkdir()
    target = root / "race.json"
    real_prepare = report_module.prepare_output_path

    def swapping_prepare(path, *, overwrite=False):
        resolved = real_prepare(path, overwrite=overwrite)
        os.rmdir(root)
        _make_directory_link(outside, root)
        return resolved

    monkeypatch.setattr(
        report_module, "prepare_output_path", swapping_prepare
    )
    try:
        with pytest.raises(OutputPathError):
            write_report(report, target)
        assert list(outside.iterdir()) == []
        assert not (outside / "race.json").exists()
    finally:
        _remove_dir_link(root)


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_prepare_then_intermediate_directory_swapped_to_link_fails_closed(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    nested = root / "nested"
    outside = tmp_path / "junction-outside-nested-swap"
    outside.mkdir()
    target = nested / "race.json"
    real_prepare = report_module.prepare_output_path

    def swapping_prepare(path, *, overwrite=False):
        resolved = real_prepare(path, overwrite=overwrite)
        os.rmdir(nested)
        _make_directory_link(outside, nested)
        return resolved

    monkeypatch.setattr(
        report_module, "prepare_output_path", swapping_prepare
    )
    try:
        with pytest.raises(OutputPathError):
            write_report(report, target)
        assert list(outside.iterdir()) == []
        assert not (outside / "race.json").exists()
    finally:
        _remove_dir_link(nested)


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_parent_and_ancestor_renames_are_blocked_between_temp_and_publish(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    nested = root / "nested"
    target = nested / "race.json"
    real_publish = report_module._publish_relative
    attempts = {}

    def racing_publish(parent, temp_handle, destination, *, replace):
        for label, path in (
            ("nested", nested),
            ("root", root),
            ("cwd", tmp_path),
        ):
            moved = path.with_name(path.name + "-moved")
            try:
                os.rename(path, moved)
                attempts[label] = "renamed"
            except OSError as exc:
                attempts[label] = type(exc).__name__
        return real_publish(
            parent, temp_handle, destination, replace=replace
        )

    monkeypatch.setattr(
        report_module, "_publish_relative", racing_publish
    )
    write_report(report, target)
    assert set(attempts) == {"nested", "root", "cwd"}
    assert all(result != "renamed" for result in attempts.values())
    QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    )
    assert [item.name for item in nested.iterdir()] == ["race.json"]
    assert not (tmp_path / "qualification-reports-moved").exists()
    assert not (root / "nested-moved").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_redirected_destination_during_publication_fails_closed(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    root.mkdir()
    target = root / "redirect.json"
    target.write_text("old report", encoding="utf-8")
    outside = tmp_path / "junction-outside-destination"
    outside.mkdir()
    protected = outside / "protected.json"
    protected.write_text("outside protected", encoding="utf-8")
    backup = root / "old-backup.json"
    real_publish = report_module._publish_relative

    def redirecting_publish(parent, temp_handle, destination, *, replace):
        os.rename(target, backup)
        _make_directory_link(outside, target)
        return real_publish(
            parent, temp_handle, destination, replace=replace
        )

    monkeypatch.setattr(
        report_module, "_publish_relative", redirecting_publish
    )
    try:
        with pytest.raises(OutputPathError):
            write_report(report, target, overwrite=True)
        assert protected.read_text(encoding="utf-8") == "outside protected"
        assert sorted(item.name for item in outside.iterdir()) == [
            "protected.json"
        ]
        assert backup.read_text(encoding="utf-8") == "old report"
        assert not any(
            item.name.startswith(report_module._TEMP_PREFIX)
            for item in root.iterdir()
        )
    finally:
        _remove_dir_link(target)


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_concurrent_overwrite_writes_are_atomic_and_leave_no_temp(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    target = root / "concurrent-overwrite.json"
    barrier = threading.Barrier(4)

    def attempt():
        barrier.wait(timeout=10)
        write_report(report, target, overwrite=True)
        return "written"

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(attempt) for _ in range(4)]
        outcomes = [future.result(timeout=20) for future in futures]

    assert outcomes == ["written"] * 4
    QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    )
    assert [item.name for item in root.iterdir()] == [target.name]


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_cancellation_after_rename_does_not_delete_published_report(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    settings, report = valid_report()
    root = tmp_path / "qualification-reports"
    root.mkdir()
    target = root / "published.json"
    target.write_text("old report", encoding="utf-8")
    real_publish = report_module._publish_relative

    def interrupt_after_publish(parent, temp_handle, destination, *, replace):
        real_publish(parent, temp_handle, destination, replace=replace)
        raise KeyboardInterrupt("after publication")

    monkeypatch.setattr(
        report_module, "_publish_relative", interrupt_after_publish
    )
    with pytest.raises(KeyboardInterrupt):
        write_report(report, target, overwrite=True)
    assert QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    ).result == "pending_manual_review"
    assert [item.name for item in root.iterdir()] == [target.name]


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_cli_cancellation_leaves_no_preflight_or_atomic_temp(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    fake = FakeProbeClient({0: asyncio.CancelledError()})
    root = tmp_path / "qualification-reports"
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(root / "cancelled.json"),
        ],
        settings=settings,
        client_factory=lambda: fake,
    )
    captured = capsys.readouterr()
    assert rc == 130
    assert "cancelled; no report written" in captured.err
    assert "Traceback" not in captured.err
    assert list(root.iterdir()) == []
    assert not (root / "cancelled.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_cli_write_cancellation_cleans_temp_and_returns_130_without_traceback(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "qualification-reports"
    root.mkdir()
    destination = root / "write-cancel.json"
    destination.write_text("old report", encoding="utf-8")

    def cancel_publish(parent, temp_handle, target, *, replace):
        assert replace is True
        raise KeyboardInterrupt()

    monkeypatch.setattr(
        report_module, "_publish_relative", cancel_publish
    )
    fake = FakeProbeClient()
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--overwrite",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
    )
    captured = capsys.readouterr()
    assert rc == 130
    assert "cancelled" in captured.err
    assert "Traceback" not in captured.err
    assert destination.read_text(encoding="utf-8") == "old report"
    assert [item.name for item in root.iterdir()] == [destination.name]


def test_provider_controlled_secrets_never_reach_report_or_cli(
    monkeypatch, capsys, caplog, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    forbidden = [
        "SECRET_RESPONSE_BODY",
        "SECRET_FINISH_REASON",
        "SECRET_PROVIDER_VALUE",
        "SECRET_MODEL_VALUE",
        "SECRET_IDENTITY_SOURCE",
        "SECRET_CANONICAL_VALUE",
        "SECRET_USAGE_SOURCE",
        "SECRET_HEADER_VALUE",
        "SECRET_COOKIE_VALUE",
        "SECRET_API_KEY",
        "SECRET_PASSWORD_VALUE",
    ]
    details = {
        "prompt_tokens_details": {
            "cached_tokens": 3,
            "audio_tokens": 1,
            "authorization": "Bearer SECRET_HEADER_VALUE",
        },
        "completion_tokens_details": {
            "audio_tokens": 0,
            "reasoning_tokens": 2,
            "accepted_prediction_tokens": 1,
            "rejected_prediction_tokens": 0,
            "api_key": "SECRET_API_KEY",
        },
        "authorization": "Bearer SECRET_HEADER_VALUE",
        "cookie": "session=SECRET_COOKIE_VALUE",
        "password": "SECRET_PASSWORD_VALUE",
        "unknown": {"token": "SECRET_PASSWORD_VALUE"},
    }
    result = result_for(
        settings,
        select_fixed_route(
            settings, provider=GROQ_20B[0], model=GROQ_20B[1]
        ).route,
        text="SECRET_RESPONSE_BODY value",
        finish_reason="SECRET_FINISH_REASON",
        actual_provider="SECRET_PROVIDER_VALUE",
        actual_model="SECRET_MODEL_VALUE",
        identity_source="SECRET_IDENTITY_SOURCE",
        canonical_model_id="SECRET_CANONICAL_VALUE",
        identity_confirmed=True,
        usage_source="SECRET_USAGE_SOURCE",
        usage_details=details,
    )
    fake = FakeProbeClient({0: result, 1: result, 2: result})
    destination = tmp_path / "qualification-reports" / "redacted.json"
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    )
    captured = capsys.readouterr()
    assert rc == 0
    report_text = destination.read_text(encoding="utf-8")
    combined = report_text + captured.out + captured.err + caplog.text
    assert "Traceback" not in combined
    for secret in forbidden:
        assert secret not in combined
    assert_no_secrets(combined)

    payload = json.loads(report_text)
    assert "response_text" not in payload["probes"][0]
    probe_payload = payload["probes"][0]
    assert probe_payload["response_chars"] == len("SECRET_RESPONSE_BODY value")
    assert probe_payload["finish_reason"] == "other"
    assert probe_payload["identity"]["raw_model"] is None
    assert probe_payload["identity"]["response_provider"] is None
    assert probe_payload["identity"]["canonical_model_id"] is None
    assert probe_payload["identity"]["identity_source"] is None
    assert "unrecognized_response_provider" in probe_payload["identity"]["reasons"]
    assert "unrecognized_raw_model" in probe_payload["identity"]["reasons"]
    assert probe_payload["usage"]["additional_fields"] == {
        "prompt_tokens_details": {"cached_tokens": 3, "audio_tokens": 1},
        "completion_tokens_details": {
            "audio_tokens": 0,
            "reasoning_tokens": 2,
            "accepted_prediction_tokens": 1,
            "rejected_prediction_tokens": 0,
        },
    }
    assert probe_payload["usage"]["source"] == "unavailable"
    assert "usage_source_invalid" in probe_payload["usage"]["reasons"]
    assert payload["calibration"]["allowance_tokens"] is None

    error = AIError(
        "SECRET_ERROR_CODE",
        "SECRET_ERROR_MESSAGE",
        provider_status=503,
    )
    error.headers = {"Authorization": "Bearer SECRET_HEADER_VALUE"}
    error.body = {"password": "SECRET_PASSWORD_VALUE"}
    error_fake = FakeProbeClient({0: error, 1: error, 2: error})
    error_destination = (
        tmp_path / "qualification-reports" / "redacted-error.json"
    )
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(error_destination),
        ],
        settings=settings,
        client_factory=lambda: error_fake,
        now=FIXED_AT,
    )
    captured = capsys.readouterr()
    assert rc == 0
    error_text = error_destination.read_text(encoding="utf-8")
    combined = error_text + captured.out + captured.err + caplog.text
    assert "Traceback" not in combined
    for secret in (
        "SECRET_ERROR_CODE",
        "SECRET_ERROR_MESSAGE",
        "SECRET_HEADER_VALUE",
        "SECRET_PASSWORD_VALUE",
    ):
        assert secret not in combined
    error_payload = json.loads(error_text)
    for probe_payload in error_payload["probes"]:
        assert probe_payload["status"] == "provider_error"
        assert probe_payload["error_code"] == "provider_error"
        assert probe_payload["http_status"] == 503
    assert error_payload["calibration"]["allowance_tokens"] is None
    assert error_payload["calibration"]["status"] == "probe_failures"


def test_mixed_partial_and_invalid_usage_are_diagnostic_only():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    cases = list(probe_cases())
    complete_prompt = local_tokens(cases[0]) + 5
    partial_prompt = local_tokens(cases[1]) + 9
    incomplete = result_for(
        settings,
        entry.route,
        prompt_tokens=partial_prompt,
        completion_tokens=None,
        total_tokens=None,
        usage_source="provider_response",
    )
    inconsistent = result_for(
        settings,
        entry.route,
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=120,
        usage_source="provider_response",
    )
    fake = FakeProbeClient({
        0: make_outcome_for(settings, entry.route, complete_prompt),
        1: incomplete,
        2: inconsistent,
    })
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert [probe.status for probe in report.probes] == [
        "completed", "usage_partial", "usage_invalid"
    ]
    assert [probe.usage.status for probe in report.probes] == [
        "complete", "partial", "invalid"
    ]
    assert report.probes[1].usage.prompt_tokens == partial_prompt
    assert report.probes[1].usage.completion_tokens is None
    assert report.probes[1].usage.total_tokens is None
    assert "completion_tokens_missing" in report.probes[1].usage.reasons
    assert report.probes[2].usage.prompt_tokens == 100
    assert report.probes[2].usage.completion_tokens == 10
    assert report.probes[2].usage.total_tokens == 120
    assert "total_tokens_mismatch" in report.probes[2].usage.reasons
    assert report.usage.status == "mixed"
    assert report.usage.cases_with_prompt_usage == 3
    assert report.usage.cases_with_complete_usage == 1
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.valid_measurements == 1
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert [item.status for item in report.calibration.measurements] == [
        "measured", "usage_partial", "usage_invalid"
    ]
    assert report.calibration.measurements[0].prompt_tokens == complete_prompt
    assert report.calibration.measurements[0].difference_tokens == 5
    assert report.calibration.measurements[1].prompt_tokens is None
    assert report.calibration.measurements[1].difference_tokens is None
    assert report.calibration.measurements[2].prompt_tokens is None
    assert report.calibration.measurements[2].difference_tokens is None
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


def make_outcome_for(settings, route, prompt_tokens):
    def make(*args, **kwargs):
        return result_for(
            settings,
            route,
            prompt_tokens=prompt_tokens,
            completion_tokens=1,
            total_tokens=prompt_tokens + 1,
        )
    return make


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (
            {
                "prompt_tokens": -1,
                "completion_tokens": 1,
                "total_tokens": 1,
            },
            "prompt_tokens_negative",
        ),
        (
            {
                "prompt_tokens": True,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            "prompt_tokens_invalid",
        ),
        (
            {
                "prompt_tokens": 100.0,
                "completion_tokens": 1,
                "total_tokens": 101,
            },
            "prompt_tokens_invalid",
        ),
    ],
)
def test_negative_and_nonnumeric_usage_never_calibrate(overrides, reason):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        usage_source="provider_response",
        **overrides,
    )
    fake = FakeProbeClient({0: result, 1: result, 2: result})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "usage_invalid" for probe in report.probes)
    assert all(probe.usage.status == "invalid" for probe in report.probes)
    assert all(reason in probe.usage.reasons for probe in report.probes)
    assert all(probe.usage.prompt_tokens is None for probe in report.probes)
    assert report.usage.status == "invalid"
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.valid_measurements == 0
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert all(
        item.status == "usage_invalid"
        and item.prompt_tokens is None
        and item.difference_tokens is None
        for item in report.calibration.measurements
    )
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


@pytest.mark.parametrize(
    "total_tokens, reason",
    [
        (120, "total_tokens_mismatch"),
        (50, "total_tokens_inconsistent"),
    ],
)
def test_inconsistent_total_usage_is_preserved_only_as_diagnostic(
    total_tokens, reason
):
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=total_tokens,
        usage_source="provider_response",
    )
    fake = FakeProbeClient({0: result, 1: result, 2: result})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "usage_invalid" for probe in report.probes)
    assert all(probe.usage.status == "invalid" for probe in report.probes)
    assert all(reason in probe.usage.reasons for probe in report.probes)
    assert all(
        probe.usage.prompt_tokens == 100
        and probe.usage.completion_tokens == 10
        and probe.usage.total_tokens == total_tokens
        for probe in report.probes
    )
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert all(
        item.prompt_tokens is None and item.difference_tokens is None
        for item in report.calibration.measurements
    )
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


def test_empty_and_short_or_mismatched_probe_sets_never_calibrate():
    settings, report = valid_report()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    fingerprint = settings.configuration_fingerprint_for(entry.route)

    empty = build_report(
        settings,
        entry,
        (),
        fingerprint=fingerprint,
        fingerprint_after=fingerprint,
        created_at=FIXED_AT,
    )
    assert empty.calibration.status == "insufficient_measurements"
    assert empty.calibration.measurements == ()
    assert empty.calibration.valid_measurements == 0
    assert empty.calibration.case_count == 3
    assert empty.calibration.allowance_tokens is None
    assert empty.calibration.source is None
    assert empty.result == "incomplete"
    QualificationReport.model_validate_json(report_json(empty))

    short = build_report(
        settings,
        entry,
        report.probes[:2],
        fingerprint=fingerprint,
        fingerprint_after=fingerprint,
        created_at=FIXED_AT,
    )
    assert short.calibration.status == "insufficient_measurements"
    assert short.calibration.valid_measurements == 2
    assert short.calibration.allowance_tokens is None
    assert short.calibration.source is None
    assert short.result == "incomplete"
    QualificationReport.model_validate_json(report_json(short))

    mismatched = (
        report.probes[0].model_copy(update={"case_id": "wrong_case"}),
        *report.probes[1:],
    )
    bad_cases = build_report(
        settings,
        entry,
        mismatched,
        fingerprint=fingerprint,
        fingerprint_after=fingerprint,
        created_at=FIXED_AT,
    )
    assert bad_cases.calibration.status == "insufficient_measurements"
    assert bad_cases.calibration.valid_measurements == 2
    assert bad_cases.calibration.allowance_tokens is None
    assert bad_cases.calibration.source is None
    assert bad_cases.calibration.measurements[0].status == "probe_failed"
    assert bad_cases.calibration.measurements[0].reason == "probe_case_mismatch"
    assert bad_cases.result == "incomplete"
    QualificationReport.model_validate_json(report_json(bad_cases))


def test_zero_prompt_tokens_is_complete_usage_but_not_valid_calibration():
    settings = make_settings()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    result = result_for(
        settings,
        entry.route,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        usage_source="provider_response",
    )
    fake = FakeProbeClient({0: result, 1: result, 2: result})
    report = asyncio.run(run_probe(settings, entry, fake, created_at=FIXED_AT))

    assert all(probe.status == "completed" for probe in report.probes)
    assert all(probe.usage.status == "complete" for probe in report.probes)
    assert report.calibration.status == "insufficient_measurements"
    assert report.calibration.valid_measurements == 0
    assert report.calibration.allowance_tokens is None
    assert report.calibration.source is None
    assert all(
        item.status == "usage_invalid"
        and item.reason == "prompt_tokens_not_positive"
        and item.prompt_tokens is None
        for item in report.calibration.measurements
    )
    assert report.manual_import.input_calibration is None
    assert report.result == "incomplete"


def test_capability_provenance_is_route_scoped_and_never_documented_by_probe():
    settings = make_settings()
    settings.model_route_capabilities = (
        ModelRouteCapabilities(
            provider="groq",
            model="openai/gpt-oss-120b",
            context_window=12345,
            max_output_tokens=6789,
            source="operator fixture evidence",
        ),
    )
    entry_20b = select_fixed_route(
        settings, provider="groq", model="openai/gpt-oss-20b"
    )
    report_20b = asyncio.run(
        run_probe(settings, entry_20b, FakeProbeClient(), created_at=FIXED_AT)
    )
    capabilities_20b = report_20b.capabilities
    assert capabilities_20b.context_window is None
    assert capabilities_20b.max_output_tokens is None
    assert capabilities_20b.source is None
    assert capabilities_20b.evidence_kind == "unknown"
    assert capabilities_20b.context_window_provenance == "unknown"
    assert capabilities_20b.max_output_tokens_provenance == "unknown"
    assert capabilities_20b.unknown == ("context_window", "max_output_tokens")

    entry_120b = select_fixed_route(
        settings, provider="groq", model="openai/gpt-oss-120b"
    )
    report_120b = asyncio.run(
        run_probe(settings, entry_120b, FakeProbeClient(), created_at=FIXED_AT)
    )
    capabilities_120b = report_120b.capabilities
    assert capabilities_120b.context_window == 12345
    assert capabilities_120b.max_output_tokens == 6789
    assert capabilities_120b.source == "configured_operator_evidence"
    assert capabilities_120b.evidence_kind == "configured_operator_evidence"
    assert capabilities_120b.context_window_provenance == (
        "configured_operator_evidence"
    )
    assert capabilities_120b.max_output_tokens_provenance == (
        "configured_operator_evidence"
    )
    assert "documented" not in {
        capabilities_120b.context_window_provenance,
        capabilities_120b.max_output_tokens_provenance,
    }
    assert capabilities_120b.unknown == ()
    assert capabilities_120b.output_cap_probe.max_tokens == 32
    assert capabilities_120b.output_cap_probe.proves_chat_completion_at_cap is True
    assert capabilities_120b.output_cap_probe.proves_max_output is False
    assert capabilities_120b.output_cap_probe.max_output_tokens_not_inferred is True
    assert capabilities_120b.max_output_tokens != 32

    output_probe = capabilities_120b.output_cap_probe
    documented = CapabilitiesReport(
        context_window=12345,
        max_output_tokens=6789,
        source="documented",
        evidence_kind="documented",
        context_window_provenance="documented",
        max_output_tokens_provenance="documented",
        output_cap_probe=output_probe,
    )
    assert documented.context_window_status == "documented"
    assert documented.max_output_tokens_status == "documented"
    measured = CapabilitiesReport(
        context_window=12345,
        max_output_tokens=6789,
        source="measured",
        evidence_kind="measured",
        context_window_provenance="measured",
        max_output_tokens_provenance="measured",
        output_cap_probe=output_probe,
    )
    assert measured.context_window_status == "measured"
    with pytest.raises(ValidationError):
        CapabilitiesReport(
            context_window=None,
            max_output_tokens=None,
            source=None,
            evidence_kind="unknown",
            context_window_provenance="documented",
            max_output_tokens_provenance="unknown",
            output_cap_probe=output_probe,
        )
    with pytest.raises(ValidationError):
        OutputCapProbe(
            max_tokens=32,
            successful_cases=3,
            total_cases=3,
            proves_chat_completion_at_cap=True,
            proves_max_output=True,
        )


def test_usage_report_rejects_complete_status_with_invalid_source():
    with pytest.raises(ValidationError):
        UsageReport(
            status="complete",
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            source="invalid",
        )
    with pytest.raises(ValidationError):
        UsageReport(
            status="complete",
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            source="provider_response",
            reasons=("unexpected",),
        )
    with pytest.raises(ValidationError):
        UsageReport(
            status="complete",
            prompt_tokens=10,
            completion_tokens=None,
            total_tokens=10,
            source="provider_response",
        )
    with pytest.raises(ValidationError):
        UsageReport(
            status="complete",
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=13,
            source="provider_response",
        )

    settings, report = valid_report()
    payload = json.loads(report_json(report))
    payload["probes"][0]["usage"]["source"] = "invalid"
    with pytest.raises(ValidationError):
        QualificationReport.model_validate_json(json.dumps(payload))


def test_mixed_verified_canonical_identities_never_calibrate():
    settings, report = valid_report()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    other_identity = report.probes[0].identity.model_copy(
        update={"canonical_model_id": "canonical/other-verified"}
    )
    other_probe = report.probes[0].model_copy(
        update={"identity": other_identity}
    )
    mixed_probes = (other_probe, *report.probes[1:])
    assert all(probe.identity.verified for probe in mixed_probes)
    assert len({
        probe.identity.canonical_model_id for probe in mixed_probes
    }) == 2
    mixed = build_report(
        settings,
        entry,
        mixed_probes,
        fingerprint=report.fingerprint,
        fingerprint_after=report.fingerprint,
        created_at=FIXED_AT,
    )
    assert mixed.identity.verified is False
    assert "canonical_identity_inconsistent" in mixed.identity.reasons
    assert mixed.calibration.status == "identity_unverified"
    assert mixed.calibration.allowance_tokens is None
    assert mixed.calibration.source is None
    assert mixed.manual_import.input_calibration is None
    assert mixed.manual_import.reported_identity is None
    assert mixed.result == "incomplete"
    QualificationReport.model_validate_json(report_json(mixed))


def test_measurement_and_calibration_reject_non_provider_usage_source():
    settings, report = valid_report()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    bad_probe = report.probes[0].model_copy(
        update={
            "usage": report.probes[0].usage.model_copy(
                update={"source": "invalid"}
            )
        }
    )
    assert _measurement_outcome(bad_probe) == (
        "usage_invalid",
        "usage_source_invalid",
    )
    calibration = _calibration(
        entry.route,
        (bad_probe, *report.probes[1:]),
        report.identity,
        report.fingerprint,
        True,
        FIXED_AT,
    )
    assert calibration.status != "measured"
    assert calibration.allowance_tokens is None
    assert calibration.source is None
    assert calibration.measurements[0].status == "usage_invalid"
    assert calibration.measurements[0].reason == "usage_source_invalid"


def test_qualification_report_cross_field_semantic_mutations_are_rejected():
    _, report = valid_report()
    payload = json.loads(report_json(report))
    mutations = []

    def mutate(path, value):
        mutated = copy.deepcopy(payload)
        target = mutated
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        mutations.append((path, mutated))

    mutate(("result",), "incomplete")
    mutate(("result",), "invalid")
    mutate(("identity", "canonical_model_id"), "canonical/contradiction")
    mutate(("identity", "verified"), False)
    mutate(("identity", "raw_model_matches_requested"), False)
    mutate(("usage", "status"), "partial")
    mutate(("usage", "cases_with_complete_usage"), 2)
    mutate(("usage", "total_cases"), 4)
    mutate(("calibration", "observed_at"), "2020-01-01T00:00:00Z")
    mutate(("calibration", "configuration_fingerprint"), "f" * 64)
    mutate(("calibration", "status"), "insufficient_measurements")
    mutate(("capabilities", "output_cap_probe", "successful_cases"), 2)
    mutate(("capabilities", "output_cap_probe", "proves_chat_completion_at_cap"), False)
    mutate(("capabilities", "output_cap_probe", "total_cases"), 4)
    mutate(("capabilities", "output_cap_probe", "max_tokens"), 64)
    mutate(("capabilities", "source"), "documented")
    mutate(("manual_import", "capability_source"), "documented")
    mutate(("manual_import", "status"), "incomplete")
    mutate(("manual_import", "context_window"), 123)
    mutate(("manual_import", "input_calibration", "allowance_tokens"), 999)
    mutate(("manual_import", "reported_identity", "canonical_id"), "canonical/other")
    mutate(("fingerprint_after",), None)

    for path, mutated in mutations:
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(mutated))

    invalid_fingerprint = copy.deepcopy(payload)
    invalid_fingerprint["fingerprint_valid"] = False
    invalid_fingerprint["fingerprint_after"] = None
    invalid_fingerprint["result"] = "invalid"
    invalid_fingerprint["manual_import"]["status"] = "invalid"
    invalid_fingerprint["manual_import"]["input_calibration"] = None
    invalid_fingerprint["calibration"]["status"] = "insufficient_measurements"
    invalid_fingerprint["calibration"]["allowance_tokens"] = None
    invalid_fingerprint["calibration"]["source"] = None
    with pytest.raises(ValidationError):
        QualificationReport.model_validate_json(json.dumps(invalid_fingerprint))


def test_empty_probe_cross_field_requirements_and_malformed_empty_report():
    settings, report = valid_report()
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    empty = build_report(
        settings,
        entry,
        (),
        fingerprint=report.fingerprint,
        fingerprint_after=report.fingerprint,
        created_at=FIXED_AT,
    )
    assert empty.probes == ()
    assert empty.result == "incomplete"
    assert empty.calibration.allowance_tokens is None
    assert empty.manual_import.input_calibration is None
    QualificationReport.model_validate_json(report_json(empty))
    payload = json.loads(report_json(empty))
    payload["identity"]["reasons"] = ["unverified"]
    with pytest.raises(ValidationError):
        QualificationReport.model_validate_json(json.dumps(payload))
    payload = json.loads(report_json(empty))
    payload["result"] = "pending_manual_review"
    payload["manual_import"]["status"] = "ready_for_review"
    with pytest.raises(ValidationError):
        QualificationReport.model_validate_json(json.dumps(payload))


def test_route_capability_source_secrets_never_reach_json_or_cli(
    monkeypatch, capsys, tmp_path
):
    fake_secrets = (
        "Authorization: Bearer SECRET_CAPABILITY_AUTH_HEADER",
        "Bearer SECRET_CAPABILITY_BEARER",
        "api_key=SECRET_CAPABILITY_API_KEY",
        "password=SECRET_CAPABILITY_PASSWORD",
    )
    settings = make_settings()
    settings.model_route_capabilities = (
        ModelRouteCapabilities(
            provider=GROQ_20B[0],
            model=GROQ_20B[1],
            context_window=1234,
            max_output_tokens=567,
            source=" | ".join(fake_secrets),
        ),
    )
    entry = select_fixed_route(settings, provider=GROQ_20B[0], model=GROQ_20B[1])
    report = asyncio.run(
        run_probe(settings, entry, FakeProbeClient(), created_at=FIXED_AT)
    )
    text = report_json(report)
    assert report.capabilities.context_window == 1234
    assert report.capabilities.max_output_tokens == 567
    assert report.capabilities.source == "configured_operator_evidence"
    assert report.manual_import.capability_source == (
        "configured_operator_evidence"
    )
    for value in fake_secrets:
        assert value not in text
        assert value not in report.model_dump_json()
    with pytest.raises(ValidationError):
        CapabilitiesReport(
            context_window=1234,
            max_output_tokens=567,
            source=fake_secrets[0],
            evidence_kind="configured_operator_evidence",
            context_window_provenance="configured_operator_evidence",
            max_output_tokens_provenance="configured_operator_evidence",
            output_cap_probe=report.capabilities.output_cap_probe,
        )

    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "redacted-caps.json"
    fake = FakeProbeClient()
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
        now=FIXED_AT,
    )
    captured = capsys.readouterr()
    assert rc == 0
    disk_text = destination.read_text(encoding="utf-8")
    for value in fake_secrets:
        assert value not in captured.out
        assert value not in captured.err
        assert value not in disk_text
    assert '"source": "configured_operator_evidence"' in disk_text


def test_report_json_schema_is_strict_v2_and_rejects_nonfinite_values():
    settings, report = valid_report()
    text = report_json(report)
    payload = json.loads(text)
    assert REPORT_SCHEMA_VERSION == 2
    assert payload["schema_version"] == 2
    assert report_schema()["properties"]["schema_version"]["const"] == 2
    assert QualificationReport.model_validate_json(text).model_dump(
        mode="json"
    ) == payload
    assert_no_secrets(text)

    mutations = [
        (("schema_version",), 1),
        (("schema_version",), 3),
        (("probes", 0, "max_tokens"), "32"),
        (("probes", 0, "max_tokens"), True),
        (("probes", 0, "max_tokens"), 32.0),
        (("probes", 0, "http_status"), "200"),
        (("probes", 0, "usage", "prompt_tokens"), "100"),
        (
            ("probes", 0, "usage", "additional_fields"),
            {"prompt_tokens_details": {"cached_tokens": "3"}},
        ),
        (
            ("probes", 0, "usage", "additional_fields"),
            {"prompt_tokens_details": {"cached_tokens": 3, "extra": 1}},
        ),
        (("usage", "total_cases"), "3"),
        (("usage", "total_cases"), True),
        (("capabilities", "context_window"), "1000000"),
        (("calibration", "measurements", 0, "local_estimate_tokens"), "5"),
        (("created_at",), 12345),
        (("unexpected",), True),
    ]
    for path, value in mutations:
        mutated = copy.deepcopy(payload)
        target = mutated
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(mutated))

    for nonfinite in (float("nan"), float("inf"), float("-inf")):
        mutated = copy.deepcopy(payload)
        mutated["probes"][0]["latency_ms"] = nonfinite
        with pytest.raises(ValidationError):
            QualificationReport.model_validate(mutated)
        bad_probe = report.probes[0].model_copy(
            update={"latency_ms": nonfinite}
        )
        bad_report = report.model_copy(update={
            "probes": (bad_probe, *report.probes[1:])
        })
        with pytest.raises(ValueError):
            report_json(bad_report)


def test_repeated_cli_options_are_rejected_deterministically(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    route = f"{GROQ_20B[0]}/{GROQ_20B[1]}"
    cases = [
        (
            ["dry-run", "--route", route, "--route", route],
            "--route",
        ),
        (
            [
                "dry-run",
                "--provider",
                GROQ_20B[0],
                "--provider",
                GROQ_20B[0],
                "--model",
                GROQ_20B[1],
            ],
            "--provider",
        ),
        (
            [
                "dry-run",
                "--provider",
                GROQ_20B[0],
                "--model",
                GROQ_20B[1],
                "--model",
                GROQ_20B[1],
            ],
            "--model",
        ),
        (
            [
                "dry-run",
                "--route",
                route,
                "--output",
                "qualification-reports/a.json",
                "--output",
                "qualification-reports/b.json",
            ],
            "--output",
        ),
        (
            [
                "dry-run",
                "--route",
                route,
                "--overwrite",
                "--overwrite",
            ],
            "--overwrite",
        ),
        (
            [
                "probe",
                "--route",
                route,
                "--live",
                "--live",
                "--output",
                "qualification-reports/repeat.json",
            ],
            "--live",
        ),
    ]
    fake = FakeProbeClient()
    for argv, option in cases:
        rc = main(
            argv,
            settings=settings,
            client_factory=lambda: fake,
        )
        captured = capsys.readouterr()
        assert rc == 2
        assert f"{option} may not be repeated" in captured.err
        assert "Traceback" not in captured.err
        assert captured.out == ""
        assert fake.calls == []
        assert not (tmp_path / "qualification-reports").exists()


def test_cli_serialization_validation_and_write_errors_are_safe(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)
    _, report = valid_report(settings)
    destination = tmp_path / "qualification-reports" / "failure.json"

    async def return_report(settings_arg, entry, client, *, created_at=None):
        return report

    monkeypatch.setattr(cli_module, "run_probe", return_report)
    bad_probe = report.probes[0].model_copy(
        update={"latency_ms": float("nan")}
    )
    bad_report = report.model_copy(update={
        "probes": (bad_probe, *report.probes[1:])
    })

    async def return_bad_report(
        settings_arg, entry, client, *, created_at=None
    ):
        return bad_report

    fake = FakeProbeClient()
    monkeypatch.setattr(cli_module, "run_probe", return_bad_report)
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: fake,
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "Traceback" not in captured.err
    assert "nan" not in captured.err.lower()
    assert "report serialization failed" in captured.err
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []

    class SecretModel(BaseModel):
        value: int

    try:
        SecretModel(value="SECRET_VALIDATION_VALUE")
    except ValidationError as exc:
        validation_error = exc

    def raise_validation(*args, **kwargs):
        raise validation_error

    monkeypatch.setattr(cli_module, "run_probe", return_report)
    monkeypatch.setattr(cli_module, "write_report", raise_validation)
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: FakeProbeClient(),
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "report validation failed" in captured.err
    assert "SECRET_VALIDATION_VALUE" not in captured.err
    assert "Traceback" not in captured.err
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []

    def raise_write(*args, **kwargs):
        raise PermissionError("SECRET_WRITE_VALUE")

    monkeypatch.setattr(cli_module, "write_report", raise_write)
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: FakeProbeClient(),
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "could not write report (PermissionError)" in captured.err
    assert "SECRET_WRITE_VALUE" not in captured.err
    assert "Traceback" not in captured.err
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_cli_factory_settings_and_selection_errors_do_not_leak_secrets(
    monkeypatch, capsys, tmp_path
):
    settings = make_settings()
    monkeypatch.chdir(tmp_path)

    def bad_factory():
        raise RuntimeError("SECRET_FACTORY_VALUE")

    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            "qualification-reports/factory.json",
        ],
        settings=settings,
        client_factory=bad_factory,
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "could not create provider client (RuntimeError)" in captured.err
    assert "SECRET_FACTORY_VALUE" not in captured.err
    assert "Traceback" not in captured.err
    root = tmp_path / "qualification-reports"
    assert list(root.iterdir()) == []

    def bad_settings(*args, **kwargs):
        raise ValueError("SECRET_CONFIG_VALUE")

    monkeypatch.setattr(cli_module, "Settings", bad_settings)
    rc = main(["list"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "configuration could not be loaded (ValueError)" in captured.err
    assert "SECRET_CONFIG_VALUE" not in captured.err
    assert "Traceback" not in captured.err

    rc = main(
        ["dry-run", "--route", "groq/SECRET_ROUTE_VALUE"],
        settings=settings,
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "SECRET_ROUTE_VALUE" not in captured.err
    assert "Traceback" not in captured.err


def test_genuine_runner_reports_validate_with_complete_and_diagnostic_suites():
    settings, report = valid_report()
    assert report.result == "pending_manual_review"
    assert report.calibration.status == "measured"
    assert report.probe_suite_version == probe_suite_version()
    assert report.identity.identity_source == "configured_identity_catalog"
    validated = QualificationReport.model_validate_json(report_json(report))
    assert validated.model_dump() == report.model_dump()

    entry = select_fixed_route(
        settings, provider=GROQ_20B[0], model=GROQ_20B[1]
    )
    fingerprint = settings.configuration_fingerprint_for(entry.route)
    incomplete_cases = (
        (),
        report.probes[:1],
        (
            report.probes[0].model_copy(update={"case_id": "diagnostic_alias"}),
            report.probes[1],
            report.probes[2],
        ),
    )
    for probes in incomplete_cases:
        diagnostic = build_report(
            settings,
            entry,
            probes,
            fingerprint=fingerprint,
            fingerprint_after=fingerprint,
            created_at=FIXED_AT,
        )
        assert diagnostic.result == "incomplete"
        assert diagnostic.calibration.status != "measured"
        parsed = QualificationReport.model_validate_json(
            report_json(diagnostic)
        )
        assert parsed.result == "incomplete"


def test_coherent_multifield_calibration_forgeries_are_rejected():
    _, report = valid_report()
    base = json.loads(report_json(report))
    forgeries = []

    all_measured_marked_insufficient = copy.deepcopy(base)
    all_measured_marked_insufficient["calibration"].update({
        "status": "insufficient_measurements",
        "allowance_tokens": None,
        "source": None,
    })
    all_measured_marked_insufficient["result"] = "incomplete"
    all_measured_marked_insufficient["manual_import"].update({
        "status": "incomplete",
        "input_calibration": None,
    })
    forgeries.append((
        "all-measured-marked-insufficient",
        all_measured_marked_insufficient,
    ))

    coherent_measurement_forgery = copy.deepcopy(base)
    for measurement in coherent_measurement_forgery["calibration"]["measurements"]:
        measurement["local_estimate_tokens"] -= 1
        measurement["difference_tokens"] += 1
    coherent_measurement_forgery["calibration"]["allowance_tokens"] += 1
    forgeries.append((
        "coherent-measurement-and-allowance",
        coherent_measurement_forgery,
    ))

    swapped_order = copy.deepcopy(base)
    swapped_order["probes"][0], swapped_order["probes"][1] = (
        swapped_order["probes"][1],
        swapped_order["probes"][0],
    )
    swapped_order["calibration"]["measurements"][0], (
        swapped_order["calibration"]["measurements"][1]
    ) = (
        swapped_order["calibration"]["measurements"][1],
        swapped_order["calibration"]["measurements"][0],
    )
    forgeries.append(("swapped-case-order", swapped_order))

    renamed_cases = copy.deepcopy(base)
    for index, probe in enumerate(renamed_cases["probes"]):
        probe["case_id"] = f"forged_case_{index}"
        renamed_cases["calibration"]["measurements"][index]["case_id"] = (
            f"forged_case_{index}"
        )
    forgeries.append(("renamed-cases-measured", renamed_cases))

    changed_suite_version = copy.deepcopy(base)
    changed_suite_version["probe_suite_version"] = "qualification-probe-suite.v2"
    changed_suite_version["calibration"]["probe_suite_version"] = (
        "qualification-probe-suite.v2"
    )
    forgeries.append(("changed-suite-version", changed_suite_version))

    changed_content = copy.deepcopy(base)
    for probe in changed_content["probes"]:
        probe["description"] = "Changed synthetic probe description."
        probe["system"] = "Changed synthetic probe system prompt."
        probe["prompt"] = probe["prompt"] + " changed"
    forgeries.append(("changed-canonical-probe-content", changed_content))

    changed_source = copy.deepcopy(base)
    forged_source = "configured forged source"
    changed_source["calibration"]["source"] = forged_source
    changed_source["manual_import"]["input_calibration"]["source"] = (
        forged_source
    )
    forgeries.append(("changed-calibration-source", changed_source))

    shortened = copy.deepcopy(base)
    shortened["probes"].pop()
    shortened["calibration"]["measurements"].pop()
    shortened["calibration"]["valid_measurements"] = 2
    shortened["calibration"]["case_count"] = 2
    shortened["usage"].update({
        "cases_with_prompt_usage": 2,
        "cases_with_complete_usage": 2,
        "total_cases": 2,
    })
    shortened["capabilities"]["output_cap_probe"].update({
        "successful_cases": 2,
        "total_cases": 2,
    })
    forgeries.append(("shortened-measured-suite", shortened))

    changed_cap = copy.deepcopy(base)
    changed_cap["capabilities"]["output_cap_probe"]["max_tokens"] = 64
    for probe in changed_cap["probes"]:
        probe["max_tokens"] = 64
    forgeries.append(("changed-output-cap", changed_cap))

    for name, forged in forgeries:
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(forged))


def test_capability_provenance_consistency_accepts_legitimate_and_rejects_conflicts():
    probe = OutputCapProbe(
        max_tokens=OUTPUT_CAP_TOKENS,
        successful_cases=3,
        total_cases=3,
        proves_chat_completion_at_cap=True,
    )
    partial = CapabilitiesReport(
        context_window=12345,
        max_output_tokens=None,
        source="documented",
        evidence_kind="documented",
        context_window_provenance="documented",
        max_output_tokens_provenance="unknown",
        unknown=("max_output_tokens",),
        output_cap_probe=probe,
    )
    assert partial.context_window_status == "documented"
    assert partial.max_output_tokens_status == "unknown"
    unknown_without_source = CapabilitiesReport(
        source=None,
        evidence_kind="unknown",
        context_window_provenance="unknown",
        max_output_tokens_provenance="unknown",
        unknown=("context_window", "max_output_tokens"),
        output_cap_probe=probe,
    )
    assert unknown_without_source.source is None
    unknown_with_source = unknown_without_source.model_copy(
        update={"source": "unknown"}
    )
    assert unknown_with_source.source == "unknown"

    valid = dict(
        context_window=12345,
        max_output_tokens=None,
        source="documented",
        evidence_kind="documented",
        context_window_provenance="documented",
        max_output_tokens_provenance="unknown",
        unknown=("max_output_tokens",),
        output_cap_probe=probe,
    )
    invalid_cases = [
        {"source": None},
        {"source": "unknown"},
        {"context_window_provenance": "measured"},
        {"context_window_provenance": "unknown"},
        {"max_output_tokens_provenance": "documented"},
        {"evidence_kind": "unknown"},
        {"unknown": ()},
        {"context_window": None, "context_window_provenance": "unknown",
         "unknown": ("context_window", "max_output_tokens")},
    ]
    for changes in invalid_cases:
        values = {**valid, **changes}
        with pytest.raises(ValidationError):
            CapabilitiesReport(**values)
    for changes in (
        {"context_window": 12345},
        {"source": "documented"},
    ):
        values = {
            "source": None,
            "evidence_kind": "unknown",
            "context_window_provenance": "unknown",
            "max_output_tokens_provenance": "unknown",
            "unknown": ("context_window", "max_output_tokens"),
            "output_cap_probe": probe,
            **changes,
        }
        with pytest.raises(ValidationError):
            CapabilitiesReport(**values)
    with pytest.raises(ValidationError):
        CapabilitiesReport(
            source="documented",
            evidence_kind="documented",
            context_window_provenance="unknown",
            max_output_tokens_provenance="unknown",
            unknown=("context_window", "max_output_tokens"),
            output_cap_probe=probe,
        )


def test_report_level_capability_and_manual_import_provenance_consistency():
    settings = make_settings()
    settings.model_route_capabilities = (
        ModelRouteCapabilities(
            provider=GROQ_20B[0],
            model=GROQ_20B[1],
            context_window=1234,
            source="SECRET_PARTIAL_CAPABILITY_SOURCE",
        ),
    )
    entry = select_fixed_route(
        settings, provider=GROQ_20B[0], model=GROQ_20B[1]
    )
    report = asyncio.run(
        run_probe(settings, entry, FakeProbeClient(), created_at=FIXED_AT)
    )
    assert report.capabilities.context_window == 1234
    assert report.capabilities.max_output_tokens is None
    assert report.capabilities.evidence_kind == "configured_operator_evidence"
    assert report.capabilities.context_window_provenance == (
        "configured_operator_evidence"
    )
    assert report.capabilities.max_output_tokens_provenance == "unknown"
    assert report.capabilities.source == "configured_operator_evidence"
    assert report.capabilities.unknown == ("max_output_tokens",)
    assert report.manual_import.capability_source == (
        "configured_operator_evidence"
    )
    QualificationReport.model_validate_json(report_json(report))

    settings_unknown = make_settings()
    settings_unknown.model_route_capabilities = (
        ModelRouteCapabilities(
            provider="groq",
            model="openai/gpt-oss-120b",
            context_window=1234,
            max_output_tokens=567,
            source="unrelated route",
        ),
    )
    entry_unknown = select_fixed_route(
        settings_unknown, provider=GROQ_20B[0], model=GROQ_20B[1]
    )
    unknown_report = asyncio.run(
        run_probe(
            settings_unknown,
            entry_unknown,
            FakeProbeClient(),
            created_at=FIXED_AT,
        )
    )
    payload = json.loads(report_json(unknown_report))
    payload["capabilities"]["source"] = "unknown"
    payload["manual_import"]["capability_source"] = "unknown"
    QualificationReport.model_validate_json(json.dumps(payload))

    for key in (("capabilities", "source"),
                ("manual_import", "capability_source")):
        forged = copy.deepcopy(payload)
        forged[key[0]][key[1]] = "documented"
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(forged))


def test_identity_source_provenance_is_fixed_end_to_end(
    monkeypatch, capsys, tmp_path
):
    fake_secrets = (
        "SECRET_IDENTITY_CATALOG_AUTH_HEADER",
        "SECRET_IDENTITY_RESPONSE_SOURCE",
    )
    settings = make_settings()
    settings.model_identity_catalog = tuple(
        item.model_copy(update={"source": fake_secrets[0]})
        for item in settings.model_identity_catalog
    )
    entry = select_fixed_route(
        settings, provider=GROQ_20B[0], model=GROQ_20B[1]
    )
    fake = FakeProbeClient({
        index: result_for(
            settings,
            entry.route,
            identity_source=fake_secrets[0],
        )
        for index in range(3)
    })
    report = asyncio.run(
        run_probe(settings, entry, fake, created_at=FIXED_AT)
    )
    assert report.identity.verified is True
    assert report.identity.identity_source == "configured_identity_catalog"
    assert all(
        probe.identity.identity_source == "configured_identity_catalog"
        for probe in report.probes
    )
    assert report.manual_import.reported_identity.source == IDENTITY_SOURCE
    text = report_json(report)
    for secret in fake_secrets:
        assert secret not in text
        assert secret not in report.model_dump_json()

    unverified_result = result_for(
        settings,
        entry.route,
        identity_source=fake_secrets[1],
        actual_model=None,
        canonical_model_id=None,
        identity_confirmed=False,
    )
    unverified = asyncio.run(run_probe(
        settings,
        entry,
        FakeProbeClient({0: unverified_result, 1: unverified_result,
                         2: unverified_result}),
        created_at=FIXED_AT,
    ))
    assert unverified.identity.verified is False
    assert unverified.identity.identity_source is None
    assert all(
        probe.identity.identity_source is None for probe in unverified.probes
    )
    assert all(
        secret not in report_json(unverified) for secret in fake_secrets
    )
    unverified_payload = json.loads(report_json(unverified))
    for mismatched_source in ("unknown", "provider_response"):
        forged = copy.deepcopy(unverified_payload)
        forged["identity"]["identity_source"] = mismatched_source
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(forged))

    for fixed_label in ("provider_response", "unknown"):
        fixed_result = result_for(
            settings,
            entry.route,
            identity_source=fixed_label,
            actual_model=None,
            canonical_model_id=None,
            identity_confirmed=False,
        )
        fixed_report = asyncio.run(run_probe(
            settings,
            entry,
            FakeProbeClient({0: fixed_result, 1: fixed_result,
                             2: fixed_result}),
            created_at=FIXED_AT,
        ))
        assert fixed_report.identity.verified is False
        assert fixed_report.identity.identity_source == fixed_label
        assert all(
            probe.identity.identity_source == fixed_label
            for probe in fixed_report.probes
        )
        assert fixed_label in report_json(fixed_report)

    monkeypatch.chdir(tmp_path)
    destination = tmp_path / "qualification-reports" / "identity.json"
    cli_fake = FakeProbeClient({
        index: result_for(
            settings,
            entry.route,
            identity_source=fake_secrets[0],
        )
        for index in range(3)
    })
    rc = main(
        [
            "probe",
            "--route",
            f"{GROQ_20B[0]}/{GROQ_20B[1]}",
            "--live",
            "--output",
            str(destination),
        ],
        settings=settings,
        client_factory=lambda: cli_fake,
        now=FIXED_AT,
    )
    captured = capsys.readouterr()
    assert rc == 0
    disk_text = destination.read_text(encoding="utf-8")
    assert '"identity_source": "configured_identity_catalog"' in disk_text
    for secret in fake_secrets:
        assert secret not in captured.out
        assert secret not in captured.err
        assert secret not in disk_text

    base = json.loads(text)
    mutation_paths = [
        ("identity", "identity_source"),
        ("probes", 0, "identity", "identity_source"),
        ("manual_import", "reported_identity", "source"),
        ("calibration", "source"),
        ("manual_import", "input_calibration", "source"),
    ]
    for path in mutation_paths:
        forged = copy.deepcopy(base)
        target = forged
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = fake_secrets[1]
        with pytest.raises(ValidationError):
            QualificationReport.model_validate_json(json.dumps(forged))

    with pytest.raises(ValidationError):
        IdentityReport(
            requested_provider=GROQ_20B[0],
            requested_model=GROQ_20B[1],
            response_provider=GROQ_20B[0],
            raw_model=GROQ_20B[1],
            canonical_model_id="canonical",
            verified=True,
            raw_model_matches_requested=True,
            identity_source=fake_secrets[1],
        )
    with pytest.raises(ValidationError):
        ReportedIdentityPreview(
            provider=GROQ_20B[0],
            model=GROQ_20B[1],
            canonical_id="canonical",
            source=fake_secrets[1],
            observed_at=FIXED_AT,
            configuration_fingerprint="a" * 64,
            probe_suite_version=probe_suite_version(),
        )
    with pytest.raises(ValidationError):
        InputCalibrationPreview(
            allowance_tokens=1,
            source=fake_secrets[1],
            observed_at=FIXED_AT,
            configuration_fingerprint="a" * 64,
            probe_suite_version=probe_suite_version(),
        )


def test_windows_component_utf16_lengths_boundaries_and_aliases(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    limit = 255
    exact = "a" * limit
    assert len(report_module._encode_windows_component(exact)) == limit * 2
    with pytest.raises(OutputPathError):
        report_module._encode_windows_component("a" * (limit + 1))

    supplementary = "😀" * 127 + "a"
    assert len(supplementary) == 128
    assert len(report_module._encode_windows_component(supplementary)) == 510
    with pytest.raises(OutputPathError):
        report_module._encode_windows_component("😀" * 128)
    with pytest.raises(OutputPathError):
        report_module._encode_windows_component("a" * 32768)
    with pytest.raises(OutputPathError):
        report_module._encode_windows_component("😀" * 16384)
    with pytest.raises(OutputPathError):
        report_module._encode_windows_component("\ud800")

    report_module._validate_component("a" * 250 + ".json", filename=True)
    with pytest.raises(OutputPathError):
        report_module._validate_component(
            "a" * 251 + ".json", filename=True
        )
    report_module._validate_component("😀" * 125 + ".json", filename=True)
    with pytest.raises(OutputPathError):
        report_module._validate_component(
            "😀" * 126 + ".json", filename=True
        )
    for alias in ("report.json.", "report.json ", "CON.json", "aux.json"):
        with pytest.raises(OutputPathError):
            report_module._validate_component(alias, filename=True)
    _, parts = report_module._lexical_output_parts(
        "qualification-reports/" + exact + "/report.json"
    )
    assert parts[0] == exact
    with pytest.raises(OutputPathError):
        report_module._lexical_output_parts(
            "qualification-reports/" + ("a" * 256) + "/report.json"
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows native path helpers")
def test_windows_open_relative_and_rename_helpers_reject_bad_names(
    monkeypatch,
):
    class ForbiddenNtdll:
        def __getattr__(self, name):
            raise AssertionError(f"native call reached: {name}")

    monkeypatch.setattr(report_module, "_ntdll", ForbiddenNtdll())
    for bad in ("a" * 256, "😀" * 128, "a" * 32768, "\ud800"):
        with pytest.raises(OutputPathError):
            report_module._open_relative(
                123,
                bad,
                access=0,
                share=0,
                disposition=1,
                options=0,
                attributes=0,
            )
        with pytest.raises(OutputPathError):
            report_module._build_rename_information(
                123, bad, replace=False
            )
        with pytest.raises(OutputPathError):
            report_module._rename_relative(123, 456, bad, replace=False)
    with pytest.raises(OutputPathError):
        report_module._build_rename_information(
            0, "valid.json", replace=False
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows FILE_RENAME ABI")
def test_windows_file_rename_information_layout_and_relative_allocation():
    from ctypes import wintypes

    struct = report_module._FILE_RENAME_INFORMATION
    assert ctypes.sizeof(ctypes.c_void_p) == 8
    assert struct._fields_ == [
        ("ReplaceIfExists", wintypes.BOOLEAN),
        ("RootDirectory", wintypes.HANDLE),
        ("FileNameLength", wintypes.ULONG),
        ("FileName", wintypes.WCHAR * 1),
    ]
    assert (
        struct.ReplaceIfExists.offset,
        struct.RootDirectory.offset,
        struct.FileNameLength.offset,
        struct.FileName.offset,
    ) == (0, 8, 16, 20)
    assert ctypes.sizeof(struct) == 24
    assert report_module._FILE_RENAME_INFORMATION_SIZE == 24
    assert report_module._FILE_RENAME_INFORMATION_FILENAME_OFFSET == 20

    for destination in (
        "a.json",
        "a" * 250 + ".json",
        "😀" * 125 + ".json",
    ):
        encoded = destination.encode("utf-16-le")
        buffer, buffer_size = report_module._build_rename_information(
            0x1234, destination, replace=True
        )
        info = struct.from_buffer(buffer)
        raw = ctypes.string_at(ctypes.addressof(buffer), buffer_size)
        assert buffer_size == ctypes.sizeof(struct) + len(encoded)
        assert info.ReplaceIfExists == 1
        assert info.RootDirectory == 0x1234
        assert info.FileNameLength == len(encoded)
        assert raw[20:20 + len(encoded)] == encoded


def test_windows_publication_fails_closed_unsupported_platform_and_arch(
    monkeypatch,
):
    with monkeypatch.context() as patch:
        patch.setattr(report_module.os, "name", "posix")
        with pytest.raises(OutputPathError, match="platform"):
            report_module._require_windows_publication()
    with monkeypatch.context() as patch:
        patch.setattr(report_module.ctypes, "sizeof", lambda _: 4)
        with pytest.raises(OutputPathError, match="64-bit"):
            report_module._require_windows_publication()


@pytest.mark.skipif(os.name != "nt", reason="Windows symlink-specific coverage")
def test_windows_file_symlink_escape_when_privilege_available(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "qualification-reports"
    root.mkdir()
    outside = tmp_path / "outside-symlink-target"
    outside.mkdir()
    protected = outside / "protected.json"
    protected.write_text("outside report", encoding="utf-8")
    link = root / "linked.json"
    try:
        os.symlink(protected, link)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip(
                "Windows symlink creation denied by host privilege policy "
                "(error 1314); junction/reparse coverage remains active"
            )
        raise
    try:
        with pytest.raises(OutputPathError):
            resolve_output_path("qualification-reports/linked.json")
        with pytest.raises(OutputPathError):
            prepare_output_path(
                "qualification-reports/linked.json", overwrite=True
            )
        assert protected.read_text(encoding="utf-8") == "outside report"
    finally:
        os.unlink(link)


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-based publication")
def test_cancellation_during_rename_after_native_success_preserves_report(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _, report = valid_report()
    root = tmp_path / "qualification-reports"
    root.mkdir()
    target = root / "race.json"
    real_rename = report_module._rename_relative

    def interrupt_after_native_rename(
        parent, temp_handle, destination, *, replace
    ):
        real_rename(parent, temp_handle, destination, replace=replace)
        raise KeyboardInterrupt("during native rename return")

    monkeypatch.setattr(
        report_module, "_rename_relative", interrupt_after_native_rename
    )
    with pytest.raises(KeyboardInterrupt):
        write_report(report, target, overwrite=False)
    assert QualificationReport.model_validate_json(
        target.read_text(encoding="utf-8")
    ).result == "pending_manual_review"
    assert [item.name for item in root.iterdir()] == [target.name]

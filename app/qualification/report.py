"""JSON serialization and safe report-file handling.

All reports live exclusively inside ``qualification-reports/`` relative to the
current working directory.  Path containment is checked after normalization
and resolution, and symlinks/junctions in the report path are rejected.  File
publication always goes through a fully written and fsynced temporary file in
the same directory.
"""
import json
import os
import re
import stat
import time
from pathlib import Path

from .models import REPORT_SCHEMA_VERSION, QualificationReport


REPORTS_DIRECTORY = "qualification-reports"
_TEMP_PREFIX = ".qualification-report-"
_INVALID_COMPONENT_CHARS = frozenset('<>:"/\\|?*')
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
})
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")
_WINDOWS_COMPONENT_LIMIT_CODE_UNITS = 255
_WINDOWS_COMPONENT_LIMIT_BYTES = _WINDOWS_COMPONENT_LIMIT_CODE_UNITS * 2
_USHORT_MAX = 0xFFFF
_ULONG_MAX = 0xFFFFFFFF


class OutputPathError(ValueError):
    """The requested report destination is not a safe confined path."""


def _encode_windows_component(component: str) -> bytes:
    """Validate a Windows path component without truncation or aliasing.

    NTFS allows at most 255 UTF-16 code units per component, independent of
    Python's Unicode code-point count.  Encoding is strict so lone surrogates
    fail closed, supplementary characters count as two UTF-16 code units and
    oversized components are rejected before any native path call (including
    values that would wrap a 16-bit UNICODE_STRING length).
    """
    if (type(component) is not str or not component or "\x00" in component
            or component in (".", "..")
            or any(char in component for char in "/\\:")):
        raise OutputPathError("output path contains an invalid component")
    try:
        encoded = component.encode("utf-16-le", errors="strict")
    except UnicodeEncodeError as exc:
        raise OutputPathError(
            "output path component contains invalid Unicode text"
        ) from exc
    code_units = len(encoded) // 2
    if (len(encoded) % 2 != 0
            or code_units > _WINDOWS_COMPONENT_LIMIT_CODE_UNITS
            or len(encoded) > _WINDOWS_COMPONENT_LIMIT_BYTES):
        raise OutputPathError(
            "output path component exceeds the Windows limit of "
            "255 UTF-16 code units"
        )
    return encoded


def _checked_ushort_length(value: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _USHORT_MAX:
        raise OutputPathError(f"invalid native {label} length")
    return value


def _checked_ulong_length(value: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _ULONG_MAX:
        raise OutputPathError(f"invalid native {label} length")
    return value


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import ntpath
    import secrets

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")

    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _OBJ_CASE_INSENSITIVE = 0x40
    _OBJ_DONT_REPARSE = 0x1000
    _FILE_LIST_DIRECTORY = 0x1
    _FILE_ADD_FILE = 0x2
    _FILE_ADD_SUBDIRECTORY = 0x4
    _FILE_TRAVERSE = 0x20
    _FILE_READ_ATTRIBUTES = 0x80
    _FILE_WRITE_DATA = 0x2
    _SYNCHRONIZE = 0x100000
    _DELETE = 0x10000
    _DIR_ACCESS = (
        _FILE_LIST_DIRECTORY
        | _FILE_ADD_FILE
        | _FILE_ADD_SUBDIRECTORY
        | _FILE_TRAVERSE
        | _FILE_READ_ATTRIBUTES
        | _SYNCHRONIZE
    )
    _TEMP_ACCESS = (
        _FILE_WRITE_DATA | _FILE_READ_ATTRIBUTES | _DELETE | _SYNCHRONIZE
    )
    _FILE_SHARE_READ_WRITE = 3
    _FILE_ATTRIBUTE_DIRECTORY = 0x10
    _FILE_ATTRIBUTE_NORMAL = 0x80
    _FILE_ATTRIBUTE_REPARSE_POINT = 0x400
    _FILE_OPEN = 1
    _FILE_CREATE = 2
    _FILE_OPEN_IF = 3
    _FILE_DIRECTORY_FILE = 0x1
    _FILE_NON_DIRECTORY_FILE = 0x40
    _FILE_SYNCHRONOUS_IO_NONALERT = 0x20
    _FILE_OPEN_REPARSE_POINT = 0x200000
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _FILE_TYPE_DISK = 1
    _FILE_RENAME_INFORMATION_CLASS = 10
    _FILE_DISPOSITION_INFORMATION_CLASS = 13

    _STATUS_OBJECT_NAME_COLLISION = 0xC0000035
    _STATUS_OBJECT_NAME_EXISTS = 0x40000000
    _STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034
    _STATUS_OBJECT_PATH_NOT_FOUND = 0xC000003A
    _STATUS_ACCESS_DENIED = 0xC0000022
    _STATUS_SHARING_VIOLATION = 0xC0000043
    _STATUS_DELETE_PENDING = 0xC0000056
    _STATUS_CANNOT_DELETE = 0xC0000121
    _STATUS_NOT_A_DIRECTORY = 0xC0000103
    _STATUS_FILE_IS_A_DIRECTORY = 0xC00000BA
    _STATUS_REPARSE_POINT_ENCOUNTERED = 0xC000050B
    _STATUS_REPARSE = 0x00000104

    class _UNICODE_STRING(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", wintypes.LPWSTR),
        ]

    class _OBJECT_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.ULONG),
            ("RootDirectory", wintypes.HANDLE),
            ("ObjectName", ctypes.POINTER(_UNICODE_STRING)),
            ("Attributes", wintypes.ULONG),
            ("SecurityDescriptor", ctypes.c_void_p),
            ("SecurityQualityOfService", ctypes.c_void_p),
        ]

    class _IO_STATUS_BLOCK(ctypes.Structure):
        class _StatusUnion(ctypes.Union):
            _fields_ = [
                ("Status", ctypes.c_int32),
                ("Pointer", ctypes.c_void_p),
            ]

        _anonymous_ = ("_status",)
        _fields_ = [
            ("_status", _StatusUnion),
            ("Information", ctypes.c_size_t),
        ]

    class _FILE_RENAME_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("ReplaceIfExists", wintypes.BOOLEAN),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.ULONG),
            ("FileName", wintypes.WCHAR * 1),
        ]

    # Derive native offsets and size from the ABI structure declaration.
    _FILE_RENAME_INFORMATION_SIZE = ctypes.sizeof(_FILE_RENAME_INFORMATION)
    _FILE_RENAME_INFORMATION_FILENAME_OFFSET = (
        _FILE_RENAME_INFORMATION.FileName.offset
    )

    class _BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _kernel32.WriteFile.restype = wintypes.BOOL
    _kernel32.FlushFileBuffers.argtypes = [wintypes.HANDLE]
    _kernel32.FlushFileBuffers.restype = wintypes.BOOL
    _kernel32.GetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_BY_HANDLE_FILE_INFORMATION),
    ]
    _kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    _kernel32.GetFileType.argtypes = [wintypes.HANDLE]
    _kernel32.GetFileType.restype = wintypes.DWORD
    _kernel32.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    _kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD

    _ntdll.NtCreateFile.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.ULONG,
        ctypes.POINTER(_OBJECT_ATTRIBUTES),
        ctypes.POINTER(_IO_STATUS_BLOCK),
        ctypes.c_void_p,
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        wintypes.ULONG,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]
    _ntdll.NtCreateFile.restype = ctypes.c_int32
    _ntdll.NtSetInformationFile.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_IO_STATUS_BLOCK),
        ctypes.c_void_p,
        wintypes.ULONG,
        wintypes.ULONG,
    ]
    _ntdll.NtSetInformationFile.restype = ctypes.c_int32


def report_json(report: QualificationReport) -> str:
    """Serialize and re-validate the strict schema before any file write."""
    text = json.dumps(
        report.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    validated = QualificationReport.model_validate_json(text)
    if validated.schema_version != REPORT_SCHEMA_VERSION:
        raise ValueError("unsupported report schema version")
    return text


def report_schema() -> dict:
    return QualificationReport.model_json_schema()


def _safe_component(value: str, limit: int = 120) -> str:
    value = re.sub(r"[^A-Za-z0-9._@-]+", "_", value).strip("._")
    return (value or "route")[:limit]


def default_report_path(provider: str, model: str, directory=REPORTS_DIRECTORY):
    return Path(directory) / (
        f"{_safe_component(provider)}--{_safe_component(model)}.json"
    )


def _raw_path_text(path) -> str:
    if isinstance(path, os.PathLike):
        text = os.fspath(path)
    elif isinstance(path, str):
        text = path
    else:
        raise OutputPathError("output path must be a filesystem path")
    if isinstance(text, bytes):
        raise OutputPathError("output path must be text")
    if not text or not text.strip():
        raise OutputPathError("output path must not be blank")
    if text != text.strip():
        raise OutputPathError("output path must not have surrounding whitespace")
    if "\x00" in text:
        raise OutputPathError("output path contains an invalid character")
    return text


def _check_raw_path_syntax(text: str) -> None:
    if text.endswith(("/", "\\")):
        raise OutputPathError("output path must name a .json file")
    if text.startswith(("\\\\", "//", "\\/", "/\\")):
        raise OutputPathError("UNC or device output paths are not allowed")
    raw_parts = re.split(r"[\\/]+", text)
    if any(part == ".." for part in raw_parts):
        raise OutputPathError("output path traversal is not allowed")
    if any(
        part not in ("", ".")
        and (part.endswith((".", " "))
             or part.split(".", 1)[0].rstrip(" .").upper()
             in _WINDOWS_RESERVED_NAMES)
        for part in raw_parts
    ):
        raise OutputPathError("output path contains an unsafe component")
    if _DRIVE_PREFIX.match(text):
        if len(text) < 3 or text[2] not in "\\/":
            raise OutputPathError("drive-relative output paths are not allowed")


def _validate_component(part: str, *, filename: bool) -> None:
    if not part or part in (".", ".."):
        raise OutputPathError("output path contains an invalid component")
    _encode_windows_component(part)
    if any(
        character in _INVALID_COMPONENT_CHARS or ord(character) < 32
        for character in part
    ):
        raise OutputPathError("output path contains an invalid character")
    if part.endswith((".", " ")):
        raise OutputPathError(
            "output path components must not end with a dot or space"
        )
    if part.split(".", 1)[0].rstrip(" .").upper() in _WINDOWS_RESERVED_NAMES:
        raise OutputPathError("output path uses a reserved filename")
    if filename:
        if not part.lower().endswith(".json"):
            raise OutputPathError("report output must use the .json extension")
        stem = part[:-len(".json")]
        if not stem.strip():
            raise OutputPathError("report output must use the .json extension")


def _lexical_absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _norm_text(path: Path) -> str:
    return os.path.normcase(os.path.normpath(os.fspath(path)))


def _is_within(root: Path, candidate: Path) -> bool:
    root_text = _norm_text(root)
    candidate_text = _norm_text(candidate)
    try:
        common = os.path.commonpath((root_text, candidate_text))
    except ValueError:
        return False
    return common == root_text and candidate_text != root_text


def _reports_root() -> Path:
    return _lexical_absolute(Path.cwd() / REPORTS_DIRECTORY)


def _lstat_checked(path: Path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise OutputPathError("output path cannot be inspected safely") from exc


def _is_link_or_reparse(st) -> bool:
    if st is None:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attributes = getattr(st, "st_file_attributes", 0)
    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_point)


def _validate_output_path(path) -> tuple[Path, tuple[str, ...]]:
    text = _raw_path_text(path)
    _check_raw_path_syntax(text)
    candidate_abs = _lexical_absolute(Path(text))
    root_abs = _reports_root()
    if not _is_within(root_abs, candidate_abs):
        raise OutputPathError(
            f"output path must be inside {REPORTS_DIRECTORY}/"
        )

    try:
        relative_text = os.path.relpath(
            os.fspath(candidate_abs), os.fspath(root_abs)
        )
    except ValueError as exc:
        raise OutputPathError(
            f"output path must be inside {REPORTS_DIRECTORY}/"
        ) from exc
    rel_parts = tuple(Path(relative_text).parts)
    if not rel_parts or any(
        part in ("", ".", "..") for part in rel_parts
    ):
        raise OutputPathError(
            f"output path must name a file inside {REPORTS_DIRECTORY}/"
        )
    for part in rel_parts[:-1]:
        _validate_component(part, filename=False)
    _validate_component(rel_parts[-1], filename=True)

    chain = [root_abs]
    current = root_abs
    for part in rel_parts:
        current = current / part
        chain.append(current)
    for index, item in enumerate(chain):
        st = _lstat_checked(item)
        if st is None:
            break
        if _is_link_or_reparse(st):
            raise OutputPathError(
                "output path must not traverse symlinks or junctions"
            )
        if index < len(chain) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise OutputPathError("output parent is not a directory")
        elif stat.S_ISDIR(st.st_mode):
            raise OutputPathError("output path is a directory")
        elif not stat.S_ISREG(st.st_mode):
            raise OutputPathError("output path is not a regular file")

    try:
        resolved_root = root_abs.resolve(strict=False)
        resolved_candidate = candidate_abs.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise OutputPathError("output path cannot be resolved safely") from exc
    if not _is_within(resolved_root, resolved_candidate):
        raise OutputPathError(
            f"output path resolves outside {REPORTS_DIRECTORY}/"
        )
    return candidate_abs, rel_parts


def resolve_output_path(path) -> Path:
    """Validate an output destination without creating files or directories."""
    candidate_abs, _ = _validate_output_path(path)
    return candidate_abs


def _lexical_output_parts(path) -> tuple[Path, tuple[str, ...]]:
    """Validate path syntax and lexical confinement without touching the FS."""
    text = _raw_path_text(path)
    _check_raw_path_syntax(text)
    candidate_abs = _lexical_absolute(Path(text))
    root_abs = _reports_root()
    if not _is_within(root_abs, candidate_abs):
        raise OutputPathError(
            f"output path must be inside {REPORTS_DIRECTORY}/"
        )
    try:
        relative_text = os.path.relpath(
            os.fspath(candidate_abs), os.fspath(root_abs)
        )
    except ValueError as exc:
        raise OutputPathError(
            f"output path must be inside {REPORTS_DIRECTORY}/"
        ) from exc
    rel_parts = tuple(Path(relative_text).parts)
    if not rel_parts or any(
        part in ("", ".", "..") for part in rel_parts
    ):
        raise OutputPathError(
            f"output path must name a file inside {REPORTS_DIRECTORY}/"
        )
    for part in rel_parts[:-1]:
        _validate_component(part, filename=False)
    _validate_component(rel_parts[-1], filename=True)
    return candidate_abs, rel_parts


def _require_windows_publication() -> None:
    if os.name != "nt":
        raise OutputPathError(
            "secure report publication is unavailable on this platform"
        )
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OutputPathError(
            "secure report publication requires 64-bit Windows handles"
        )


def _nt_code(status: int) -> int:
    return status & 0xFFFFFFFF


def _nt_exception(status: int, *, kind: str) -> BaseException:
    code = _nt_code(status)
    if kind == "directory":
        if code in (
            _STATUS_REPARSE_POINT_ENCOUNTERED,
            _STATUS_REPARSE,
        ):
            return OutputPathError(
                "output path must not traverse symlinks or junctions"
            )
        if code == _STATUS_NOT_A_DIRECTORY:
            return OutputPathError("output parent is not a directory")
        if code in (
            _STATUS_ACCESS_DENIED,
            _STATUS_SHARING_VIOLATION,
        ):
            return OutputPathError(
                "report directory cannot be created or opened safely"
            )
        return OSError(
            f"report directory operation failed (NTSTATUS 0x{code:08X})"
        )
    if kind == "inspect":
        if code in (
            _STATUS_REPARSE_POINT_ENCOUNTERED,
            _STATUS_REPARSE,
        ):
            return OutputPathError(
                "output destination must not be a symlink or junction"
            )
        if code in (
            _STATUS_ACCESS_DENIED,
            _STATUS_SHARING_VIOLATION,
            _STATUS_DELETE_PENDING,
        ):
            return OutputPathError("output path cannot be inspected safely")
        return OSError(f"output path inspection failed (NTSTATUS 0x{code:08X})")
    if kind == "temp":
        if code in (
            _STATUS_ACCESS_DENIED,
            _STATUS_SHARING_VIOLATION,
            _STATUS_CANNOT_DELETE,
        ):
            return OutputPathError("report directory is not writable")
        return OSError(
            f"temporary report creation failed (NTSTATUS 0x{code:08X})"
        )
    if kind == "dispose":
        return OSError(
            f"temporary report cleanup failed (NTSTATUS 0x{code:08X})"
        )
    if kind == "rename":
        if code in (
            _STATUS_REPARSE_POINT_ENCOUNTERED,
            _STATUS_REPARSE,
            _STATUS_ACCESS_DENIED,
            _STATUS_SHARING_VIOLATION,
            _STATUS_CANNOT_DELETE,
            _STATUS_DELETE_PENDING,
        ):
            return OutputPathError(
                "output destination cannot be replaced safely"
            )
        if code in (
            _STATUS_OBJECT_NAME_COLLISION,
            _STATUS_OBJECT_NAME_EXISTS,
        ):
            return FileExistsError(
                "output file already exists (use --overwrite explicitly)"
            )
        return OSError(
            f"report publication failed (NTSTATUS 0x{code:08X})"
        )
    return OSError(f"Windows report operation failed (NTSTATUS 0x{code:08X})")


def _is_invalid_handle(handle) -> bool:
    return handle in (None, 0, _INVALID_HANDLE_VALUE)


def _close_handle(handle) -> None:
    if not _is_invalid_handle(handle):
        _kernel32.CloseHandle(handle)


def _get_handle_info(handle):
    info = _BY_HANDLE_FILE_INFORMATION()
    if not _kernel32.GetFileInformationByHandle(
        handle, ctypes.byref(info)
    ):
        raise OSError(
            ctypes.get_last_error(), "cannot inspect report handle"
        )
    return info


def _open_relative(
    parent,
    component: str,
    *,
    access: int,
    share: int,
    disposition: int,
    options: int,
    attributes: int,
):
    encoded = _encode_windows_component(component)
    length_bytes = _checked_ushort_length(len(encoded), "Length")
    maximum_bytes = _checked_ushort_length(len(encoded) + 2, "MaximumLength")
    if (length_bytes % 2 != 0 or length_bytes <= 0
            or maximum_bytes < length_bytes
            or maximum_bytes > _USHORT_MAX):
        raise OutputPathError("output path contains an invalid component")
    name_buffer = ctypes.create_string_buffer(
        encoded + b"\x00\x00", maximum_bytes
    )
    unicode_name = _UNICODE_STRING()
    unicode_name.Length = length_bytes
    unicode_name.MaximumLength = maximum_bytes
    unicode_name.Buffer = ctypes.cast(name_buffer, wintypes.LPWSTR)
    object_attributes = _OBJECT_ATTRIBUTES()
    object_attributes.Length = ctypes.sizeof(_OBJECT_ATTRIBUTES)
    object_attributes.RootDirectory = parent
    object_attributes.ObjectName = ctypes.pointer(unicode_name)
    object_attributes.Attributes = (
        _OBJ_CASE_INSENSITIVE | _OBJ_DONT_REPARSE
    )
    io_status = _IO_STATUS_BLOCK()
    handle = wintypes.HANDLE()
    status = _ntdll.NtCreateFile(
        ctypes.byref(handle),
        access,
        ctypes.byref(object_attributes),
        ctypes.byref(io_status),
        None,
        attributes,
        share,
        disposition,
        options,
        None,
        0,
    )
    return status, handle.value


class _WindowsDirectoryChain:
    def __init__(self, handles, parent, name):
        self.handles = handles
        self.parent = parent
        self.name = name

    def close(self) -> None:
        while self.handles:
            _close_handle(self.handles.pop())


def _open_directory_chain(
    rel_parts: tuple[str, ...], *, create: bool
) -> _WindowsDirectoryChain:
    _require_windows_publication()
    handles = []
    try:
        cwd = _kernel32.CreateFileW(
            ".",
            _DIR_ACCESS,
            _FILE_SHARE_READ_WRITE,
            None,
            3,
            _FILE_FLAG_BACKUP_SEMANTICS,
            None,
        )
        if _is_invalid_handle(cwd):
            raise OutputPathError(
                "current directory cannot be opened safely"
            )
        handles.append(int(cwd))
        info = _get_handle_info(cwd)
        if not info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
            raise OutputPathError(
                "current directory is not a directory"
            )
        parent = int(cwd)
        directory_components = (REPORTS_DIRECTORY, *rel_parts[:-1])
        for component in directory_components:
            status, handle = _open_relative(
                parent,
                component,
                access=_DIR_ACCESS,
                share=_FILE_SHARE_READ_WRITE,
                disposition=_FILE_OPEN_IF if create else _FILE_OPEN,
                options=(
                    _FILE_DIRECTORY_FILE
                    | _FILE_SYNCHRONOUS_IO_NONALERT
                    | _FILE_OPEN_REPARSE_POINT
                ),
                attributes=_FILE_ATTRIBUTE_DIRECTORY,
            )
            if status != 0:
                raise _nt_exception(status, kind="directory")
            handles.append(int(handle))
            info = _get_handle_info(handle)
            if info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
                raise OutputPathError(
                    "report directory must not be a symlink or junction"
                )
            if not info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
                raise OutputPathError("output parent is not a directory")
            parent = int(handle)
        return _WindowsDirectoryChain(handles, parent, rel_parts[-1])
    except BaseException:
        while handles:
            _close_handle(handles.pop())
        raise


def _write_all(handle, data: bytes) -> None:
    if not data:
        return
    buffer = ctypes.create_string_buffer(data, len(data))
    base = ctypes.addressof(buffer)
    offset = 0
    while offset < len(data):
        chunk = min(len(data) - offset, 0x40000000)
        written = wintypes.DWORD(0)
        ok = _kernel32.WriteFile(
            handle,
            ctypes.c_void_p(base + offset),
            chunk,
            ctypes.byref(written),
            None,
        )
        if not ok:
            raise OSError(
                ctypes.get_last_error(), "report data write failed"
            )
        if written.value == 0:
            raise OSError("report data write made no progress")
        offset += written.value


def _flush_file_handle(handle) -> None:
    if not _kernel32.FlushFileBuffers(handle):
        raise OSError(
            ctypes.get_last_error(), "report data flush failed"
        )


def _set_delete_disposition(handle) -> None:
    delete = ctypes.c_ubyte(1)
    io_status = _IO_STATUS_BLOCK()
    status = _ntdll.NtSetInformationFile(
        handle,
        ctypes.byref(io_status),
        ctypes.cast(ctypes.byref(delete), ctypes.c_void_p),
        1,
        _FILE_DISPOSITION_INFORMATION_CLASS,
    )
    if status != 0:
        raise _nt_exception(status, kind="dispose")


def _final_basename(handle):
    buffer = ctypes.create_unicode_buffer(32768)
    length = _kernel32.GetFinalPathNameByHandleW(
        handle, buffer, len(buffer), 0
    )
    if length == 0 or length >= len(buffer):
        return None
    return ntpath.basename(buffer.value)


def _create_temp_relative(parent):
    for _ in range(16):
        name = f"{_TEMP_PREFIX}{secrets.token_hex(8)}.tmp"
        status, handle = _open_relative(
            parent,
            name,
            access=_TEMP_ACCESS,
            share=0,
            disposition=_FILE_CREATE,
            options=(
                _FILE_NON_DIRECTORY_FILE
                | _FILE_SYNCHRONOUS_IO_NONALERT
                | _FILE_OPEN_REPARSE_POINT
            ),
            attributes=_FILE_ATTRIBUTE_NORMAL,
        )
        if status == 0:
            return int(handle), name
        code = _nt_code(status)
        if code in (
            _STATUS_OBJECT_NAME_COLLISION,
            _STATUS_OBJECT_NAME_EXISTS,
        ):
            continue
        raise _nt_exception(status, kind="temp")
    raise OutputPathError(
        "temporary report file could not be created safely"
    )


def _inspect_relative_entry(parent, name: str) -> bool:
    status, handle = _open_relative(
        parent,
        name,
        access=_FILE_READ_ATTRIBUTES | _SYNCHRONIZE,
        share=7,
        disposition=_FILE_OPEN,
        options=(
            _FILE_OPEN_REPARSE_POINT
            | _FILE_SYNCHRONOUS_IO_NONALERT
        ),
        attributes=0,
    )
    if status != 0:
        code = _nt_code(status)
        if code in (
            _STATUS_OBJECT_NAME_NOT_FOUND,
            _STATUS_OBJECT_PATH_NOT_FOUND,
        ):
            return False
        raise _nt_exception(status, kind="inspect")
    try:
        info = _get_handle_info(handle)
        if info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
            raise OutputPathError(
                "output destination must not be a symlink or junction"
            )
        if info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
            raise OutputPathError("output path is a directory")
        if _kernel32.GetFileType(handle) != _FILE_TYPE_DISK:
            raise OutputPathError("output path is not a regular file")
        return True
    finally:
        _close_handle(handle)


def _check_target_writable(parent, name: str) -> None:
    status, handle = _open_relative(
        parent,
        name,
        access=_FILE_WRITE_DATA | _DELETE | _SYNCHRONIZE,
        share=7,
        disposition=_FILE_OPEN,
        options=(
            _FILE_OPEN_REPARSE_POINT
            | _FILE_SYNCHRONOUS_IO_NONALERT
        ),
        attributes=0,
    )
    if status != 0:
        raise OutputPathError("output file is not writable")
    _close_handle(handle)


def _build_rename_information(parent, destination: str, *, replace: bool):
    """Build a RootDirectory-relative FILE_RENAME_INFORMATION buffer.

    The buffer length is at least the ABI-derived sizeof(FILE_RENAME_INFORMATION)
    plus the exact UTF-16 filename bytes.  Field offsets, including the variable
    FileName array, come from the ctypes structure declaration rather than a
    hard-coded packing layout.
    """
    if type(parent) is not int or parent <= 0:
        raise OutputPathError(
            "report rename requires a relative directory handle"
        )
    encoded = _encode_windows_component(destination)
    filename_bytes = _checked_ulong_length(len(encoded), "FileNameLength")
    struct_size = _FILE_RENAME_INFORMATION_SIZE
    filename_offset = _FILE_RENAME_INFORMATION_FILENAME_OFFSET
    buffer_size = _checked_ulong_length(
        struct_size + filename_bytes, "rename information"
    )
    if (filename_offset + filename_bytes > buffer_size
            or filename_offset + filename_bytes < filename_bytes):
        raise OutputPathError("native rename information buffer is too small")
    buffer = ctypes.create_string_buffer(buffer_size)
    info = _FILE_RENAME_INFORMATION.from_buffer(buffer)
    info.ReplaceIfExists = 1 if replace else 0
    info.RootDirectory = parent
    info.FileNameLength = filename_bytes
    ctypes.memmove(
        ctypes.addressof(buffer) + filename_offset,
        encoded,
        filename_bytes,
    )
    return buffer, buffer_size


def _rename_relative(
    parent, temp_handle, destination: str, *, replace: bool
) -> None:
    buffer, buffer_size = _build_rename_information(
        parent, destination, replace=replace
    )
    io_status = _IO_STATUS_BLOCK()
    status = _ntdll.NtSetInformationFile(
        temp_handle,
        ctypes.byref(io_status),
        ctypes.cast(buffer, ctypes.c_void_p),
        buffer_size,
        _FILE_RENAME_INFORMATION_CLASS,
    )
    if status != 0 and replace:
        code = _nt_code(status)
        for _ in range(50):
            if code not in (
                _STATUS_ACCESS_DENIED,
                _STATUS_SHARING_VIOLATION,
                _STATUS_DELETE_PENDING,
            ):
                break
            time.sleep(0.001)
            status = _ntdll.NtSetInformationFile(
                temp_handle,
                ctypes.byref(io_status),
                ctypes.cast(buffer, ctypes.c_void_p),
                buffer_size,
                _FILE_RENAME_INFORMATION_CLASS,
            )
            if status == 0:
                break
            code = _nt_code(status)
    if status != 0:
        raise _nt_exception(status, kind="rename")


def _publish_relative(
    parent, temp_handle, destination: str, *, replace: bool
) -> None:
    exists = _inspect_relative_entry(parent, destination)
    if exists and not replace:
        raise FileExistsError(
            "output file already exists (use --overwrite explicitly)"
        )
    _rename_relative(
        parent, temp_handle, destination, replace=replace
    )


def _preflight_relative_directory(parent) -> None:
    temp_handle = None
    disposed = False
    try:
        temp_handle, _ = _create_temp_relative(parent)
        _write_all(temp_handle, b"preflight\n")
        _flush_file_handle(temp_handle)
        _set_delete_disposition(temp_handle)
        disposed = True
    except OSError as exc:
        raise OutputPathError("report directory is not writable") from exc
    finally:
        if temp_handle is not None:
            if not disposed:
                try:
                    _set_delete_disposition(temp_handle)
                except OSError:
                    pass
            _close_handle(temp_handle)


def _cleanup_unpublished_temp(
    temp_handle, temp_name, destination_name
) -> bool:
    try:
        base = _final_basename(temp_handle)
        if base is None:
            return False
        folded = base.casefold()
        if folded == temp_name.casefold():
            _set_delete_disposition(temp_handle)
            return True
        if folded == destination_name.casefold():
            # A rename completed despite an interruption delivered before the
            # Python caller observed success.  Never delete the published file.
            return True
        return False
    except OSError:
        return False
    finally:
        _close_handle(temp_handle)


def prepare_output_path(path, *, overwrite: bool = False) -> Path:
    """Validate and preflight a report destination before any provider call."""
    candidate_abs, rel_parts = _lexical_output_parts(path)
    _require_windows_publication()
    chain = _open_directory_chain(rel_parts, create=True)
    try:
        exists = _inspect_relative_entry(chain.parent, chain.name)
        if exists:
            if not overwrite:
                raise FileExistsError(
                    "output file already exists (use --overwrite explicitly)"
                )
            _check_target_writable(chain.parent, chain.name)
        _preflight_relative_directory(chain.parent)
    finally:
        chain.close()
    return candidate_abs


def _atomic_write_text(path: Path, text: str, *, overwrite: bool) -> None:
    _, rel_parts = _lexical_output_parts(path)
    _require_windows_publication()
    destination = rel_parts[-1]
    chain = None
    temp_handle = None
    temp_name = None
    published = False
    failure = None
    cleanup_ok = True
    try:
        chain = _open_directory_chain(rel_parts, create=True)
        temp_handle, temp_name = _create_temp_relative(chain.parent)
        _write_all(temp_handle, text.encode("utf-8"))
        _flush_file_handle(temp_handle)
        _publish_relative(
            chain.parent,
            temp_handle,
            destination,
            replace=overwrite,
        )
        published = True
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if temp_handle is not None:
            if published:
                _close_handle(temp_handle)
            else:
                cleanup_ok = _cleanup_unpublished_temp(
                    temp_handle, temp_name, destination
                )
        if chain is not None:
            chain.close()
        if not cleanup_ok and failure is None:
            raise OutputPathError(
                "temporary report file could not be removed safely"
            )


def write_report(report: QualificationReport, path, *, overwrite: bool = False) -> Path:
    resolved = prepare_output_path(path, overwrite=overwrite)
    text = report_json(report)
    _atomic_write_text(resolved, text, overwrite=overwrite)
    return resolved

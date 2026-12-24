"""Deterministic, non-secret configuration fingerprints for route evidence.

Fingerprint inputs mirror the local route/provider request configuration used
by ``app.ai.FreeLMClient`` and the Protocol v2 prompt contracts. Credentials
and secret values are intentionally excluded. Contract version constants
remain useful semantic labels, while a digest of the normalized source of the
narrow prompt, request, review, FreeLM and provider-adapter contract modules
also invalidates evidence when covered implementation source changes without
a manual bump. The source manifest contains only code modules, never local
configuration, user data or generated content. Runtime identity catalogs,
capability values/evidence text, API credentials and installed provider
responses are configuration/evidence identity, not implementation
fingerprint inputs; they are intentionally excluded here and handled by the
qualification report's runtime provenance and validation contracts.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module, metadata
import ast
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import stat as stat_module
from typing import Any, Mapping


FINGERPRINT_SCHEMA_VERSION = "freeaicouncil.route-configuration.v1"
PROVIDER_ADAPTER_CONTRACT_VERSION = "freelm-openai-chat-adapter.v1"
FREELM_REQUEST_FORMAT_VERSION = "openai-chat-messages.system-user.v1"
REQUEST_MESSAGE_ROLES = ("system", "user")
REQUEST_TEMPERATURE = 0.2
SUPPORTED_REQUEST_MESSAGE_ROLES = frozenset({"system", "user"})
_REQUEST_MESSAGE_COUNT = 2
PROMPT_FORMAT_CONTRACT_VERSION = "collective-protocol-v2-prompts.v1"
QUALIFICATION_PROBE_SUITE_VERSION = "qualification-probe-suite.v1"

# Adapter classes selected by app.ai.FreeLMClient for the fixed provider keys.
# Dynamic Kilo never qualifies; it is listed only for deterministic diagnostics.
PROVIDER_ADAPTER_IDENTITIES = {
    "groq": "freelm.providers.groq:Groq",
    "openrouter": "freelm.providers.openrouter:OpenRouter",
    "cloudflare": "freelm.providers.cloudflare:CloudflareWorkersAI",
    "zai": "freelm.providers.zai:ZAI",
    "kilo": "freelm.providers.kilo:Kilo",
}

# Complete normalized source modules in the narrow contract dependency path.
# The selected ``freelm.providers.<adapter>`` module is appended per route from
# the resolved adapter class's actual defining module. The FreeLM package and
# providers package are the installed loader/factory re-export path used by
# app.ai.FreeLMClient. No path names, secrets, user input or runtime messages
# enter the digest.
CONTRACT_MODULE_DEPENDENCIES = (
    "app.fingerprint",
    "app.ai",
    "app.peer_review",
    "app.qualification.models",
    "app.qualification.probe_suite",
    "app.qualification.runner",
    "app.reviews",
    "freelm",
    "freelm._backoff",
    "freelm._breaker",
    "freelm._cache",
    "freelm._engine",
    "freelm._keys",
    "freelm._ratelimit",
    "freelm._state",
    "freelm._types",
    "freelm._version",
    "freelm.client",
    "freelm.discovery",
    "freelm.errors",
    "freelm.providers",
    "freelm.providers.base",
    "freelm.registry",
    "freelm.strategy",
)

# Only the orchestrator's prompt-construction and dispatch wiring regions are
# covered; unrelated finalization/storage methods are intentionally excluded.
# Selectors resolve AST nodes in normalized module source, not Python objects.
CONTRACT_SOURCE_SLICES = (
    ("app.budget", "BudgetError"),
    ("app.budget", "InputEstimate"),
    ("app.budget", "estimate_input"),
    ("app.budget", "evidence"),
    ("app.budget", "integer"),
    ("app.config", "InputCalibrationEvidence"),
    ("app.config", "ModelIdentityEntry"),
    ("app.config", "ModelRoute"),
    ("app.config", "ModelRouteCapabilities"),
    ("app.config", "ModelSlot"),
    ("app.config", "NonBlank"),
    ("app.config", "ReportedIdentityEvidence"),
    ("app.config", "Settings._catalog_identity"),
    ("app.config", "Settings.collective_participants"),
    ("app.config", "Settings.confirmed_canonical_id"),
    ("app.config", "Settings.configuration_fingerprint_for"),
    ("app.config", "Settings.experts"),
    ("app.config", "Settings.judge"),
    ("app.config", "Settings.route_capability_for"),
    ("app.config", "_parse_timestamp"),
    ("app.orchestrator", "EXPERT_SYSTEM"),
    ("app.orchestrator", "generation_system"),
    ("app.orchestrator", "Orchestrator._run"),
    ("app.orchestrator", "Orchestrator._synthesis_input"),
)


class FingerprintUnavailable(ValueError):
    """Current route configuration cannot be fingerprinted safely."""


def _nonblank(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FingerprintUnavailable(f"{label} is unavailable")
    return value.strip()


@lru_cache(maxsize=1)
def _installed_freelm_version() -> str:
    try:
        version = metadata.version("freelm")
    except Exception as exc:
        raise FingerprintUnavailable("installed FreeLM version is unavailable") from exc
    return _nonblank(version, "installed FreeLM version")


def _freelm_version() -> str:
    return _installed_freelm_version()


def _resolve_reference(reference: str, label: str) -> Any:
    if not isinstance(reference, str) or ":" not in reference:
        raise FingerprintUnavailable(f"{label} reference is invalid")
    module_name, qualname = reference.split(":", 1)
    if not module_name.strip() or not qualname.strip():
        raise FingerprintUnavailable(f"{label} reference is invalid")
    try:
        value = import_module(module_name)
        for part in qualname.split("."):
            value = getattr(value, part)
    except Exception as exc:
        raise FingerprintUnavailable(f"{label} is unavailable") from exc
    return value


def _normalize_source_text(source: str) -> str:
    """Normalize platform/checkout line endings without altering code."""
    return source.replace("\r\n", "\n").replace("\r", "\n")


_CONTRACT_PROFILE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_CONTRACT_PROFILE_CACHE_LIMIT = 128


def _clear_contract_source_cache() -> None:
    """Clear content-keyed source profiles and digest cache (for tests)."""
    _CONTRACT_PROFILE_CACHE.clear()
    _CONTRACT_DIGEST_CACHE.clear()


def _contract_module_profile(module_name: str) -> dict[str, Any]:
    """Read current source and cache profiles by content digest.

    Resolution uses the actual imported module's ``__file__`` rather than a
    guessed repository path. Missing, non-source, unreadable or undecodable
    modules fail closed. Filesystem metadata is used only to reject a
    non-regular file; it is never proof that the source is unchanged. Every
    call reads the current bytes and hashes the normalized source before a
    profile cache lookup. The profile cache is keyed by module identifier and
    the newly calculated content digest, and is bounded. Only content hashes
    enter the fingerprint payload; absolute paths stay internal and are never
    hashed or exposed.
    """
    if (type(module_name) is not str or not module_name
            or module_name.strip() != module_name
            or any(not part for part in module_name.split("."))):
        raise FingerprintUnavailable("contract module identifier is invalid")
    try:
        module = import_module(module_name)
    except Exception as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} is unavailable"
        ) from exc
    source_path = getattr(module, "__file__", None)
    if (type(source_path) is not str or not source_path
            or source_path.strip() != source_path):
        raise FingerprintUnavailable(
            f"contract module {module_name} source path is unavailable"
        )
    try:
        if not source_path.lower().endswith(".py"):
            raise FingerprintUnavailable(
                f"contract module {module_name} source is unavailable"
            )
        # abspath keeps diagnostics deterministic; it is not a cache key.
        path = os.path.abspath(source_path)
        file_stat = os.stat(path)
        if (not stat_module.S_ISREG(file_stat.st_mode)
                or not path.lower().endswith(".py")):
            raise FingerprintUnavailable(
                f"contract module {module_name} source is unavailable"
            )
    except FingerprintUnavailable:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} source is unavailable"
        ) from exc
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} source is unavailable"
        ) from exc
    try:
        source = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} source is not UTF-8"
        ) from exc
    source = _normalize_source_text(source)
    full_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    cache_key = (module_name, full_sha256)
    cached = _CONTRACT_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        tree = ast.parse(source, filename=module_name)
    except (SyntaxError, ValueError) as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} source cannot be parsed"
        ) from exc
    profile = {
        "source": source,
        "cache_key": cache_key,
        "full_sha256": full_sha256,
        "tree": tree,
        "slices": {},
    }
    if len(_CONTRACT_PROFILE_CACHE) >= _CONTRACT_PROFILE_CACHE_LIMIT:
        _CONTRACT_PROFILE_CACHE.clear()
    _CONTRACT_PROFILE_CACHE[cache_key] = profile
    return profile


def _contract_module_source(module_name: str) -> str:
    return _contract_module_profile(module_name)["source"]


def _assignment_target_names(target: ast.AST):
    """Yield every name bound by an assignment target, recursively."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Starred):
        yield from _assignment_target_names(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _assignment_target_names(element)


def _assignment_targets(node: ast.AST):
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return (node.target,)
    type_alias = getattr(ast, "TypeAlias", None)
    if type_alias is not None and isinstance(node, type_alias):
        return (node.name,)
    return ()


def _nested_same_scope_bodies(node: ast.AST):
    """Yield statement bodies that share this lexical scope, never nested scopes."""
    if isinstance(node, ast.If):
        yield node.body
        yield node.orelse
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        yield node.body
        yield node.orelse
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        yield node.body
    elif isinstance(node, ast.Match):
        for case in node.cases:
            yield case.body
    else:
        try_star = getattr(ast, "TryStar", None)
        if (isinstance(node, ast.Try)
                or (try_star is not None and isinstance(node, try_star))):
            yield node.body
            for handler in node.handlers:
                yield handler.body
            yield node.orelse
            yield node.finalbody


def _find_contract_node(tree: ast.Module, module_name: str,
                        selector: str) -> ast.AST:
    """Resolve one unique AST definition; missing, ambiguous or malformed fail closed."""
    if type(selector) is not str or not selector:
        raise FingerprintUnavailable(
            f"contract source selector {selector!r} is invalid in {module_name}"
        )
    parts = selector.split(".")
    if any(not part.isidentifier() for part in parts):
        raise FingerprintUnavailable(
            f"contract source selector {selector!r} is invalid in {module_name}"
        )

    def direct_scope_bindings(body: list[ast.stmt], part: str) -> list[ast.AST]:
        matches: list[ast.AST] = []
        for node in body:
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef))
                    and node.name == part):
                matches.append(node)
                continue
            for target in _assignment_targets(node):
                for bound_name in _assignment_target_names(target):
                    if bound_name == part:
                        matches.append(node)
        return matches

    def scope_bindings(body: list[ast.stmt], part: str) -> list[ast.AST]:
        matches = direct_scope_bindings(body, part)
        for node in body:
            for nested_body in _nested_same_scope_bodies(node):
                matches.extend(scope_bindings(nested_body, part))
        return matches

    def require_unique(matches: list[ast.AST], part: str) -> ast.AST:
        if not matches:
            raise FingerprintUnavailable(
                f"contract source selector {selector} is unavailable in {module_name}"
            )
        if len(matches) != 1:
            lines = ", ".join(str(node.lineno) for node in matches)
            raise FingerprintUnavailable(
                f"contract source selector {selector} is ambiguous in {module_name}: "
                f"{len(matches)} definitions for {part!r} at lines {lines}"
            )
        return matches[0]

    body = tree.body
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        direct_matches = direct_scope_bindings(body, part)
        if not direct_matches:
            raise FingerprintUnavailable(
                f"contract source selector {selector} is unavailable in {module_name}"
            )
        matches = scope_bindings(body, part)
        if not last:
            parent = require_unique(matches, part)
            if not isinstance(parent, ast.ClassDef):
                raise FingerprintUnavailable(
                    f"contract source selector {selector} is unavailable in {module_name}"
                )
            body = parent.body
            continue
        return require_unique(matches, part)
    raise FingerprintUnavailable(
        f"contract source selector {selector} is unavailable in {module_name}"
    )


def _contract_slice_source_from_tree(tree: ast.Module, source: str,
                                     module_name: str,
                                     selector: str) -> str:
    node = _find_contract_node(tree, module_name, selector)
    start = node.lineno
    for decorator in getattr(node, "decorator_list", ()):
        start = min(start, decorator.lineno)
    end = getattr(node, "end_lineno", None)
    if (type(start) is not int or type(end) is not int or end < start):
        raise FingerprintUnavailable(
            f"contract source selector {selector} is unavailable in {module_name}"
        )
    lines = source.splitlines(keepends=True)
    if start < 1 or end > len(lines):
        raise FingerprintUnavailable(
            f"contract source selector {selector} is unavailable in {module_name}"
        )
    return _normalize_source_text("".join(lines[start - 1:end]))


def _contract_slice_source(source: str, module_name: str,
                           selector: str) -> str:
    try:
        tree = ast.parse(source, filename=module_name)
    except (SyntaxError, ValueError) as exc:
        raise FingerprintUnavailable(
            f"contract module {module_name} source cannot be parsed"
        ) from exc
    return _contract_slice_source_from_tree(
        tree, source, module_name, selector
    )


def _adapter_module_name(adapter_class: type) -> str:
    adapter_module = getattr(adapter_class, "__module__", None)
    if (type(adapter_module) is not str or not adapter_module
            or adapter_module.strip() != adapter_module):
        raise FingerprintUnavailable("provider adapter module is unavailable")
    return adapter_module


def _contract_entries_from_profiles(
    profiles: dict[str, dict[str, Any]], adapter_module: str
) -> list[dict[str, Any]]:
    module_names = set(CONTRACT_MODULE_DEPENDENCIES)
    module_names.add(adapter_module)
    entries: list[dict[str, Any]] = []
    for module_name in sorted(module_names):
        entries.append({
            "module": module_name,
            "selector": None,
            "sha256": profiles[module_name]["full_sha256"],
        })
    slices_by_module: dict[str, list[str]] = {}
    for module_name, selector in sorted(
        CONTRACT_SOURCE_SLICES, key=lambda item: (item[0], item[1])
    ):
        slices_by_module.setdefault(module_name, []).append(selector)
    for module_name, selectors in sorted(slices_by_module.items()):
        profile = profiles[module_name]
        missing = [
            selector for selector in selectors
            if selector not in profile["slices"]
        ]
        if missing:
            tree = profile.get("tree")
            if tree is None:
                try:
                    tree = ast.parse(profile["source"], filename=module_name)
                except (SyntaxError, ValueError) as exc:
                    raise FingerprintUnavailable(
                        f"contract module {module_name} source cannot be parsed"
                    ) from exc
            for selector in missing:
                slice_source = _contract_slice_source_from_tree(
                    tree, profile["source"], module_name, selector
                )
                profile["slices"][selector] = hashlib.sha256(
                    slice_source.encode("utf-8")
                ).hexdigest()
        for selector in selectors:
            entries.append({
                "module": module_name,
                "selector": selector,
                "sha256": profile["slices"][selector],
            })
    entries.sort(
        key=lambda entry: (entry["module"], entry["selector"] or "")
    )
    return entries


def _contract_profiles(adapter_module: str) -> dict[str, dict[str, Any]]:
    needed_modules = set(CONTRACT_MODULE_DEPENDENCIES)
    needed_modules.add(adapter_module)
    needed_modules.update(
        module_name for module_name, _ in CONTRACT_SOURCE_SLICES
    )
    return {
        module_name: _contract_module_profile(module_name)
        for module_name in sorted(needed_modules)
    }


def _contract_dependency_entries(adapter_class: type) -> list[dict[str, Any]]:
    adapter_module = _adapter_module_name(adapter_class)
    profiles = _contract_profiles(adapter_module)
    return _contract_entries_from_profiles(profiles, adapter_module)


def _provider_adapter(provider: str) -> tuple[str, type]:
    identities = PROVIDER_ADAPTER_IDENTITIES
    if not isinstance(identities, Mapping):
        raise FingerprintUnavailable("provider adapter identity is unavailable")
    try:
        for key, value in identities.items():
            if (not isinstance(key, str) or not key.strip()
                    or not isinstance(value, str) or not value.strip()):
                raise FingerprintUnavailable("provider adapter identity is unavailable")
        identity = identities.get(provider)
    except FingerprintUnavailable:
        raise
    except Exception as exc:
        raise FingerprintUnavailable("provider adapter identity is unavailable") from exc
    if identity is None:
        raise FingerprintUnavailable("provider adapter identity is unavailable")
    identity = identity.strip()
    provider_class = _resolve_reference(identity, "provider adapter implementation")
    if not inspect.isclass(provider_class):
        raise FingerprintUnavailable("provider adapter implementation is unavailable")
    return identity, provider_class


_CONTRACT_DIGEST_CACHE: dict[tuple[Any, ...], str] = {}
_CONTRACT_DIGEST_CACHE_LIMIT = 128


def _implementation_contract_digest(adapter_class: type) -> str:
    adapter_module = _adapter_module_name(adapter_class)
    profiles = _contract_profiles(adapter_module)
    cache_key = (
        tuple(CONTRACT_MODULE_DEPENDENCIES),
        tuple(CONTRACT_SOURCE_SLICES),
        adapter_module,
        tuple(
            (module_name, profiles[module_name]["cache_key"])
            for module_name in sorted(profiles)
        ),
    )
    cached = _CONTRACT_DIGEST_CACHE.get(cache_key)
    if cached is not None:
        return cached
    entries = _contract_entries_from_profiles(profiles, adapter_module)
    digest = hashlib.sha256(
        _canonical_json(entries).encode("utf-8")
    ).hexdigest()
    if len(_CONTRACT_DIGEST_CACHE) >= _CONTRACT_DIGEST_CACHE_LIMIT:
        _CONTRACT_DIGEST_CACHE.clear()
    _CONTRACT_DIGEST_CACHE[cache_key] = digest
    return digest


def _validate_route_parameters(route_parameters: Any) -> dict[str, Any]:
    if not isinstance(route_parameters, Mapping):
        raise FingerprintUnavailable("route parameters are unavailable")

    def validate(value: Any) -> Any:
        if value is None or isinstance(value, str) or type(value) is bool:
            return value
        if type(value) is int:
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise FingerprintUnavailable("route parameters contain a non-finite number")
            return value
        if isinstance(value, list):
            return [validate(item) for item in value]
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                if not isinstance(key, str) or not key.strip():
                    raise FingerprintUnavailable(
                        "route parameters contain an unsupported mapping key"
                    )
                result[key] = validate(item)
            return result
        raise FingerprintUnavailable("route parameters contain an unsupported value")

    try:
        return validate(route_parameters)
    except FingerprintUnavailable:
        raise
    except Exception as exc:
        raise FingerprintUnavailable("route parameters are malformed") from exc


def current_probe_suite_version() -> str:
    return _nonblank(
        QUALIFICATION_PROBE_SUITE_VERSION,
        "qualification probe suite version",
    )


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise FingerprintUnavailable(
            "route configuration is not canonically serializable"
        ) from exc


def request_message_roles() -> list[str]:
    """Return the exact validated role strings sent and fingerprinted.

    Roles are never stripped or otherwise normalized. Blank, whitespace-padded,
    non-string and unsupported roles fail closed before any provider request;
    the fingerprint payload and emitted messages share this validated result.
    """
    roles = REQUEST_MESSAGE_ROLES
    if not isinstance(roles, (tuple, list)) or len(roles) != _REQUEST_MESSAGE_COUNT:
        raise FingerprintUnavailable("request message roles are unavailable")
    validated: list[str] = []
    for role in roles:
        if type(role) is not str or not role or role.strip() != role:
            raise FingerprintUnavailable("request message role is invalid")
        if role not in SUPPORTED_REQUEST_MESSAGE_ROLES:
            raise FingerprintUnavailable("request message role is unsupported")
        validated.append(role)
    return validated


def _request_message_roles() -> list[str]:
    return request_message_roles()


def request_temperature() -> float:
    value = REQUEST_TEMPERATURE
    if type(value) not in (int, float) or not math.isfinite(value):
        raise FingerprintUnavailable("request sampling format is unavailable")
    return value


def _request_temperature() -> float:
    return request_temperature()


def derive_configuration_fingerprint(
    provider: str,
    model: str,
    *,
    route_parameters: Mapping[str, Any],
) -> str:
    """Derive the current SHA-256 fingerprint for one requested route.

    The payload contains only non-secret local configuration and contract
    versions. Raises FingerprintUnavailable instead of returning a placeholder
    when a required input cannot be determined.
    """
    provider = _nonblank(provider, "provider")
    model = _nonblank(model, "requested model")
    adapter_identity, adapter_class = _provider_adapter(provider)
    parameters = _validate_route_parameters(route_parameters)
    implementation_digest = _implementation_contract_digest(adapter_class)

    payload = {
        "schema_version": _nonblank(
            FINGERPRINT_SCHEMA_VERSION, "fingerprint schema version"
        ),
        "route": {
            "provider": provider,
            "model": model,
            "parameters": parameters,
        },
        "provider_adapter": {
            "identity": adapter_identity,
            "contract_version": _nonblank(
                PROVIDER_ADAPTER_CONTRACT_VERSION,
                "provider adapter contract version",
            ),
            "freelm_version": _freelm_version(),
        },
        "request_format": {
            "version": _nonblank(
                FREELM_REQUEST_FORMAT_VERSION,
                "request format version",
            ),
            "message_roles": request_message_roles(),
            "temperature": request_temperature(),
            "max_tokens": "max_tokens",
            "stream": False,
        },
        "prompt_format_contract_version": _nonblank(
            PROMPT_FORMAT_CONTRACT_VERSION,
            "prompt format contract version",
        ),
        "qualification_probe_suite_version": current_probe_suite_version(),
        "implementation_contract_digest": implementation_digest,
    }
    canonical = _canonical_json(payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

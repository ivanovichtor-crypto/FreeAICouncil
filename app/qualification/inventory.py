"""Fixed-route inventory derived from the application's existing Settings."""
from dataclasses import dataclass

from app.config import ModelRoute, Settings


class RouteSelectionError(ValueError):
    """The operator did not select exactly one supported fixed route."""


class DynamicRouteError(RouteSelectionError):
    """Dynamic routes are deliberately outside fixed-route qualification."""


class UnknownRouteError(RouteSelectionError):
    """The requested provider/model pair is not a configured fixed route."""


@dataclass(frozen=True)
class RouteInventoryEntry:
    route: ModelRoute
    slots: tuple[str, ...]
    qualified: bool
    canonical_id: str | None
    reasons: tuple[str, ...]

    @property
    def key(self):
        return f"{self.route.provider}/{self.route.model}"

    def public(self):
        return {
            "provider": self.route.provider,
            "model": self.route.model,
            "route": self.key,
            "slots": list(self.slots),
            "qualified": self.qualified,
            "canonical_id": self.canonical_id,
            "reasons": list(self.reasons),
        }


def _route_key(route):
    return route.provider, route.model


def build_inventory(settings: Settings) -> tuple[RouteInventoryEntry, ...]:
    """Return each fixed route once, preserving first configured appearance."""
    grouped: dict[tuple[str, str], tuple[ModelRoute, list[str]]] = {}
    for slot in settings.collective_participants:
        for route in slot.routes:
            if route.dynamic:
                continue
            key = _route_key(route)
            if key not in grouped:
                grouped[key] = (route, [])
            if slot.name not in grouped[key][1]:
                grouped[key][1].append(slot.name)

    entries = []
    for route, slots in grouped.values():
        qualification = settings.qualify_route(route)
        entries.append(RouteInventoryEntry(
            route=route,
            slots=tuple(slots),
            qualified=qualification.qualified,
            canonical_id=qualification.canonical_id,
            reasons=qualification.reasons,
        ))
    return tuple(entries)


def dynamic_routes(settings: Settings) -> tuple[ModelRoute, ...]:
    """Return configured dynamic routes for an explicit exclusion display."""
    seen = set()
    result = []
    for slot in settings.collective_participants:
        for route in slot.routes:
            key = _route_key(route)
            if not route.dynamic or key in seen:
                continue
            seen.add(key)
            result.append(route)
    return tuple(result)


def select_fixed_route(
    settings: Settings,
    *,
    route: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> RouteInventoryEntry:
    """Select exactly one fixed route; never expand an empty selection."""
    if route is not None and (provider is not None or model is not None):
        raise RouteSelectionError(
            "use either --route or --provider/--model, not both"
        )
    if route is not None:
        text = route.strip()
        if "/" not in text:
            raise RouteSelectionError("--route must be provider/model")
        provider, model = text.split("/", 1)
    elif provider is not None and model is not None:
        provider, model = provider.strip(), model.strip()
    else:
        raise RouteSelectionError(
            "select exactly one fixed route with --route or --provider and --model"
        )
    if not provider or not model:
        raise RouteSelectionError("provider and model must be nonblank")

    for entry in build_inventory(settings):
        if _route_key(entry.route) == (provider, model):
            return entry
    for dynamic in dynamic_routes(settings):
        if _route_key(dynamic) == (provider, model):
            raise DynamicRouteError(
                "selected route is dynamic and is excluded from fixed-route "
                "qualification"
            )
    raise UnknownRouteError("selected route is not a configured fixed route")

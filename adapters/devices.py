"""Adapter-owned device maps: canonical catalog device/parameter -> the DAW's own names.

```yaml
devices:
  reverb:
    native: "Reverb"
    locator: "audio_effects/Reverb"   # optional: where the DAW's browser holds it
    params:
      mix: {native: "Dry/Wet", min: 0, max: 100}   # optional min/max: native units of the range
      decay: unsupported
library:                            # optional: named presets, racks and plugins
  sub_bass: {native: "Sub Bass", locator: "instruments/Drift/Bass/Sub Bass"}
```
Parameters marked ``unsupported`` (or missing) cannot be set: the driver rejects the edit and the
agent sees an ``execution_error``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from openenv_daw.server.sim.catalog import (
    ParamSpec,
    _tokens,
    load_catalog,
    load_library,
    rank_device_entries,
)

_SUFFIXES = (".adv", ".adg", ".adp", ".amxd", ".vstpreset", ".fxp")


def _bare(name: str) -> str:
    """A DAW item name without a preset-file extension, lower case."""
    low = name.lower()
    return next((low[: -len(s)] for s in _SUFFIXES if low.endswith(s)), low)


@dataclass(frozen=True)
class ParamMap:
    native: str
    min: float | None = None
    max: float | None = None


@dataclass(frozen=True)
class DeviceEntry:
    native: str
    params: dict[str, ParamMap | None] = field(default_factory=dict)  # None: unsupported
    locator: str | None = None  # opaque hint for the driver to find the item without searching


@dataclass(frozen=True)
class BrowserItem:
    """A dynamically indexed DAW browser item (installed preset, rack, or third-party plugin)."""

    id: str
    name: str
    role: Literal["instrument", "audio_fx"]
    kind: str = "preset"  # "preset" | "rack" | "plugin"
    native: str = ""
    locator: str | None = None
    tags: tuple[str, ...] = ()


@dataclass
class DeviceMap:
    devices: dict[str, DeviceEntry]
    # library id -> how to load that preset, rack or plugin (``params`` is unused: a preset's
    # parameters are the base device's, a rack or plugin has none)
    library: dict[str, DeviceEntry] = field(default_factory=dict)
    # dynamic local DAW browser items (populated by e.g. `sidekick bridge index`)
    browser: dict[str, BrowserItem] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], validate: bool = True) -> DeviceMap:
        out: dict[str, DeviceEntry] = {}
        for did, d in raw.get("devices", {}).items():
            params: dict[str, ParamMap | None] = {}
            for name, p in (d.get("params") or {}).items():
                params[name] = (
                    None
                    if p == "unsupported"
                    else ParamMap(p["native"], p.get("min"), p.get("max"))
                )
            out[did] = DeviceEntry(d["native"], params, d.get("locator"))
        lib = {
            iid: DeviceEntry(d["native"], {}, d.get("locator"))
            for iid, d in (raw.get("library") or {}).items()
        }
        browser: dict[str, BrowserItem] = {}
        raw_browser = raw.get("browser") or {}
        if isinstance(raw_browser, dict):
            for bid, b in raw_browser.items():
                raw_role = str(b["role"])
                if raw_role not in ("instrument", "audio_fx"):
                    raise ValueError(
                        f"device map: browser item {bid!r} has invalid role {raw_role!r}"
                    )
                browser[bid] = BrowserItem(
                    id=bid,
                    name=str(b.get("name") or b.get("native") or bid),
                    role=cast(Literal["instrument", "audio_fx"], raw_role),
                    kind=str(b.get("kind") or "preset"),
                    native=str(b.get("native") or b.get("name") or bid),
                    locator=b.get("locator"),
                    tags=tuple(str(t).lower() for t in (b.get("tags") or ())),
                )
        dm = cls(out, lib, browser)
        if (
            validate
        ):  # an override is validated once merged (a preset's base may be in the base map)
            dm.validate()
        return dm

    @classmethod
    def from_yaml(cls, path: str | Path) -> DeviceMap:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def merge(self, override: DeviceMap | dict[str, Any]) -> DeviceMap:
        """A new map where ``override``'s devices, library and browser items replace this map's."""
        other = (
            override if isinstance(override, DeviceMap) else DeviceMap.from_dict(override, False)
        )
        out = DeviceMap(
            {**self.devices, **other.devices},
            {**self.library, **other.library},
            {**self.browser, **other.browser},
        )
        out.validate()
        return out

    def validate(self) -> None:
        cat = load_catalog()
        for did, entry in self.devices.items():
            if did not in cat:
                raise ValueError(f"device map: unknown catalog device {did!r}")
            unknown = set(entry.params) - set(cat[did].params)
            if unknown:
                raise ValueError(f"device map: {did!r} has unknown params {sorted(unknown)}")
        items = load_library()
        for iid in self.library:
            if iid not in items:
                raise ValueError(f"device map: unknown library item {iid!r}")
            base = items[iid].base
            if base is not None and base not in self.devices:
                raise ValueError(f"device map: {iid!r} is a preset of unmapped device {base!r}")
        for bid, bi in self.browser.items():
            if bi.role not in ("instrument", "audio_fx"):
                raise ValueError(f"device map: browser item {bid!r} has invalid role {bi.role!r}")
            if bid in cat or bid in items:
                raise ValueError(f"device map: browser item {bid!r} clashes with catalog/library")

    def native_device(self, catalog_id: str) -> str | None:
        e = self.devices.get(catalog_id)
        return e.native if e else None

    def entries(self) -> list[tuple[str, DeviceEntry]]:
        """Every mapped catalog device and library item with its entry."""
        return [*self.devices.items(), *self.library.items()]

    def locator(self, catalog_id: str) -> str | None:
        e = self.devices.get(catalog_id) or self.library.get(catalog_id)
        if e is not None:
            return e.locator
        bi = self.browser.get(catalog_id)
        return bi.locator if bi else None

    def native_item(self, library_id: str) -> str | None:
        e = self.library.get(library_id)
        if e is not None:
            return e.native
        bi = self.browser.get(library_id)
        return bi.native if bi else None

    def find_browser_item(self, ref: str) -> BrowserItem | None:
        """Resolve a dynamic browser item by id or exact (case-insensitive) name."""
        if ref in self.browser:
            return self.browser[ref]
        low = ref.strip().lower()
        return next((b for b in self.browser.values() if b.name.lower() == low), None)

    def item_role(self, item_id: str) -> str | None:
        lib = load_library()
        if item_id in lib:
            return lib[item_id].role
        bi = self.browser.get(item_id)
        return bi.role if bi else None

    def library_item(
        self, native_name: str, base: str | None = None, foreign: bool = False
    ) -> str | None:
        """The library or browser id a native device name stands for: a preset of catalog device
        ``base``, or (``foreign``) a rack, plugin, or dynamic browser item."""
        low = _bare(native_name)
        items = load_library()
        for iid, e in self.library.items():
            if _bare(e.native) != low and _bare(items[iid].name) != low:
                continue
            wanted_base = None if foreign else base
            if (foreign or base is not None) and items[iid].base == wanted_base:
                return iid
        if foreign:
            for bid, bi in self.browser.items():
                if _bare(bi.native) == low or _bare(bi.name) == low:
                    return bid
        return None

    def list_catalog(self, role: str | None = None) -> list[dict[str, Any]]:
        """Mapped catalog devices (used by ``list_devices`` with no query on real harnesses)."""
        cat = load_catalog()
        out: list[dict[str, Any]] = []
        for did in self.devices:
            d = cat[did]
            if role and d.role != role:
                continue
            out.append(
                {
                    "device": d.id,
                    "role": d.role,
                    "description": d.description,
                    "params": list(d.params),
                }
            )
        return out

    def search(self, query: str, role: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        """Search only items this DAW can actually load: mapped catalog devices, mapped canonical
        library items, and dynamically indexed local browser items."""
        cat = load_catalog()
        lib = load_library()
        entries: list[tuple[dict[str, Any], list[str], list[str]]] = []
        for did in self.devices:
            d = cat[did]
            entries.append(
                (
                    {"device": d.id, "name": d.id, "role": d.role, "kind": "device"},
                    _tokens(d.id),
                    _tokens(d.description),
                )
            )
        for iid in self.library:
            i = lib[iid]
            row: dict[str, Any] = {"device": i.id, "name": i.name, "role": i.role, "kind": i.kind}
            if i.base:
                row["base"] = i.base
            tag_toks = [tok for tag in i.tags for tok in _tokens(tag)] + _tokens(i.base or "")
            entries.append((row, _tokens(i.id) + _tokens(i.name), tag_toks))
        for bi in self.browser.values():
            row = {"device": bi.id, "name": bi.name, "role": bi.role, "kind": bi.kind}
            tag_toks = [tok for tag in bi.tags for tok in _tokens(tag)]
            entries.append((row, _tokens(bi.id) + _tokens(bi.name), tag_toks))
        return rank_device_entries(entries, query, role=role, limit=limit)

    def catalog_device(self, native_name: str) -> str | None:
        for did, e in self.devices.items():
            if e.native.lower() == native_name.lower():
                return did
        return None

    def param(self, catalog_id: str, param: str) -> ParamMap | None:
        e = self.devices.get(catalog_id)
        return e.params.get(param) if e else None

    def spec(self, catalog_id: str, param: str) -> ParamSpec:
        return load_catalog()[catalog_id].params[param]

    def coverage(self) -> dict[str, Any]:
        cat = load_catalog()
        return {
            "devices": f"{len(self.devices)}/{len(cat)}",
            "library": f"{len(self.library)}/{len(load_library())}",
            "browser": len(self.browser),
        }

"""MirrorBackend: one ``Backend`` implementation for every DAW.

Each call re-reads the DAW, dry-runs the tool on the simulator over that state (so errors are the
ones the model saw in training), and sends the resulting edits to the ``Driver`` as one atomic
apply. There is no read-back verification or rollback: a driver that fails raises ``DriverError``
and the call returns an ``execution_error``."""

from __future__ import annotations

from typing import Any

from openenv_daw.server.backends import SimBackend
from openenv_daw.server.sim import ops
from openenv_daw.server.sim.errors import DawError
from openenv_daw.server.sim.session import ForeignDevice, Session

from .changes import AddTrack, Change, RemoveTrack, diff
from .devices import BrowserItem, DeviceMap
from .driver import SCRATCH_TRACK, Driver
from .ids import IdMap

READ_ONLY = {"get_session", "list_devices", "get_device_params"}


class MirrorBackend:
    def __init__(
        self,
        driver: Driver,
        device_map: DeviceMap | None = None,
        allow_destructive_load: bool = False,
    ) -> None:
        self.driver = driver
        self.device_map = device_map
        self.allow_destructive_load = allow_destructive_load
        self.ids = IdMap()

    # --- reading ------------------------------------------------------------------------
    def _read(self, notes: set[str] | frozenset[str] | str = frozenset()) -> Session:
        """Canonical mirror of the DAW. ``notes``: canonical clip ids to fetch, or ``"all"``."""
        raw = self.driver.read()
        raw.tracks = [t for t in raw.tracks if t.name != SCRATCH_TRACK]
        s = self.ids.canonicalize(raw)
        for t in s.tracks:
            for c in t.clips:
                if notes == "all" or c.id in notes:
                    got = self.driver.read_notes(self.ids.native(c.id))
                    c.notes = sorted(got, key=lambda n: (n.start_beat, n.pitch))
        return s

    @property
    def session(self) -> Session:
        return self._read("all")

    # --- Backend API --------------------------------------------------------------------
    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._call(tool, args)
        except DawError as e:
            return e.to_result()

    def _touched_clips(
        self, tool: str, args: dict[str, Any], s: Session
    ) -> set[str] | frozenset[str] | str:
        if tool == "get_session" and args.get("include_notes"):
            if args.get("track"):
                try:
                    return {c.id for c in ops.find_track(s, str(args["track"])).clips}
                except DawError:
                    return frozenset()
            return "all"
        if tool in (
            "insert_midi_notes",
            "remove_midi_notes",
            "delete_clip",
            "update_midi_clip",
        ) and args.get("clip"):
            try:
                return {ops.find_clip(s, str(args["clip"]))[1].id}
            except DawError:
                return frozenset()
        return frozenset()

    def _insert_browser_item(
        self, s: Session, track_ref: str, bi: BrowserItem, name: str | None = None
    ) -> dict[str, Any]:
        """Validate and stage a dynamically indexed DAW browser item on ``s`` as a read-only
        foreign device so ``diff`` emits ``AddForeignDevice`` for the driver."""
        t = ops.find_track(s, track_ref)
        if t.kind == "group":
            raise DawError("unsupported", f"cannot insert devices on group track {t.name!r}")
        if bi.role == "instrument":
            if t.kind != "midi":
                raise DawError(
                    "invalid_args",
                    f"instrument {bi.id!r} can only be inserted on a midi track, not {t.kind!r}",
                )
            if any(d.role == "instrument" for d in t.devices) or any(
                fd.role == "instrument" for fd in t.foreign_devices
            ):
                raise DawError("conflict", f"track {t.name!r} already has an instrument")
        fd = ForeignDevice(
            id=s.next_id("fdv"),
            name=name or bi.name,
            item=bi.id,
            role=bi.role,
        )
        t.foreign_devices.append(fd)
        return {
            "ok": True,
            "track": t.id,
            "device": {
                "id": fd.id,
                "device": bi.id,
                "name": fd.name,
                "role": bi.role,
                "kind": bi.kind,
                "foreign": True,
            },
        }

    def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        # Live-aware catalog discovery: only advertise devices, mapped library items, and
        # dynamically indexed browser items that this DAW can actually load.
        if tool == "list_devices" and self.device_map is not None:
            role = args.get("role")
            query = args.get("query")
            if query:
                return {"ok": True, "devices": self.device_map.search(str(query), role)}
            return {
                "ok": True,
                "devices": self.device_map.list_catalog(role),
                "hint": "Pass query=... to search installed presets, racks and plugins.",
            }

        probe = self._read()
        before = self._read(self._touched_clips(tool, args, probe))
        sim = SimBackend(Session.restore(before.snapshot()))

        bi = (
            self.device_map.find_browser_item(str(args.get("device", "")))
            if tool == "insert_device" and self.device_map is not None
            else None
        )
        if bi is not None:
            result = self._insert_browser_item(
                sim.session, str(args.get("track", "")), bi, args.get("name")
            )
        else:
            result = sim.call(tool, args)

        if not result.get("ok") or tool in READ_ONLY:
            return result
        changes = [c for c in diff(before, sim.session) if not _foreign_only(c)]
        if not changes:
            return result
        try:
            applied = self.driver.apply(changes, self.ids)
        except Exception as e:
            return {
                "ok": False,
                "error": {"code": "execution_error", "message": f"the DAW rejected the edit: {e}"},
            }
        if applied.warnings:
            result["warnings"] = list(applied.warnings)
        return result

    # --- loading ------------------------------------------------------------------------
    def load(self, session: Session) -> None:
        raw = self.driver.read()
        if not self.allow_destructive_load or not any(t.name == SCRATCH_TRACK for t in raw.tracks):
            raise DawError(
                "unsupported",
                f"refusing to overwrite the project: needs allow_destructive_load=True and a "
                f"track named {SCRATCH_TRACK!r}",
            )
        current = self._read("all")
        removal: list[Change] = [RemoveTrack(t.id) for t in current.tracks if t.kind != "group"]
        if removal:
            self.driver.apply(removal, self.ids)
        for t in current.tracks:
            if t.kind != "group":
                self.ids._c2n.pop(t.id, None)
        self.ids._n2c = {k: v for k, v in self.ids._n2c.items() if v in self.ids._c2n}
        for k, v in session.counters.items():
            self.ids.counters[k] = max(self.ids.counters.get(k, 0), v)
        base = self._read("all")
        target = Session.restore(session.snapshot())
        changes = [c for c in diff(base, target) if not _foreign_only(c)]
        if changes:
            self.driver.apply(changes, self.ids)

    def snapshot(self) -> dict[str, Any]:
        return self.session.snapshot()

    def restore(self, data: dict[str, Any]) -> None:
        raise DawError("unsupported", "restore is not supported by DAW adapters")

    def close(self) -> None:
        close = getattr(self.driver, "close", None)
        if callable(close):
            close()


def _foreign_only(c: Change) -> bool:
    return isinstance(c, AddTrack) and c.kind not in ("midi", "audio", "return")

"""Thread-safe ERAE II engine: rtmidi wrapper, API session, zone/touch state."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import rtmidi

from protocol import (
    FingerEvent,
    msg_api_disable,
    msg_api_enable,
    msg_api_version,
    msg_clear_zone,
    msg_draw_image,
    msg_draw_pixel,
    msg_draw_rectangle,
    msg_zone_boundary,
    parse_api_version,
    parse_fingerstream,
    parse_zone_boundary,
    SYSEX_START,
    SYSEX_END,
)


@dataclass
class TouchSnapshot:
    """Snapshot of a currently active touch."""

    finger_id: int
    zone_id: int
    x: float
    y: float
    z: float
    action: int
    timestamp: float


class EraeEngine:
    """Thread-safe ERAE II MIDI engine with API session management."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._midi_out: rtmidi.MidiOut | None = None
        self._midi_in: rtmidi.MidiIn | None = None
        self._out_port_name: str = ""
        self._in_port_name: str = ""
        self._connected: bool = False

        # API session
        self._api_active: bool = False
        self._api_prefix: list[int] = [0x01, 0x02, 0x03]

        # Zone cache: zone_id -> (width, height)
        self._zones: dict[int, tuple[int, int]] = {}
        self._zone_event = threading.Event()

        # Touch state
        self._monitoring: bool = False
        self._touch_log: deque[FingerEvent] = deque(maxlen=500)
        self._active_touches: dict[int, TouchSnapshot] = {}

        # SysEx collection
        self._sysex_buffer: list[list[int]] = []
        self._sysex_event = threading.Event()

        # API version
        self._api_version: int | None = None
        self._version_event = threading.Event()

    # -- Properties ----------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def api_active(self) -> bool:
        return self._api_active

    @property
    def zones(self) -> dict[int, tuple[int, int]]:
        return dict(self._zones)

    @property
    def port_info(self) -> dict[str, str]:
        return {"output": self._out_port_name, "input": self._in_port_name}

    @property
    def is_monitoring(self) -> bool:
        return self._monitoring

    @property
    def touch_log_count(self) -> int:
        return len(self._touch_log)

    # -- Port discovery ------------------------------------------------------

    @staticmethod
    def list_output_ports() -> list[str]:
        m = rtmidi.MidiOut()
        ports = m.get_ports()
        del m
        return ports

    @staticmethod
    def list_input_ports() -> list[str]:
        m = rtmidi.MidiIn()
        ports = m.get_ports()
        del m
        return ports

    @staticmethod
    def find_erae_ports() -> dict[str, dict[str, list[dict[str, str | int]]]]:
        """Auto-detect ERAE II ports, categorized by type.

        Returns dict with 'output' and 'input' keys, each containing
        'lab', 'main', 'mpe' lists of {name, index} dicts.
        """
        result: dict[str, dict[str, list[dict[str, str | int]]]] = {
            "output": {"lab": [], "main": [], "mpe": [], "other": []},
            "input": {"lab": [], "main": [], "mpe": [], "other": []},
        }

        for direction, ports in [
            ("output", EraeEngine.list_output_ports()),
            ("input", EraeEngine.list_input_ports()),
        ]:
            for idx, name in enumerate(ports):
                low = name.lower()
                if "erae" not in low and "embodme" not in low:
                    continue
                entry = {"name": name, "index": idx}
                if "lab" in low:
                    result[direction]["lab"].append(entry)
                elif "mpe" in low:
                    result[direction]["mpe"].append(entry)
                else:
                    result[direction]["main"].append(entry)

        return result

    # -- Connect / Disconnect ------------------------------------------------

    def connect(
        self,
        output_port: str | int = "",
        input_port: str | int = "",
    ) -> str:
        """Connect to ERAE II MIDI ports.

        For API commands: output should be the Lab port.
        For fingerstream input: input should be the Main port.
        Accepts port name substring (case-insensitive) or integer index.
        """
        if self._connected:
            self.disconnect()

        self._midi_out = rtmidi.MidiOut()
        self._midi_in = rtmidi.MidiIn()
        self._midi_in.ignore_types(sysex=False)  # We need SysEx!

        out_ports = self._midi_out.get_ports()
        in_ports = self._midi_in.get_ports()

        # Resolve output port
        out_idx = self._find_port(out_ports, output_port)
        if out_idx is None:
            raise ValueError(f"Output port not found: {output_port!r}. Available: {out_ports}")
        self._midi_out.open_port(out_idx)
        self._out_port_name = out_ports[out_idx]

        # Resolve input port
        in_idx = self._find_port(in_ports, input_port)
        if in_idx is None:
            # Fallback: try same substring as output
            if isinstance(output_port, str) and output_port:
                in_idx = self._find_port(in_ports, output_port)
            if in_idx is None and in_ports:
                in_idx = 0
        if in_idx is None:
            raise ValueError(f"Input port not found: {input_port!r}. Available: {in_ports}")
        self._midi_in.open_port(in_idx)
        self._in_port_name = in_ports[in_idx]

        self._midi_in.set_callback(self._input_callback)
        self._connected = True

        return f"Connected: out={self._out_port_name}, in={self._in_port_name}"

    def disconnect(self) -> str:
        """Disconnect from ERAE II. Disables API if active."""
        if self._api_active:
            try:
                self._send(msg_api_disable())
            except Exception:
                pass
            self._api_active = False

        if self._midi_out:
            self._midi_out.close_port()
            del self._midi_out
            self._midi_out = None
        if self._midi_in:
            self._midi_in.close_port()
            del self._midi_in
            self._midi_in = None

        self._connected = False
        self._out_port_name = ""
        self._in_port_name = ""
        self._zones.clear()
        self._active_touches.clear()
        self._api_version = None
        return "Disconnected from ERAE II."

    # -- API session ---------------------------------------------------------

    def api_enable(self, prefix: list[int] | None = None) -> str:
        """Enable ERAE API session. Performs: disable stale → enable → clear → discover."""
        self._require_connection()
        if prefix:
            self._api_prefix = prefix

        # Disable any stale session
        self._send(msg_api_disable())
        time.sleep(0.1)

        # Enable
        self._send(msg_api_enable(self._api_prefix))
        time.sleep(0.1)
        self._api_active = True

        # Clear default zone
        self._send(msg_clear_zone(0))
        time.sleep(0.05)

        # Discover zone 0
        self._zone_event.clear()
        self._send(msg_zone_boundary(0))
        self._zone_event.wait(timeout=1.0)

        zone_info = ""
        if 0 in self._zones:
            w, h = self._zones[0]
            zone_info = f" Zone 0: {w}x{h}"

        return f"API enabled (prefix {self._api_prefix}).{zone_info}"

    def api_disable(self) -> str:
        """Disable ERAE API session."""
        self._require_connection()
        self._send(msg_api_disable())
        self._api_active = False
        return "API disabled."

    def api_version(self) -> str:
        """Request API version from device."""
        self._require_connection()
        self._version_event.clear()
        self._send(msg_api_version())
        self._version_event.wait(timeout=2.0)
        if self._api_version is not None:
            return f"API version: {self._api_version}"
        return "No version reply received (timeout)."

    # -- Zone operations -----------------------------------------------------

    def discover_zone(self, zone_id: int = 0) -> dict[str, int] | None:
        """Request zone boundary and wait for reply. Returns {zone_id, width, height}."""
        self._require_connection()
        self._zone_event.clear()
        self._send(msg_zone_boundary(zone_id))
        self._zone_event.wait(timeout=2.0)
        if zone_id in self._zones:
            w, h = self._zones[zone_id]
            return {"zone_id": zone_id, "width": w, "height": h}
        return None

    def clear_zone(self, zone_id: int = 0) -> None:
        """Clear zone to black."""
        self._require_api()
        self._send(msg_clear_zone(zone_id))

    def get_zone_info(self) -> dict[int, tuple[int, int]]:
        """Return all known zone dimensions."""
        return dict(self._zones)

    # -- Draw operations -----------------------------------------------------

    def draw_pixel(self, zone_id: int, x: int, y: int, r: int, g: int, b: int) -> None:
        """Draw a single pixel. Coordinates in hardware space (bottom-left origin)."""
        self._require_api()
        self._send(msg_draw_pixel(zone_id, x, y, r, g, b))

    def draw_rectangle(
        self, zone_id: int, x: int, y: int, w: int, h: int, r: int, g: int, b: int
    ) -> None:
        """Draw a filled rectangle. Coordinates in hardware space."""
        self._require_api()
        self._send(msg_draw_rectangle(zone_id, x, y, w, h, r, g, b))

    def draw_image(self, zone_id: int, x: int, y: int, w: int, h: int, rgb_data: bytes | bytearray) -> None:
        """Draw image from flat RGB array. Data in hardware coordinate order."""
        self._require_api()
        self._send(msg_draw_image(zone_id, x, y, w, h, rgb_data))

    def fill_zone(self, zone_id: int, r: int, g: int, b: int) -> None:
        """Fill entire zone with a solid color using draw_rectangle."""
        self._require_api()
        if zone_id in self._zones:
            w, h = self._zones[zone_id]
        else:
            w, h = 42, 24  # default
        self._send(msg_draw_rectangle(zone_id, 0, 0, w, h, r, g, b))

    # -- Touch monitoring ----------------------------------------------------

    def start_touch_monitor(self) -> None:
        """Start logging touch events."""
        self._monitoring = True
        self._touch_log.clear()
        self._active_touches.clear()

    def stop_touch_monitor(self) -> None:
        """Stop logging touch events."""
        self._monitoring = False

    def get_touch_log(self, count: int = 50, action_filter: str = "") -> list[dict]:
        """Get recent touch events. Optional filter by action name."""
        events = list(self._touch_log)
        if action_filter:
            events = [e for e in events if e.action_name == action_filter.lower()]
        events = events[-count:]
        return [
            {
                "finger_id": e.finger_id,
                "zone_id": e.zone_id,
                "action": e.action_name,
                "x": round(e.x, 3),
                "y": round(e.y, 3),
                "z": round(e.z, 4),
                "timestamp": round(e.timestamp, 3),
            }
            for e in events
        ]

    def get_active_touches(self) -> list[dict]:
        """Get currently held fingers."""
        return [
            {
                "finger_id": t.finger_id,
                "zone_id": t.zone_id,
                "x": round(t.x, 3),
                "y": round(t.y, 3),
                "z": round(t.z, 4),
            }
            for t in self._active_touches.values()
        ]

    # -- Raw SysEx -----------------------------------------------------------

    def send_raw_sysex(self, data: list[int]) -> None:
        """Send raw SysEx bytes. Auto-frames with F0/F7 if needed."""
        self._require_connection()
        if data and data[0] != SYSEX_START:
            data = [SYSEX_START] + data
        if data and data[-1] != SYSEX_END:
            data.append(SYSEX_END)
        self._send(data)

    # -- Internal ------------------------------------------------------------

    def _require_connection(self) -> None:
        if not self._connected:
            raise ValueError("Not connected to ERAE II. Use connect_erae first.")

    def _require_api(self) -> None:
        self._require_connection()
        if not self._api_active:
            raise ValueError("API not enabled. Use api_enable first.")

    def _send(self, message: list[int]) -> None:
        """Thread-safe MIDI send."""
        with self._lock:
            if self._midi_out:
                self._midi_out.send_message(message)

    def _input_callback(self, event: tuple, data: object = None) -> None:
        """rtmidi input callback — routes SysEx messages."""
        message, delta_time = event
        if not message or message[0] != SYSEX_START:
            return

        # Strip F0 and F7
        inner = message[1:-1] if len(message) > 2 and message[-1] == SYSEX_END else message[1:]

        # Check if this message starts with our receiver prefix
        prefix = self._api_prefix
        if len(inner) >= len(prefix) and list(inner[: len(prefix)]) == prefix:
            payload = inner  # includes prefix
            self._handle_erae_reply(payload)

    def _handle_erae_reply(self, payload: list[int]) -> None:
        """Route an ERAE reply (with prefix still attached)."""
        prefix_len = len(self._api_prefix)
        if len(payload) <= prefix_len:
            return

        marker = payload[prefix_len]

        if marker == 0x7F:
            # Non-finger control reply
            self._handle_control_reply(payload, prefix_len)
        else:
            # Fingerstream touch event
            self._handle_fingerstream(payload, prefix_len)

    def _handle_control_reply(self, payload: list[int], prefix_len: int) -> None:
        """Handle zone boundary and API version replies."""
        result = parse_zone_boundary(payload, prefix_len)
        if result:
            zone_id, w, h = result
            self._zones[zone_id] = (w, h)
            self._zone_event.set()
            return

        version = parse_api_version(payload, prefix_len)
        if version is not None:
            self._api_version = version
            self._version_event.set()

    def _handle_fingerstream(self, payload: list[int], prefix_len: int) -> None:
        """Parse and log a fingerstream touch event."""
        event = parse_fingerstream(payload, prefix_len)
        if event is None:
            return

        event.timestamp = time.time()

        if self._monitoring:
            self._touch_log.append(event)

        # Update active touches
        from protocol import ACTION_DOWN, ACTION_MOVE, ACTION_UP, ACTION_HOVER

        if event.action in (ACTION_DOWN, ACTION_MOVE):
            self._active_touches[event.finger_id] = TouchSnapshot(
                finger_id=event.finger_id,
                zone_id=event.zone_id,
                x=event.x,
                y=event.y,
                z=event.z,
                action=event.action,
                timestamp=event.timestamp,
            )
        elif event.action == ACTION_UP:
            self._active_touches.pop(event.finger_id, None)
        elif event.action == ACTION_HOVER:
            self._active_touches[event.finger_id] = TouchSnapshot(
                finger_id=event.finger_id,
                zone_id=event.zone_id,
                x=event.x,
                y=event.y,
                z=event.z,
                action=event.action,
                timestamp=event.timestamp,
            )

    @staticmethod
    def _find_port(ports: list[str], query: str | int) -> int | None:
        """Find port by substring match (case-insensitive) or integer index."""
        if isinstance(query, int):
            return query if 0 <= query < len(ports) else None
        if not query:
            return None
        q = query.lower()
        for idx, name in enumerate(ports):
            if q in name.lower():
                return idx
        return None

"""ERAE II SysEx protocol: constants, message builders, bitize7, fingerstream parser, pixel font."""

from __future__ import annotations

import struct
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# SysEx framing
# ---------------------------------------------------------------------------
SYSEX_START = 0xF0
SYSEX_END = 0xF7

# Header bytes: manufacturer + hardware + network/service/api
HEADER = bytes([0x00, 0x21, 0x50, 0x00, 0x01, 0x00, 0x02, 0x01, 0x01, 0x04])

# ---------------------------------------------------------------------------
# Command bytes
# ---------------------------------------------------------------------------
CMD_API_ENABLE = 0x01
CMD_API_DISABLE = 0x02
CMD_ZONE_BOUNDARY = 0x10
CMD_CLEAR_ZONE = 0x20
CMD_DRAW_PIXEL = 0x21
CMD_DRAW_RECTANGLE = 0x22
CMD_DRAW_IMAGE = 0x23
CMD_API_VERSION = 0x7F

# Reply markers (after receiver prefix)
REPLY_NON_FINGER = 0x7F
REPLY_ZONE_BOUNDARY = 0x01
REPLY_API_VERSION = 0x02

# Finger action codes
ACTION_DOWN = 0
ACTION_MOVE = 1
ACTION_UP = 2
ACTION_HOVER = 3  # synthesized when z < HOVER_THRESHOLD

HOVER_THRESHOLD = 0.05

ACTION_NAMES = {ACTION_DOWN: "down", ACTION_MOVE: "move", ACTION_UP: "up", ACTION_HOVER: "hover"}

# ---------------------------------------------------------------------------
# bitize7 encoding — MSB byte stores byte j's MSB in bit (6-j)
# ---------------------------------------------------------------------------


def bitize7_size(length: int) -> int:
    """Compute encoded size after bitize7 encoding."""
    full, rem = divmod(length, 7)
    return full * 8 + (1 + rem if rem else 0)


def unbitize7_size(length: int) -> int:
    """Compute original size from bitize7-encoded size."""
    full, rem = divmod(length, 8)
    return full * 7 + (rem - 1 if rem else 0)


def bitize7(data: bytes | bytearray, checksum: bool = True) -> bytearray:
    """Encode bytes to 7-bit MIDI-safe format with optional XOR checksum."""
    out = bytearray()
    for i in range(0, len(data), 7):
        chunk = data[i : i + 7]
        msb = 0
        for j, byte in enumerate(chunk):
            msb |= (byte & 0x80) >> (j + 1)
        out.append(msb)
        for byte in chunk:
            out.append(byte & 0x7F)
    if checksum:
        chk = 0
        for b in out:
            chk ^= b
        out.append(chk)
    return out


def unbitize7(encoded: bytes | bytearray) -> bytearray:
    """Decode bitize7-encoded data (ignores trailing checksum if present)."""
    out_len = unbitize7_size(len(encoded))
    out = bytearray(out_len)
    i = 0
    out_idx = 0
    while i < len(encoded):
        for j in range(7):
            data_pos = i + j + 1
            if data_pos < len(encoded) and out_idx + j < out_len:
                out[out_idx + j] = ((encoded[i] << (j + 1)) & 0x80) | encoded[data_pos]
        out_idx += 7
        i += 8
    return out


# ---------------------------------------------------------------------------
# SysEx message builders
# ---------------------------------------------------------------------------


def _build_sysex(payload: list[int] | bytes) -> list[int]:
    """Wrap payload with F0 + HEADER + payload + F7."""
    msg = [SYSEX_START] + list(HEADER) + list(payload) + [SYSEX_END]
    return msg


def msg_api_enable(prefix: list[int]) -> list[int]:
    """Build API Enable SysEx message."""
    return _build_sysex([CMD_API_ENABLE] + prefix)


def msg_api_disable() -> list[int]:
    """Build API Disable SysEx message."""
    return _build_sysex([CMD_API_DISABLE])


def msg_api_version() -> list[int]:
    """Build API Version request SysEx message."""
    return _build_sysex([CMD_API_VERSION])


def msg_zone_boundary(zone_id: int) -> list[int]:
    """Build Zone Boundary request SysEx message."""
    return _build_sysex([CMD_ZONE_BOUNDARY, zone_id & 0x7F])


def msg_clear_zone(zone_id: int) -> list[int]:
    """Build Clear Zone SysEx message."""
    return _build_sysex([CMD_CLEAR_ZONE, zone_id & 0x7F])


def msg_draw_pixel(zone_id: int, x: int, y: int, r: int, g: int, b: int) -> list[int]:
    """Build Draw Pixel SysEx. All values 7-bit, origin bottom-left."""
    return _build_sysex([
        CMD_DRAW_PIXEL,
        zone_id & 0x7F,
        x & 0x7F,
        y & 0x7F,
        r & 0x7F,
        g & 0x7F,
        b & 0x7F,
    ])


def msg_draw_rectangle(
    zone_id: int, x: int, y: int, w: int, h: int, r: int, g: int, b: int
) -> list[int]:
    """Build Draw Rectangle SysEx. All values 7-bit, origin bottom-left."""
    return _build_sysex([
        CMD_DRAW_RECTANGLE,
        zone_id & 0x7F,
        x & 0x7F,
        y & 0x7F,
        w & 0x7F,
        h & 0x7F,
        r & 0x7F,
        g & 0x7F,
        b & 0x7F,
    ])


def msg_draw_image(
    zone_id: int, x: int, y: int, w: int, h: int, rgb_data: bytes | bytearray
) -> list[int]:
    """Build Draw Image SysEx. rgb_data is flat w*h*3 bytes (7-bit RGB values).

    The data is bitize7-encoded with checksum appended internally.
    """
    encoded = bitize7(rgb_data, checksum=True)
    payload = [CMD_DRAW_IMAGE, zone_id & 0x7F, x & 0x7F, y & 0x7F, w & 0x7F, h & 0x7F]
    payload.extend(encoded)
    return _build_sysex(payload)


# ---------------------------------------------------------------------------
# Fingerstream parser
# ---------------------------------------------------------------------------


@dataclass
class FingerEvent:
    """Parsed fingerstream touch event."""

    finger_id: int
    zone_id: int
    action: int  # 0=down, 1=move, 2=up, 3=hover (synthesized)
    x: float
    y: float
    z: float  # pressure (0.0 = no contact)
    timestamp: float = 0.0

    @property
    def action_name(self) -> str:
        return ACTION_NAMES.get(self.action, f"unknown({self.action})")


def parse_fingerstream(data: bytes | list[int], prefix_len: int = 3) -> FingerEvent | None:
    """Parse a fingerstream SysEx payload (after stripping F0/F7 and prefix).

    Args:
        data: Raw bytes after F0, starting at prefix.
        prefix_len: Number of prefix bytes to skip (default 3).

    Returns:
        FingerEvent or None if data is a non-finger message.
    """
    if len(data) < prefix_len + 2:
        return None

    offset = prefix_len

    # Check for non-finger reply (control message)
    if data[offset] == REPLY_NON_FINGER:
        return None

    action_byte = data[offset]
    offset += 1
    zone_id = data[offset]
    offset += 1
    action = action_byte & 0x07

    # Finger ID: 8 bytes → bitize7_size(8) = 10 encoded bytes
    fid_len = bitize7_size(8)  # 10
    if offset + fid_len > len(data):
        return None
    fid_raw = unbitize7(bytes(data[offset : offset + fid_len]))
    offset += fid_len

    # Reconstruct uint64 little-endian
    finger_id = 0
    for i in range(min(8, len(fid_raw)) - 1, -1, -1):
        finger_id = (finger_id << 8) | fid_raw[i]

    # XYZ: 12 bytes (3x float32) → bitize7_size(12) = 14 encoded bytes
    xyz_len = bitize7_size(12)  # 14
    if offset + xyz_len > len(data):
        return None
    xyz_raw = unbitize7(bytes(data[offset : offset + xyz_len]))

    # Unpack 3 little-endian float32
    x = struct.unpack("<f", bytes(xyz_raw[0:4]))[0]
    y = struct.unpack("<f", bytes(xyz_raw[4:8]))[0]
    z = struct.unpack("<f", bytes(xyz_raw[8:12]))[0]

    # Synthesize hover if pressure below threshold
    if action == ACTION_DOWN and z < HOVER_THRESHOLD:
        action = ACTION_HOVER

    return FingerEvent(finger_id=finger_id, zone_id=zone_id, action=action, x=x, y=y, z=z)


def parse_zone_boundary(data: bytes | list[int], prefix_len: int = 3) -> tuple[int, int, int] | None:
    """Parse zone boundary reply. Returns (zone_id, width, height) or None."""
    offset = prefix_len
    if len(data) < offset + 4:
        return None
    if data[offset] != REPLY_NON_FINGER:
        return None
    offset += 1
    if data[offset] != REPLY_ZONE_BOUNDARY:
        return None
    offset += 1
    zone_id = data[offset]
    offset += 1
    w = data[offset]
    offset += 1
    h = data[offset] if offset < len(data) else 0
    if w > 0x7F or h > 0x7F:
        return None
    return (zone_id, w, h)


def parse_api_version(data: bytes | list[int], prefix_len: int = 3) -> int | None:
    """Parse API version reply. Returns version byte or None."""
    offset = prefix_len
    if len(data) < offset + 3:
        return None
    if data[offset] != REPLY_NON_FINGER:
        return None
    offset += 1
    if data[offset] != REPLY_API_VERSION:
        return None
    offset += 1
    return data[offset]


# ---------------------------------------------------------------------------
# Named colors (7-bit RGB)
# ---------------------------------------------------------------------------

COLOR_MAP: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (127, 127, 127),
    "red": (127, 0, 0),
    "green": (0, 127, 0),
    "blue": (0, 0, 127),
    "yellow": (127, 127, 0),
    "cyan": (0, 127, 127),
    "magenta": (127, 0, 127),
    "orange": (127, 64, 0),
    "purple": (80, 0, 127),
    "pink": (127, 40, 80),
    "lime": (64, 127, 0),
    "teal": (0, 80, 80),
    "gray": (40, 40, 40),
    "grey": (40, 40, 40),
    "dim_white": (20, 20, 20),
}


def color_from_name(name: str) -> tuple[int, int, int] | None:
    """Look up a named color. Returns (r, g, b) in 7-bit or None."""
    return COLOR_MAP.get(name.lower().strip())


def rgb_8bit_to_7bit(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert standard 0-255 RGB to ERAE 0-127 RGB."""
    return (r >> 1, g >> 1, b >> 1)


# ---------------------------------------------------------------------------
# 3x5 pixel font — each char is a list of 5 rows, each row is 3 bits
# ---------------------------------------------------------------------------

FONT_3X5: dict[str, list[int]] = {
    "A": [0b010, 0b101, 0b111, 0b101, 0b101],
    "B": [0b110, 0b101, 0b110, 0b101, 0b110],
    "C": [0b011, 0b100, 0b100, 0b100, 0b011],
    "D": [0b110, 0b101, 0b101, 0b101, 0b110],
    "E": [0b111, 0b100, 0b110, 0b100, 0b111],
    "F": [0b111, 0b100, 0b110, 0b100, 0b100],
    "G": [0b011, 0b100, 0b101, 0b101, 0b011],
    "H": [0b101, 0b101, 0b111, 0b101, 0b101],
    "I": [0b111, 0b010, 0b010, 0b010, 0b111],
    "J": [0b001, 0b001, 0b001, 0b101, 0b010],
    "K": [0b101, 0b101, 0b110, 0b101, 0b101],
    "L": [0b100, 0b100, 0b100, 0b100, 0b111],
    "M": [0b101, 0b111, 0b111, 0b101, 0b101],
    "N": [0b101, 0b111, 0b111, 0b111, 0b101],
    "O": [0b010, 0b101, 0b101, 0b101, 0b010],
    "P": [0b110, 0b101, 0b110, 0b100, 0b100],
    "Q": [0b010, 0b101, 0b101, 0b111, 0b011],
    "R": [0b110, 0b101, 0b110, 0b101, 0b101],
    "S": [0b011, 0b100, 0b010, 0b001, 0b110],
    "T": [0b111, 0b010, 0b010, 0b010, 0b010],
    "U": [0b101, 0b101, 0b101, 0b101, 0b010],
    "V": [0b101, 0b101, 0b101, 0b010, 0b010],
    "W": [0b101, 0b101, 0b111, 0b111, 0b101],
    "X": [0b101, 0b101, 0b010, 0b101, 0b101],
    "Y": [0b101, 0b101, 0b010, 0b010, 0b010],
    "Z": [0b111, 0b001, 0b010, 0b100, 0b111],
    "0": [0b111, 0b101, 0b101, 0b101, 0b111],
    "1": [0b010, 0b110, 0b010, 0b010, 0b111],
    "2": [0b110, 0b001, 0b010, 0b100, 0b111],
    "3": [0b110, 0b001, 0b010, 0b001, 0b110],
    "4": [0b101, 0b101, 0b111, 0b001, 0b001],
    "5": [0b111, 0b100, 0b110, 0b001, 0b110],
    "6": [0b011, 0b100, 0b111, 0b101, 0b111],
    "7": [0b111, 0b001, 0b010, 0b010, 0b010],
    "8": [0b111, 0b101, 0b010, 0b101, 0b111],
    "9": [0b111, 0b101, 0b111, 0b001, 0b110],
    " ": [0b000, 0b000, 0b000, 0b000, 0b000],
    ".": [0b000, 0b000, 0b000, 0b000, 0b010],
    "!": [0b010, 0b010, 0b010, 0b000, 0b010],
    "?": [0b110, 0b001, 0b010, 0b000, 0b010],
    "-": [0b000, 0b000, 0b111, 0b000, 0b000],
    ":": [0b000, 0b010, 0b000, 0b010, 0b000],
    "/": [0b001, 0b001, 0b010, 0b100, 0b100],
    "+": [0b000, 0b010, 0b111, 0b010, 0b000],
    "=": [0b000, 0b111, 0b000, 0b111, 0b000],
    "#": [0b101, 0b111, 0b101, 0b111, 0b101],
    "<": [0b001, 0b010, 0b100, 0b010, 0b001],
    ">": [0b100, 0b010, 0b001, 0b010, 0b100],
}


def render_text(
    text: str,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    spacing: int = 1,
) -> tuple[int, int, list[tuple[int, int]]]:
    """Render text to a list of (x, y) pixel coordinates using the 3x5 font.

    Returns (total_width, total_height=5, pixel_positions).
    Origin is top-left; caller must Y-flip for ERAE hardware coords.
    """
    pixels: list[tuple[int, int]] = []
    cursor_x = 0
    for ch in text.upper():
        glyph = FONT_3X5.get(ch)
        if glyph is None:
            cursor_x += 2 + spacing  # unknown char = narrow space
            continue
        for row_idx, row_bits in enumerate(glyph):
            for col in range(3):
                if row_bits & (1 << (2 - col)):
                    pixels.append((cursor_x + col, row_idx))
        cursor_x += 3 + spacing
    total_width = max(cursor_x - spacing, 0) if text else 0
    return (total_width, 5, pixels)

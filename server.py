"""ERAE II MCP Server — control an Embodme ERAE Touch II over USB MIDI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from mcp.server.fastmcp import Context, FastMCP

from config import EraeConfig
from erae_engine import EraeEngine
from protocol import (
    COLOR_MAP,
    color_from_name,
    render_text,
    rgb_8bit_to_7bit,
)

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[dict]:
    config = EraeConfig.from_env()
    engine = EraeEngine()

    if config.auto_connect:
        try:
            out_port = config.output_port
            in_port = config.input_port
            if not out_port:
                # Auto-detect: output=lab, input=main
                erae = EraeEngine.find_erae_ports()
                if erae["output"]["lab"]:
                    out_port = erae["output"]["lab"][0]["index"]
                elif erae["output"]["main"]:
                    out_port = erae["output"]["main"][0]["index"]
                if erae["input"]["main"]:
                    in_port = erae["input"]["main"][0]["index"]
                elif erae["input"]["lab"]:
                    in_port = erae["input"]["lab"][0]["index"]

            if out_port is not None:
                result = engine.connect(output_port=out_port, input_port=in_port or out_port)
                print(f"[erae-mcp] Auto-connected: {result}")
                # Auto-enable API
                api_result = engine.api_enable(config.api_prefix)
                print(f"[erae-mcp] {api_result}")
        except Exception as e:
            print(f"[erae-mcp] Auto-connect failed: {e}")

    yield {"engine": engine, "config": config}

    engine.disconnect()


mcp = FastMCP(
    "erae-midi",
    instructions=(
        "Control an Embodme ERAE Touch II pressure-sensitive LED surface. "
        "Commands go via SysEx over USB MIDI. Typical workflow: "
        "connect_erae → api_enable → draw/touch tools → api_disable → disconnect."
    ),
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------


def _engine(ctx: Context) -> EraeEngine:
    return ctx.request_context.lifespan_context["engine"]


def _config(ctx: Context) -> EraeConfig:
    return ctx.request_context.lifespan_context["config"]


def _require_connection(ctx: Context) -> EraeEngine:
    engine = _engine(ctx)
    if not engine.connected:
        raise ValueError("Not connected to ERAE II. Use connect_erae first.")
    return engine


def _require_api(ctx: Context) -> EraeEngine:
    engine = _engine(ctx)
    if not engine.connected:
        raise ValueError("Not connected to ERAE II. Use connect_erae first.")
    if not engine.api_active:
        raise ValueError("API not enabled. Use api_enable first.")
    return engine


# ---------------------------------------------------------------------------
# 1. Connection tools (4)
# ---------------------------------------------------------------------------


@mcp.tool()
async def list_midi_ports(ctx: Context) -> str:
    """List all available MIDI input and output ports."""
    loop = asyncio.get_event_loop()
    out_ports = await loop.run_in_executor(None, EraeEngine.list_output_ports)
    in_ports = await loop.run_in_executor(None, EraeEngine.list_input_ports)

    lines = ["OUTPUT PORTS:"]
    for i, p in enumerate(out_ports):
        lines.append(f"  [{i}] {p}")
    if not out_ports:
        lines.append("  (none)")
    lines.append("\nINPUT PORTS:")
    for i, p in enumerate(in_ports):
        lines.append(f"  [{i}] {p}")
    if not in_ports:
        lines.append("  (none)")
    return "\n".join(lines)


@mcp.tool()
async def find_erae_ports(ctx: Context) -> str:
    """Auto-detect ERAE II MIDI ports, categorized by type (Lab, Main, MPE).

    API commands should be sent to the Lab output port.
    Fingerstream touch data arrives on the Main input port.
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, EraeEngine.find_erae_ports)

    lines = []
    for direction in ("output", "input"):
        lines.append(f"{direction.upper()} PORTS:")
        found = False
        for category in ("lab", "main", "mpe", "other"):
            for port in result[direction][category]:
                lines.append(f"  [{port['index']}] {port['name']} ({category})")
                found = True
        if not found:
            lines.append("  (no ERAE ports found)")
    return "\n".join(lines)


@mcp.tool()
async def connect_erae(
    ctx: Context,
    output_port: str = "",
    input_port: str = "",
) -> str:
    """Connect to ERAE II MIDI ports.

    Args:
        output_port: Port name substring or index for sending commands (Lab port).
            If empty, auto-detects ERAE Lab port.
        input_port: Port name substring or index for receiving touch data (Main port).
            If empty, auto-detects ERAE Main port.
    """
    engine = _engine(ctx)
    config = _config(ctx)
    loop = asyncio.get_event_loop()

    out = output_port or config.output_port
    inp = input_port or config.input_port

    # Auto-detect out and inp INDEPENDENTLY.  The old code only ran the
    # input auto-detect block if out was empty — when the user passed
    # `output_port` explicitly, `inp` was left empty and later fell back
    # to the OUTPUT port (Lab), missing the fingerstream that only
    # arrives on Main.
    erae = None
    if not out or not inp:
        erae = await loop.run_in_executor(None, EraeEngine.find_erae_ports)

    if not out and erae is not None:
        if erae["output"]["lab"]:
            out = erae["output"]["lab"][0]["index"]
        elif erae["output"]["main"]:
            out = erae["output"]["main"][0]["index"]
        else:
            return "No ERAE output ports found. Is the device connected?"

    if not inp and erae is not None:
        if erae["input"]["main"]:
            inp = erae["input"]["main"][0]["index"]
        elif erae["input"]["lab"]:
            inp = erae["input"]["lab"][0]["index"]

    # Try to parse as int
    try:
        out = int(out)
    except (ValueError, TypeError):
        pass
    try:
        inp = int(inp)
    except (ValueError, TypeError):
        pass

    # Do NOT use `inp or out` here — when the Main input port lives at
    # integer index 0 (common on macOS CoreMIDI enumeration), `0 or out`
    # collapses to `out` (the Lab output port), silently routing
    # fingerstream capture to the wrong port.  Pass inp as-is; the
    # engine handles empty-string with its own substring fallback.
    result = await loop.run_in_executor(None, engine.connect, out, inp)
    return result


@mcp.tool()
async def disconnect_erae(ctx: Context) -> str:
    """Disconnect from ERAE II (disables API first if active)."""
    engine = _engine(ctx)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, engine.disconnect)


# ---------------------------------------------------------------------------
# 2. API Session tools (3)
# ---------------------------------------------------------------------------


@mcp.tool()
async def api_enable(ctx: Context) -> str:
    """Start ERAE API session.

    Performs: disable stale session → enable → clear zone 0 → discover zone dimensions.
    Must be connected first.
    """
    engine = _require_connection(ctx)
    config = _config(ctx)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, engine.api_enable, config.api_prefix)


@mcp.tool()
async def api_disable(ctx: Context) -> str:
    """End ERAE API session. The surface returns to normal ERAE Lab behavior."""
    engine = _require_connection(ctx)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, engine.api_disable)


@mcp.tool()
async def api_version(ctx: Context) -> str:
    """Request API version from ERAE II device."""
    engine = _require_connection(ctx)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, engine.api_version)


# ---------------------------------------------------------------------------
# 3. Zone tools (3)
# ---------------------------------------------------------------------------


@mcp.tool()
async def discover_zone(ctx: Context, zone_id: int = 0) -> str:
    """Request zone boundary from ERAE II. Returns width and height in pixels.

    Args:
        zone_id: Zone number (default 0).
    """
    engine = _require_connection(ctx)
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, engine.discover_zone, zone_id)
    if result:
        return f"Zone {result['zone_id']}: {result['width']}x{result['height']} pixels"
    return f"No reply from zone {zone_id} (timeout)."


@mcp.tool()
async def clear_zone(ctx: Context, zone_id: int = 0) -> str:
    """Clear zone to black.

    Args:
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.clear_zone, zone_id)
    return f"Zone {zone_id} cleared."


@mcp.tool()
async def get_zone_info(ctx: Context) -> str:
    """Show all known zone dimensions."""
    engine = _engine(ctx)
    zones = engine.zones
    if not zones:
        return "No zones discovered yet. Use discover_zone or api_enable first."
    lines = []
    for zid, (w, h) in sorted(zones.items()):
        lines.append(f"Zone {zid}: {w}x{h} pixels")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Draw Primitives (4)
# ---------------------------------------------------------------------------


@mcp.tool()
async def draw_pixel(
    ctx: Context,
    x: int,
    y: int,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    zone_id: int = 0,
) -> str:
    """Draw a single pixel on the ERAE surface.

    Args:
        x: X coordinate (0 = left). 7-bit (0-127).
        y: Y coordinate (0 = bottom). 7-bit (0-127).
        r: Red (0-127).
        g: Green (0-127).
        b: Blue (0-127).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_pixel, zone_id, x, y, r, g, b)
    return f"Pixel at ({x},{y}) = rgb({r},{g},{b})"


@mcp.tool()
async def draw_rectangle(
    ctx: Context,
    x: int,
    y: int,
    w: int,
    h: int,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    zone_id: int = 0,
) -> str:
    """Draw a filled rectangle on the ERAE surface.

    Args:
        x: X coordinate of bottom-left corner (0-127).
        y: Y coordinate of bottom-left corner (0-127).
        w: Width in pixels.
        h: Height in pixels.
        r: Red (0-127).
        g: Green (0-127).
        b: Blue (0-127).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, x, y, w, h, r, g, b)
    return f"Rectangle at ({x},{y}) {w}x{h} = rgb({r},{g},{b})"


@mcp.tool()
async def draw_image(
    ctx: Context,
    x: int,
    y: int,
    w: int,
    h: int,
    rgb_data: list[int],
    zone_id: int = 0,
) -> str:
    """Draw a full image/framebuffer on the ERAE surface.

    Uses bitize7 encoding internally. Much more efficient than individual pixels.

    Args:
        x: X coordinate of bottom-left corner.
        y: Y coordinate of bottom-left corner.
        w: Width in pixels.
        h: Height in pixels.
        rgb_data: Flat list of 7-bit RGB values [r0, g0, b0, r1, g1, b1, ...].
            Length must be w * h * 3.
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    expected = w * h * 3
    if len(rgb_data) != expected:
        raise ValueError(f"rgb_data length {len(rgb_data)} != expected {expected} (w={w} * h={h} * 3)")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_image, zone_id, x, y, w, h, bytes(rgb_data))
    return f"Image drawn at ({x},{y}) {w}x{h}"


@mcp.tool()
async def fill_zone(
    ctx: Context,
    r: int = 0,
    g: int = 0,
    b: int = 0,
    zone_id: int = 0,
) -> str:
    """Fill entire zone with a solid color.

    Args:
        r: Red (0-127).
        g: Green (0-127).
        b: Blue (0-127).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.fill_zone, zone_id, r, g, b)
    return f"Zone {zone_id} filled with rgb({r},{g},{b})"


# ---------------------------------------------------------------------------
# 5. Visual Patterns (6)
# ---------------------------------------------------------------------------


def _get_zone_dims(engine: EraeEngine, zone_id: int) -> tuple[int, int]:
    """Get zone dimensions, defaulting to 42x24."""
    zones = engine.zones
    if zone_id in zones:
        return zones[zone_id]
    return (42, 24)


@mcp.tool()
async def draw_gradient(
    ctx: Context,
    r1: int,
    g1: int,
    b1: int,
    r2: int,
    g2: int,
    b2: int,
    direction: str = "horizontal",
    zone_id: int = 0,
) -> str:
    """Draw a two-color gradient across the zone.

    Args:
        r1, g1, b1: Start color (7-bit RGB).
        r2, g2, b2: End color (7-bit RGB).
        direction: "horizontal" or "vertical".
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    w, h = _get_zone_dims(engine, zone_id)

    buf = bytearray(w * h * 3)
    for row in range(h):
        for col in range(w):
            if direction.startswith("h"):
                t = col / max(w - 1, 1)
            else:
                t = row / max(h - 1, 1)
            idx = (row * w + col) * 3
            buf[idx] = int(r1 + (r2 - r1) * t) & 0x7F
            buf[idx + 1] = int(g1 + (g2 - g1) * t) & 0x7F
            buf[idx + 2] = int(b1 + (b2 - b1) * t) & 0x7F

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_image, zone_id, 0, 0, w, h, bytes(buf))
    return f"Gradient ({direction}) drawn on zone {zone_id}"


@mcp.tool()
async def draw_checkerboard(
    ctx: Context,
    r1: int = 0,
    g1: int = 0,
    b1: int = 0,
    r2: int = 127,
    g2: int = 127,
    b2: int = 127,
    cell_size: int = 4,
    zone_id: int = 0,
) -> str:
    """Draw a checkerboard pattern.

    Args:
        r1, g1, b1: First color (default black).
        r2, g2, b2: Second color (default white).
        cell_size: Size of each checker square in pixels (default 4).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    w, h = _get_zone_dims(engine, zone_id)

    buf = bytearray(w * h * 3)
    for row in range(h):
        for col in range(w):
            checker = ((col // cell_size) + (row // cell_size)) % 2
            idx = (row * w + col) * 3
            if checker:
                buf[idx], buf[idx + 1], buf[idx + 2] = r2 & 0x7F, g2 & 0x7F, b2 & 0x7F
            else:
                buf[idx], buf[idx + 1], buf[idx + 2] = r1 & 0x7F, g1 & 0x7F, b1 & 0x7F

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_image, zone_id, 0, 0, w, h, bytes(buf))
    return f"Checkerboard (cell_size={cell_size}) drawn on zone {zone_id}"


@mcp.tool()
async def draw_stripe_pattern(
    ctx: Context,
    colors: list[list[int]],
    stripe_width: int = 3,
    direction: str = "vertical",
    zone_id: int = 0,
) -> str:
    """Draw repeating stripes from a list of colors.

    Args:
        colors: List of [r, g, b] colors (7-bit). E.g. [[127,0,0], [0,127,0], [0,0,127]].
        stripe_width: Width of each stripe in pixels (default 3).
        direction: "vertical" or "horizontal".
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    if not colors:
        raise ValueError("Must provide at least one color.")
    w, h = _get_zone_dims(engine, zone_id)
    n = len(colors)

    buf = bytearray(w * h * 3)
    for row in range(h):
        for col in range(w):
            if direction.startswith("v"):
                stripe_idx = (col // stripe_width) % n
            else:
                stripe_idx = (row // stripe_width) % n
            c = colors[stripe_idx]
            idx = (row * w + col) * 3
            buf[idx] = c[0] & 0x7F
            buf[idx + 1] = c[1] & 0x7F
            buf[idx + 2] = c[2] & 0x7F

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.draw_image, zone_id, 0, 0, w, h, bytes(buf))
    return f"Stripe pattern ({direction}, {n} colors) drawn on zone {zone_id}"


@mcp.tool()
async def draw_border(
    ctx: Context,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    thickness: int = 1,
    zone_id: int = 0,
) -> str:
    """Draw a rectangular border around the edge of the zone.

    Args:
        r, g, b: Border color (7-bit RGB).
        thickness: Border thickness in pixels (default 1).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    w, h = _get_zone_dims(engine, zone_id)
    loop = asyncio.get_event_loop()

    # Top and bottom edges
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, 0, 0, w, thickness, r, g, b)
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, 0, h - thickness, w, thickness, r, g, b)
    # Left and right edges
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, 0, 0, thickness, h, r, g, b)
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, w - thickness, 0, thickness, h, r, g, b)

    return f"Border (thickness={thickness}) drawn on zone {zone_id}"


@mcp.tool()
async def draw_crosshair(
    ctx: Context,
    x: int,
    y: int,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    size: int = 3,
    zone_id: int = 0,
) -> str:
    """Draw a crosshair marker at a position.

    Args:
        x: Center X coordinate (hardware coords, 0=left).
        y: Center Y coordinate (hardware coords, 0=bottom).
        r, g, b: Color (7-bit RGB).
        size: Half-length of crosshair arms (default 3).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()

    # Horizontal arm
    x_start = max(0, x - size)
    x_len = min(x + size + 1, 127) - x_start
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, x_start, y, x_len, 1, r, g, b)

    # Vertical arm
    y_start = max(0, y - size)
    y_len = min(y + size + 1, 127) - y_start
    await loop.run_in_executor(None, engine.draw_rectangle, zone_id, x, y_start, 1, y_len, r, g, b)

    return f"Crosshair at ({x},{y}) drawn on zone {zone_id}"


@mcp.tool()
async def draw_text(
    ctx: Context,
    text: str,
    x: int = 0,
    y: int = 0,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    zone_id: int = 0,
) -> str:
    """Render text on the ERAE surface using a built-in 3x5 pixel font.

    Supports A-Z, 0-9, and common punctuation. 1px spacing between characters.

    Args:
        text: Text to render (auto-uppercased).
        x: X offset from left edge (hardware coords).
        y: Y offset from bottom edge (hardware coords).
        r, g, b: Text color (7-bit RGB).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    w, h = _get_zone_dims(engine, zone_id)
    loop = asyncio.get_event_loop()

    text_w, text_h, pixels = render_text(text, r, g, b)

    for px, py in pixels:
        # render_text uses top-left origin; flip Y for hardware (bottom-left)
        hw_x = x + px
        hw_y = y + (text_h - 1 - py)
        if 0 <= hw_x < w and 0 <= hw_y < h:
            await loop.run_in_executor(None, engine.draw_pixel, zone_id, hw_x, hw_y, r, g, b)

    return f'Text "{text}" drawn at ({x},{y}) on zone {zone_id} ({len(pixels)} pixels)'


# ---------------------------------------------------------------------------
# 6. Touch Monitor tools (4)
# ---------------------------------------------------------------------------


@mcp.tool()
async def start_touch_monitor(ctx: Context) -> str:
    """Start logging fingerstream touch events. Clears previous log."""
    engine = _require_connection(ctx)
    engine.start_touch_monitor()
    return "Touch monitor started. Touch events are being logged."


@mcp.tool()
async def stop_touch_monitor(ctx: Context) -> str:
    """Stop logging fingerstream touch events."""
    engine = _require_connection(ctx)
    engine.stop_touch_monitor()
    return f"Touch monitor stopped. {engine.touch_log_count} events in log."


@mcp.tool()
async def get_touch_log(
    ctx: Context,
    count: int = 50,
    action_filter: str = "",
) -> str:
    """Get recent touch events from the monitor log.

    Args:
        count: Number of events to return (default 50, max 200).
        action_filter: Filter by action type: "down", "move", "up", "hover". Empty = all.
    """
    engine = _require_connection(ctx)
    count = min(count, 200)
    events = engine.get_touch_log(count, action_filter)

    if not events:
        return "No touch events recorded." + (f" (filter: {action_filter})" if action_filter else "")

    lines = [f"Touch events ({len(events)}" + (f", filter={action_filter}" if action_filter else "") + "):"]
    for e in events:
        lines.append(
            f"  {e['action']:5s} zone={e['zone_id']} "
            f"x={e['x']:.3f} y={e['y']:.3f} z={e['z']:.4f} "
            f"finger={e['finger_id']}"
        )
    return "\n".join(lines)


@mcp.tool()
async def get_active_touches(ctx: Context) -> str:
    """Get currently held fingers with positions and pressure."""
    engine = _require_connection(ctx)
    touches = engine.get_active_touches()

    if not touches:
        return "No active touches."

    lines = [f"Active touches ({len(touches)}):"]
    for t in touches:
        lines.append(
            f"  finger={t['finger_id']} zone={t['zone_id']} "
            f"x={t['x']:.3f} y={t['y']:.3f} z={t['z']:.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Utility tools (4)
# ---------------------------------------------------------------------------


@mcp.tool()
async def highlight_touch(
    ctx: Context,
    timeout: float = 10.0,
    r: int = 127,
    g: int = 127,
    b: int = 127,
    zone_id: int = 0,
) -> str:
    """Wait for a touch on the surface and draw a bright pixel at that location.

    Args:
        timeout: Seconds to wait for a touch (default 10).
        r, g, b: Highlight color (7-bit RGB).
        zone_id: Zone number (default 0).
    """
    engine = _require_api(ctx)
    loop = asyncio.get_event_loop()

    # Enable monitoring temporarily
    was_monitoring = engine.is_monitoring
    if not was_monitoring:
        engine.start_touch_monitor()

    start = asyncio.get_event_loop().time()
    initial_count = engine.touch_log_count

    while asyncio.get_event_loop().time() - start < timeout:
        await asyncio.sleep(0.05)
        if engine.touch_log_count > initial_count:
            events = engine.get_touch_log(1)
            if events:
                e = events[-1]
                # Convert float coords to pixel coords
                w, h = _get_zone_dims(engine, zone_id)
                px = int(e["x"] * (w - 1))
                py = int(e["y"] * (h - 1))
                px = max(0, min(px, w - 1))
                py = max(0, min(py, h - 1))
                await loop.run_in_executor(None, engine.draw_pixel, zone_id, px, py, r, g, b)

                if not was_monitoring:
                    engine.stop_touch_monitor()
                return f"Touch at ({px},{py}), z={e['z']:.4f} — pixel drawn"

    if not was_monitoring:
        engine.stop_touch_monitor()
    return f"No touch detected within {timeout}s."


@mcp.tool()
async def color_from_name_tool(ctx: Context, name: str) -> str:
    """Convert a color name to 7-bit RGB values.

    Supported names: black, white, red, green, blue, yellow, cyan, magenta,
    orange, purple, pink, lime, teal, gray/grey, dim_white.

    Args:
        name: Color name (case-insensitive).
    """
    result = color_from_name(name)
    if result:
        r, g, b = result
        return f"{name} = rgb({r}, {g}, {b})"
    available = ", ".join(sorted(COLOR_MAP.keys()))
    return f"Unknown color '{name}'. Available: {available}"


@mcp.tool()
async def rgb_8bit_to_7bit_tool(ctx: Context, r: int, g: int, b: int) -> str:
    """Convert standard 8-bit (0-255) RGB to ERAE 7-bit (0-127) RGB.

    Args:
        r: Red (0-255).
        g: Green (0-255).
        b: Blue (0-255).
    """
    r7, g7, b7 = rgb_8bit_to_7bit(r, g, b)
    return f"8-bit ({r},{g},{b}) → 7-bit ({r7},{g7},{b7})"


@mcp.tool()
async def send_raw_sysex(ctx: Context, data: list[int]) -> str:
    """Send raw SysEx bytes directly. Auto-frames with F0/F7 if needed.

    For power users who need to send arbitrary MIDI messages.

    Args:
        data: Raw MIDI bytes, e.g. [0xF0, 0x00, 0x21, 0x50, ...., 0xF7].
    """
    engine = _require_connection(ctx)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, engine.send_raw_sysex, data)
    return f"Sent {len(data)} bytes of SysEx."


# ---------------------------------------------------------------------------
# 8. Status (1)
# ---------------------------------------------------------------------------


@mcp.tool()
async def query_status(ctx: Context) -> str:
    """Show full ERAE MCP server status: connection, API, zones, touch monitor."""
    engine = _engine(ctx)
    config = _config(ctx)

    lines = ["ERAE MCP Status", "=" * 40]

    # Connection
    if engine.connected:
        info = engine.port_info
        lines.append(f"Connected: YES")
        lines.append(f"  Output: {info['output']}")
        lines.append(f"  Input:  {info['input']}")
    else:
        lines.append("Connected: NO")

    # API
    lines.append(f"API Active: {'YES' if engine.api_active else 'NO'}")
    lines.append(f"API Prefix: {config.api_prefix}")

    # Zones
    zones = engine.zones
    if zones:
        lines.append("Zones:")
        for zid, (w, h) in sorted(zones.items()):
            lines.append(f"  Zone {zid}: {w}x{h}")
    else:
        lines.append("Zones: (none discovered)")

    # Touch
    lines.append(f"Touch Monitor: {'ACTIVE' if engine.is_monitoring else 'inactive'}")
    lines.append(f"Touch Log: {engine.touch_log_count} events")
    active = engine.get_active_touches()
    lines.append(f"Active Touches: {len(active)}")

    # Config
    lines.append(f"\nConfig:")
    lines.append(f"  Auto-connect: {config.auto_connect}")
    lines.append(f"  Default zone: {config.default_zone}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

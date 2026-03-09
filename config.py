"""Configuration for ERAE MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class EraeConfig:
    """Configuration loaded from environment / .env file."""

    output_port: str = ""
    input_port: str = ""
    api_prefix: list[int] | None = None
    default_zone: int = 0
    auto_connect: bool = False

    def __post_init__(self) -> None:
        if self.api_prefix is None:
            self.api_prefix = [0x01, 0x02, 0x03]

    @classmethod
    def from_env(cls, env_path: str | None = None) -> EraeConfig:
        load_dotenv(env_path)
        prefix_str = os.getenv("ERAE_API_PREFIX", "01 02 03")
        prefix = [int(b, 16) for b in prefix_str.split()]
        return cls(
            output_port=os.getenv("ERAE_OUTPUT_PORT", ""),
            input_port=os.getenv("ERAE_INPUT_PORT", ""),
            api_prefix=prefix,
            default_zone=int(os.getenv("ERAE_DEFAULT_ZONE", "0")),
            auto_connect=os.getenv("ERAE_AUTO_CONNECT", "false").lower()
            in ("true", "1", "yes"),
        )

"""Application configuration for HoopsLab API using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_CORS_ORIGINS: List[str] = [
    "https://hoopslab.taajcheema.com",
    "http://localhost:5174",
    "http://localhost:5173",
    "http://localhost:8001",
    "http://localhost:7860",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8001",
    "http://127.0.0.1:7860",
]

DEFAULT_CORS_ORIGIN_REGEX = (
    r"^https://([a-zA-Z0-9-]+\.)?vercel\.app$|^https://[a-zA-Z0-9-]+\.hf\.space$"
)


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    hoopslab_root: str = ""
    cors_origins: str = ""
    serve_ui: bool = False
    private_access_token: str = ""

    current_season: int = 2027
    live_poll_ttl_seconds: float = 20.0
    espn_timeout_seconds: float = 6.0
    live_offline_mode: bool = False

    default_sim_count: int = 10000
    max_sim_count: int = 50000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def effective_root(self) -> Path:
        """Resolve HoopsLab repository root directory."""
        if self.hoopslab_root:
            return Path(self.hoopslab_root).expanduser().resolve()
        return Path(__file__).resolve().parents[2]

    @property
    def effective_cors_origins(self) -> List[str]:
        """Return deduplicated list of allowed CORS origins."""
        origins = list(DEFAULT_CORS_ORIGINS)
        if self.cors_origins:
            for item in self.cors_origins.split(","):
                cleaned = item.strip().rstrip("/")
                if cleaned and cleaned not in origins:
                    origins.append(cleaned)
        return origins


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class AppConfig:
    DATABASE_URL: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./warehouse.db"))
    REDIS_URL: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    JWT_SECRET_KEY: str = field(default_factory=lambda: os.getenv("JWT_SECRET_KEY", ""))
    CORS_ALLOW_ORIGINS: List[str] = field(
        default_factory=lambda: os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:8501").split(",")
    )
    RATE_LIMIT_REQUESTS: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_REQUESTS", "100")))
    RATE_LIMIT_WINDOW: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_WINDOW", "60")))
    MAX_REQUEST_SIZE: int = field(default_factory=lambda: int(os.getenv("MAX_REQUEST_SIZE", "10485760")))
    ENVIRONMENT: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    LOG_LEVEL: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "info"))


config = AppConfig()

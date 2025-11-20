# src/config.py
import os
from pathlib import Path
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml
from typing import Literal

ENV = os.getenv("ENV", "base_4h").lower()

# === Pydantic модели ===
class DataConfig(BaseModel):
    start: str
    end: str
    interval: str = "4h"
    ticker: str = "BTC-USD"

class ModelConfig(BaseModel):
    window_size: int = Field(..., ge=10, le=500)
    horizon: int = Field(..., ge=1, le=60)
    threshold: float = Field(..., gt=0, lt=1)
    prob_threshold: float = Field(..., gt=0, lt=1)
    convs: list[int]

class PathsConfig(BaseModel):
    model: str
    logs: str

class SecretsConfig(BaseModel):
    fred_api_key: SecretStr
    telegram_token: SecretStr
    telegram_chat_id: str

class AppConfig(BaseSettings):
    data: DataConfig
    model: ModelConfig
    paths: PathsConfig
    secrets: SecretsConfig

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

# === Загрузка YAML + .env ===
CONFIG_DIR = Path(__file__).parent.parent / "config"
CONFIG_FILE = CONFIG_DIR / f"{ENV}.yaml"

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"Конфиг не найден: {CONFIG_FILE}")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    raw = yaml.safe_load(f)

# Замена ${VAR} на os.getenv
for key in raw.get("secrets", {}):
    val = raw["secrets"][key]
    if isinstance(val, str) and val.startswith("${") and val.endswith("}"):
        env_var = val[2:-1]
        raw["secrets"][key] = os.getenv(env_var, "")

cfg = AppConfig(**raw)
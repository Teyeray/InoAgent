from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    deepseek_api_key: str = ""
    inolab_url: str = "http://127.0.0.1:8000"
    inoagent_model: str = "deepseek-flash"
    runs_root: Path = Path(".inoagent_runs")

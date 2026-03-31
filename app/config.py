from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    ocr_lang: str = "en"
    max_upload_mb: int = 8
    mask_padding: int = 8
    contour_min_area_ratio: float = 0.2


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

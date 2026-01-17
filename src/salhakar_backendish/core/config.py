"""Application configuration using pydantic-settings."""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.
    
    All secrets MUST be set via environment variables or .env file.
    Never commit real secrets to version control.
    """

    # Database
    database_url: str

    # JWT Settings
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # Twilio Settings (optional - for SMS verification)
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_verify_service_sid: str = ""

    # AI/LLM Settings
    groq_api_key: str = ""  # Optional - only needed if using Groq models
    openai_api_key: str = ""  # OpenAI API key for GPT-4.1 models
    gemini_api_key: str = ""
    llm_agent_base_url: str = ""
    llm_agent_api_key: str = ""

    # Elasticsearch - Central Acts, Supreme Court, Law Mappings
    elasticsearch_url: str
    elasticsearch_user: str = "elastic"
    elasticsearch_password: str
    elasticsearch_api_key: str = ""

    # Elasticsearch - High Court Judgments (separate cluster)
    judgments_elasticsearch_url: str
    judgments_elasticsearch_user: str = "elastic"
    judgments_elasticsearch_password: str
    judgments_elasticsearch_api_key: str = ""

    # S3/Storage URLs
    s3_pdf_base_url: str = "https://indian-high-court-judgments.s3.amazonaws.com/data/pdf"
    supreme_court_pdf_base_url: str = "https://salhakar.blr1.digitaloceanspaces.com/supreme_court"

    # App Settings
    app_name: str = "Legal Platform API"
    debug: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()

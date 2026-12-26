from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "AutoLab"
    DEBUG: bool = True
    CORS_ORIGINS: str = "http://localhost:5173"
    
    DATABASE_URL: str
    
    REDIS_URL: str
    
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    RAZORPAY_KEY_ID:       str = ""
    RAZORPAY_KEY_SECRET:   str = ""
    RAZORPAY_WEBHOOK_SECRET: str = ""
    PRO_PLAN_AMOUNT:       int = 49900
    FREE_PLAN_MODEL_LIMIT: int = 3

    OPENAI_API_KEY:    str = ""
    OPENAI_API_BASE:   str = ""
    LLM_MODEL_NAME:    str = ""

    # Supabase Storage (Free Tier)
    SUPABASE_URL: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    SUPABASE_DATASETS_BUCKET: str = "datasets"
    SUPABASE_MODELS_BUCKET: str = "models"

    MODEL_S3_BUCKET: str = ""
    MODEL_S3_ENDPOINT_URL: str = ""
    MODEL_S3_REGION: str = "us-east-1"
    MODEL_S3_ACCESS_KEY_ID: str = ""
    MODEL_S3_SECRET_ACCESS_KEY: str = ""

    # Rate Limiting
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_MAX_REQUESTS: int = 60

    
    class Config:
        env_file = ".env"

settings = Settings()

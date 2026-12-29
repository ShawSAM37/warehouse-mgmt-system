import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("JWT_SECRET_KEY", "test-only-jwt-secret-key-not-for-production")
os.environ.setdefault("ENVIRONMENT", "test")

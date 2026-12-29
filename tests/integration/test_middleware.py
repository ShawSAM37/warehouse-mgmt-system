"""Offline tests for JWT auth, RBAC, security middleware, and ML services."""
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from wms.auth.authentication import User, auth_service
from wms.auth.authorization import AuthorizationService, Permission
from wms.auth.middleware import RateLimitingMiddleware, SecurityHeadersMiddleware
from wms.models.Anomaly import AnomalyDetectionService
from wms.models.forecasting import ForecastingConfig, ForecastingService
from wms.shared.enums import UserRole


class TestAuthenticationAndRBAC:
    def test_password_hash_and_verify(self):
        hashed = auth_service.get_password_hash("StrongPass1!")
        assert hashed != "StrongPass1!"
        assert auth_service.verify_password("StrongPass1!", hashed) is True
        assert auth_service.verify_password("WrongPass1!", hashed) is False

    def test_jwt_create_and_verify_roundtrip(self):
        token = auth_service.create_access_token({"sub": "alice", "roles": [UserRole.MANAGER.value]})
        payload = auth_service.verify_token(token)
        assert payload.username == "alice"
        assert UserRole.MANAGER.value in [r.value if hasattr(r, "value") else r for r in payload.roles]

    def test_jwt_expired_token_rejected(self):
        token = auth_service.create_access_token(
            {"sub": "alice", "roles": [UserRole.VIEWER.value]},
            expires_delta=timedelta(seconds=-5),
        )
        with pytest.raises(Exception):
            auth_service.verify_token(token)

    def test_rbac_role_permissions(self):
        authz = AuthorizationService()

        admin = User(username="admin", email="admin@example.com", hashed_password="x", roles=[UserRole.ADMIN.value], is_active=True)
        viewer = User(username="viewer", email="viewer@example.com", hashed_password="x", roles=[UserRole.VIEWER.value], is_active=True)
        inactive = User(username="ghost", email="ghost@example.com", hashed_password="x", roles=[UserRole.ADMIN.value], is_active=False)

        assert authz.has_permission(admin, Permission.USER_DELETE) is True
        assert authz.has_permission(viewer, Permission.INVENTORY_READ) is True
        assert authz.has_permission(viewer, Permission.INVENTORY_DELETE) is False
        assert authz.has_permission(inactive, Permission.INVENTORY_READ) is False


class TestSecurityMiddlewareOffline:
    def test_security_headers_and_rate_limiting(self):
        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)
        test_app.add_middleware(RateLimitingMiddleware)

        @test_app.get("/health")
        def health():
            return {"status": "ok"}

        @test_app.get("/ping")
        def ping():
            return {"pong": True}

        with TestClient(test_app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert "Content-Security-Policy" in resp.headers

            ping_resp = client.get("/ping")
            assert ping_resp.status_code == 200
            assert "X-RateLimit-Limit" in ping_resp.headers


class TestMLServicesOffline:
    def test_isolation_forest_detects_injected_spike(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range(end=datetime(2025, 6, 1), periods=60, freq="D")
        values = rng.normal(loc=50.0, scale=3.0, size=60)
        values[-1] = 250.0
        df = pd.DataFrame({
            "date": dates,
            "product_code": "PROD-001",
            "quantity": values,
            "transaction_count": 5,
            "batch_count": 2,
        })

        svc = AnomalyDetectionService()
        scores = svc.isolation_forest_detection(df)
        assert len(scores) == len(df)
        assert float(scores[-1]) == pytest.approx(float(np.max(scores)))
        assert float(scores[-1]) > 0.8

    def test_forecasting_service_linear_and_rf_available(self):
        svc = ForecastingService("PROD-001")
        assert svc.product_code == "PROD-001"
        assert ForecastingConfig.AVAILABLE_MODELS["linear"] is True
        assert ForecastingConfig.AVAILABLE_MODELS["random_forest"] is True

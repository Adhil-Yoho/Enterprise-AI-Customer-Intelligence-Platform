from fastapi.testclient import TestClient
import src.api.main as api_module
from src.api.auth import get_current_user


client = TestClient(api_module.app)

api_module.app.dependency_overrides[get_current_user] = (
    lambda: {
        "username": "test-admin",
        "role": "admin",
    }
)

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_empty_message_returns_422():
    response = client.post(
        "/api/v1/conversations",
        json={
            "message": "",
            "max_steps": 15,
        },
    )

    assert response.status_code == 422


def test_invalid_max_steps_returns_422():
    response = client.post(
        "/api/v1/conversations",
        json={
            "message": "Hello",
            "max_steps": 0,
        },
    )

    assert response.status_code == 422


def test_conversation_endpoint_uses_runner(monkeypatch):
    expected = {
        "status": "COMPLETED",
        "conversation_id": "00000000-0000-0000-0000-000000000001",
        "answer": "Test response",
    }

    def fake_run_conversation(
        user_query,
        conversation_id=None,
        max_steps=15,
    ):
        return expected

    monkeypatch.setattr(
        api_module,
        "run_conversation",
        fake_run_conversation,
    )

    response = client.post(
        "/api/v1/conversations",
        json={"message": "Hello"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "COMPLETED"
    assert response.json()["answer"] == "Test response"


def test_pending_approvals_endpoint(monkeypatch):
    class FakeApprovalManager:
        def list_pending(self, conversation_id=None):
            return []

    monkeypatch.setattr(
        api_module,
        "ApprovalManager",
        FakeApprovalManager,
    )

    response = client.get("/api/v1/approvals/pending")

    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert response.json()["approvals"] == []

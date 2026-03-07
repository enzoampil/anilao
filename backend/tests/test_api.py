"""Tests for the FastAPI application endpoints."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestAPIRoutes:
    """Test API endpoints."""

    def test_index_page(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "Anilao Reef Monitor" in response.text
        assert "Megalodon" in response.text or "CLIP" in response.text

    def test_list_jobs_empty(self, client):
        response = client.get("/api/jobs")
        assert response.status_code == 200
        data = response.json()
        assert "jobs" in data
        assert isinstance(data["jobs"], list)

    def test_get_nonexistent_job(self, client):
        response = client.get("/api/jobs/nonexistent")
        assert response.status_code == 404

    def test_upload_invalid_file_type(self, client):
        from io import BytesIO
        response = client.post(
            "/api/upload",
            files={"file": ("test.txt", BytesIO(b"not a video"), "text/plain")},
        )
        assert response.status_code == 400
        assert "Invalid file type" in response.json()["detail"]

    def test_get_results_nonexistent_job(self, client):
        response = client.get("/api/jobs/fake123/results")
        assert response.status_code == 404

    def test_get_video_nonexistent_job(self, client):
        response = client.get("/api/jobs/fake123/video")
        assert response.status_code == 404

    def test_get_csv_nonexistent_job(self, client):
        response = client.get("/api/jobs/fake123/csv")
        assert response.status_code == 404

    def test_process_local_missing_path(self, client):
        response = client.post("/api/process-local", json={})
        assert response.status_code == 400

    def test_process_local_nonexistent_file(self, client):
        response = client.post(
            "/api/process-local", json={"path": "/nonexistent/file.mp4"}
        )
        assert response.status_code == 404

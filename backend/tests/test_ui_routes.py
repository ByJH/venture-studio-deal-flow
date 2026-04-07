"""Tests for the UI/HTMX routes.

Verifies that the dashboard, partials, and static assets render correctly.
Requires docker-compose db running and Lane A templates to exist.
"""

import pytest


class TestDashboard:
    def test_dashboard_renders_html(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_deals_partial_renders(self, client):
        response = client.get("/ui/deals")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_search_partial_requires_query(self, client):
        response = client.get("/ui/search")
        assert response.status_code == 422

    def test_search_partial_renders(self, client):
        response = client.get("/ui/search", params={"q": "test"})
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_ingest_partial_renders(self, client):
        response = client.post(
            "/ui/ingest",
            data={"raw_text": "TestCo is a seed-stage logistics startup."},
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_static_css_served(self, client):
        response = client.get("/static/css/app.css")
        assert response.status_code == 200


class TestUISecurityChecks:
    def test_ingest_partial_empty_form_returns_html_error(self, client):
        """Empty form should return 422 with an HTML error div, not a JSON body."""
        response = client.post("/ui/ingest", data={})
        assert response.status_code == 422
        assert "text/html" in response.headers["content-type"]
        assert "Error:" in response.text

    def test_search_partial_blank_query_returns_422(self, client):
        response = client.get("/ui/search", params={"q": "   "})
        assert response.status_code in [400, 422]

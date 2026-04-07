"""Integration tests for CSV export and vertical/status filtering.

Requires docker-compose db to be running.
"""

import csv
import io

import pytest


class TestExportCSV:
    def test_export_returns_csv_with_expected_headers(self, client):
        """GET /deals/export.csv should return text/csv with the right columns."""
        response = client.get("/deals/export.csv")
        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]
        assert "content-disposition" in response.headers
        assert "deals_export" in response.headers["content-disposition"]

        reader = csv.reader(io.StringIO(response.text))
        headers = next(reader)
        expected = [
            "company_name",
            "sector",
            "vertical",
            "status",
            "stage",
            "summary",
            "source",
            "created_at",
        ]
        assert headers == expected

    def test_export_contains_ingested_deal(self, client):
        """A deal ingested before export should appear in the CSV body."""
        client.post(
            "/ingest",
            json={"raw_text": "ExportTestCo is a seed-stage SaaS platform."},
        )
        response = client.get("/deals/export.csv")
        assert response.status_code == 200
        assert "ExportTestCo" in response.text

    def test_export_with_vertical_filter(self, client):
        """Filtered export should only include deals matching the vertical."""
        # Ingest a deal that should map to 'finance' vertical (fintech keywords).
        client.post(
            "/ingest",
            json={"raw_text": "FinTestCo is a fintech payments company."},
        )
        response = client.get("/deals/export.csv", params={"vertical": "finance"})
        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]
        # The filename should reflect the filter.
        assert "finance" in response.headers["content-disposition"]


class TestVerticalFilter:
    def test_list_deals_with_vertical_filter(self, client):
        """GET /deals?vertical=finance should filter results."""
        client.post(
            "/ingest",
            json={"raw_text": "VertFilterCo is a fintech startup."},
        )
        response = client.get("/deals", params={"vertical": "finance"})
        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert "meta" in data
        assert data["meta"]["vertical"] == "finance"
        # All returned deals should have vertical=finance.
        for deal in data["data"]["deals"]:
            assert deal["vertical"] == "finance"

    def test_list_deals_with_invalid_vertical_returns_422(self, client):
        """An unrecognized vertical should fail fast with validation error."""
        response = client.get("/deals", params={"vertical": "nonexistent"})
        assert response.status_code == 422
        assert "Invalid vertical" in response.json()["detail"]

    def test_search_with_vertical_filter(self, client):
        """POST /search with vertical filter should restrict results."""
        client.post(
            "/ingest",
            json={"raw_text": "SearchVertCo provides real estate analytics."},
        )
        response = client.post(
            "/search",
            json={
                "query": "real estate analytics",
                "limit": 10,
                "vertical": "real_estate",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["meta"]["vertical"] == "real_estate"


class TestStatusFilter:
    def test_list_deals_with_status_filter(self, client):
        """All ingested deals start as 'new', so status=new should return them."""
        client.post(
            "/ingest",
            json={"raw_text": "StatusFilterCo is a B2B SaaS startup."},
        )
        response = client.get("/deals", params={"status": "new"})
        assert response.status_code == 200
        data = response.json()
        assert data["meta"]["status"] == "new"
        assert data["meta"]["total"] >= 1
        for deal in data["data"]["deals"]:
            assert deal["status"] == "new"

    def test_list_deals_status_passed_may_be_empty(self, client):
        """No deals have been moved to 'passed', so this should be empty or zero."""
        response = client.get("/deals", params={"status": "passed"})
        assert response.status_code == 200
        data = response.json()
        # Valid filter, just no matching deals.
        assert data["meta"]["status"] == "passed"

    def test_list_deals_with_invalid_status_returns_422(self, client):
        """An unrecognized status should fail fast with validation error."""
        response = client.get("/deals", params={"status": "archived"})
        assert response.status_code == 422
        assert "Invalid status" in response.json()["detail"]


class TestSearchRanking:
    def test_similar_deals_rank_differently(self, client):
        """Two related but distinct deals should produce different similarity scores."""
        client.post(
            "/ingest",
            json={"raw_text": "AlphaPayments builds payment processing for restaurants."},
        )
        client.post(
            "/ingest",
            json={"raw_text": "BetaLogistics provides last-mile delivery for groceries."},
        )
        response = client.post(
            "/search",
            json={"query": "payment processing for food service", "limit": 10},
        )
        assert response.status_code == 200
        results = response.json()["data"]["results"]
        if len(results) >= 2:
            scores = [r["similarity_score"] for r in results]
            # Scores should be sorted descending (most relevant first).
            assert scores == sorted(scores, reverse=True)
            # At least some score differentiation with mock embeddings.
            assert scores[0] != scores[-1], "Expected score differentiation between results"

    def test_search_with_invalid_vertical_returns_422(self, client):
        response = client.post(
            "/search",
            json={"query": "payments", "limit": 10, "vertical": "unknown"},
        )
        assert response.status_code == 422
        assert "Invalid vertical" in response.json()["detail"]


class TestDuplicateDetection:
    def test_exact_duplicate_text_triggers_warning(self, client):
        """Ingesting the exact same text twice should produce a duplicate_warning."""
        text = "DupDetectCo is a climate tech startup reducing carbon emissions."
        client.post("/ingest", json={"raw_text": text})
        response = client.post("/ingest", json={"raw_text": text})
        assert response.status_code == 201
        data = response.json()
        meta = data["meta"]
        # Same text produces the same embedding, so similarity = 1.0 and should trigger.
        assert meta.get("duplicate_warning") is not None
        assert "duplicate" in meta["duplicate_warning"].lower() or "similarity" in meta["duplicate_warning"].lower()

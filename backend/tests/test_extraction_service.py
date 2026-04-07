import unittest

from app.schemas.extraction import RelevanceTag
from app.services.extraction import DealExtractionService, ExtractionInputError


class StubLLMClient:
    async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
        return {
            "company_name": "NexusPay",
            "sector": "Financial Infrastructure",
            "stage": "Seed",
            "key_metrics": {
                "arr_usd": 900000.0,
                "mrr_usd": 75000.0,
                "growth_rate_percent": 18.5,
                "customer_count": 140,
                "burn_rate_usd": 55000.0,
                "fundraising_target_usd": 2500000.0,
                "other_metrics": {"gross_margin": "82%"},
            },
            "founder_info": {
                "founder_names": ["Alex Kim", "Rhea Patel"],
                "team_size": 12,
                "notable_background": ["Ex-Stripe", "Ex-Plaid"],
            },
            "relevance_tags": [RelevanceTag.fintech.value],
            "summary": "B2B payments API with strong early traction.",
            "confidence": 0.88,
            "notes": None,
        }


class StubMixedTagTypesLLMClient:
    async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
        return {
            "company_name": "SignalPay",
            "sector": "",
            "stage": "Seed",
            "key_metrics": {
                "arr_usd": None,
                "mrr_usd": None,
                "growth_rate_percent": None,
                "customer_count": None,
                "burn_rate_usd": None,
                "fundraising_target_usd": None,
                "other_metrics": {},
            },
            "founder_info": {
                "founder_names": [],
                "team_size": None,
                "notable_background": [],
            },
            "relevance_tags": ["fintech", "invalid_tag", RelevanceTag.ai_tools],
            "summary": "SignalPay automates card issuing APIs.",
            "confidence": 0.8,
            "notes": None,
        }


class DealExtractionServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_extract_returns_validated_schema(self) -> None:
        service = DealExtractionService(llm_client=StubLLMClient())
        result = await service.extract(raw_text="NexusPay is raising a seed round.")

        self.assertEqual(result.company_name, "NexusPay")
        self.assertIsNone(result.company_url)
        self.assertEqual(result.stage, "Seed")
        self.assertIn(RelevanceTag.fintech, result.relevance_tags)
        self.assertEqual(result.key_metrics.customer_count, 140)

    async def test_extract_requires_input(self) -> None:
        service = DealExtractionService(llm_client=StubLLMClient())

        with self.assertRaises(ExtractionInputError):
            await service.extract(raw_text="   ")

    async def test_extract_normalizes_mixed_relevance_tag_types(self) -> None:
        service = DealExtractionService(llm_client=StubMixedTagTypesLLMClient())
        result = await service.extract(raw_text="SignalPay is a fintech startup.")

        self.assertEqual(result.relevance_tags, [RelevanceTag.fintech, RelevanceTag.ai_tools])


    async def test_extract_handles_empty_relevance_tags(self) -> None:
        """When the LLM returns no tags, fallback inference should kick in."""

        class EmptyTagsClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "BlankTagsCo",
                    "sector": "",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": [],
                    "summary": "A payments startup with no tags returned.",
                    "confidence": 0.5,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=EmptyTagsClient())
        result = await service.extract(raw_text="BlankTagsCo is a payments startup.")
        # Empty LLM tags should trigger _infer_relevance_tags from text.
        self.assertTrue(len(result.relevance_tags) >= 1)
        self.assertIn(RelevanceTag.fintech, result.relevance_tags)

    async def test_extract_handles_all_invalid_tags(self) -> None:
        """When every tag from the LLM is invalid, fallback inference should kick in."""

        class AllInvalidTagsClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "BadTagsCo",
                    "sector": "",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["not_a_real_tag", "also_fake"],
                    "summary": "An insurance platform.",
                    "confidence": 0.6,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=AllInvalidTagsClient())
        result = await service.extract(raw_text="BadTagsCo is an insurance underwriting platform.")
        # All invalid tags are discarded, fallback infers from "insurance" and "underwriting".
        self.assertTrue(len(result.relevance_tags) >= 1)
        self.assertIn(RelevanceTag.insuretech, result.relevance_tags)

    async def test_extract_handles_tags_as_single_string(self) -> None:
        """Some LLMs return a single string instead of a list for tags."""

        class SingleStringTagClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "SingleTagCo",
                    "sector": "Climate Tech",
                    "stage": "Series A",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": "climate_tech",
                    "summary": "A climate tech company.",
                    "confidence": 0.7,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=SingleStringTagClient())
        result = await service.extract(raw_text="SingleTagCo is a climate tech company.")
        self.assertIn(RelevanceTag.climate_tech, result.relevance_tags)

    async def test_extract_infers_company_url_from_homepage_source(self) -> None:
        class NoCompanyUrlClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "OrbitAI",
                    "company_url": None,
                    "sector": "AI Tools",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["ai_tools"],
                    "summary": "Automation platform.",
                    "confidence": 0.7,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=NoCompanyUrlClient())

        async def _no_fetch(_: str) -> str:
            return ""

        service._fetch_url_text = _no_fetch  # type: ignore[method-assign]
        result = await service.extract(
            raw_text="OrbitAI builds internal workflow automation.",
            source_url="https://orbitai.com/",
        )
        self.assertEqual(str(result.company_url), "https://orbitai.com/")

    async def test_extract_does_not_infer_company_url_for_article_source(self) -> None:
        class NoCompanyUrlClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "OrbitAI",
                    "company_url": None,
                    "sector": "AI Tools",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["ai_tools"],
                    "summary": "Automation platform.",
                    "confidence": 0.7,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=NoCompanyUrlClient())

        async def _no_fetch(_: str) -> str:
            return ""

        service._fetch_url_text = _no_fetch  # type: ignore[method-assign]
        result = await service.extract(
            raw_text="OrbitAI builds internal workflow automation.",
            source_url="https://techcrunch.com/2026/04/06/orbit-ai-raises-seed",
        )
        self.assertIsNone(result.company_url)

    async def test_extract_does_not_infer_company_url_for_blog_path(self) -> None:
        class NoCompanyUrlClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "OrbitAI",
                    "company_url": None,
                    "sector": "AI Tools",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["ai_tools"],
                    "summary": "Automation platform.",
                    "confidence": 0.7,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=NoCompanyUrlClient())

        async def _no_fetch(_: str) -> str:
            return ""

        service._fetch_url_text = _no_fetch  # type: ignore[method-assign]
        result = await service.extract(
            raw_text="OrbitAI builds internal workflow automation.",
            source_url="https://orbitai.com/blog/product-update-2026",
        )
        self.assertIsNone(result.company_url)

    async def test_extract_normalizes_not_specified_stage_to_none(self) -> None:
        class UnknownStageClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "StageCo",
                    "company_url": None,
                    "sector": "General",
                    "stage": "Not specified",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["other"],
                    "summary": "General startup profile.",
                    "confidence": 0.5,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=UnknownStageClient())
        result = await service.extract(raw_text="StageCo builds software tools.")
        self.assertIsNone(result.stage)

    async def test_extract_keeps_stage_none_when_no_stage_signal(self) -> None:
        class EmptyStageClient:
            async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "company_name": "NoStageCo",
                    "company_url": None,
                    "sector": "General",
                    "stage": "",
                    "key_metrics": {},
                    "founder_info": {},
                    "relevance_tags": ["other"],
                    "summary": "General startup profile.",
                    "confidence": 0.5,
                    "notes": None,
                }

        service = DealExtractionService(llm_client=EmptyStageClient())
        result = await service.extract(raw_text="NoStageCo builds software tools.")
        self.assertIsNone(result.stage)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Protocol
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from pydantic import ValidationError

from app.config import settings
from app.schemas.extraction import DealExtraction, RelevanceTag

EXTRACTION_SYSTEM_PROMPT = """
You extract venture deal data from raw source text.
Return exactly one JSON object. Do not include markdown.
Output keys must match this shape:
{
  "company_name": string | null,
  "company_url": string | null,
  "sector": string | null,
  "stage": string | null,
  "key_metrics": {
    "arr_usd": number | null,
    "mrr_usd": number | null,
    "growth_rate_percent": number | null,
    "customer_count": integer | null,
    "burn_rate_usd": number | null,
    "fundraising_target_usd": number | null,
    "other_metrics": { "<metric_name>": "<metric_value_as_string>" }
  },
  "founder_info": {
    "founder_names": [string],
    "team_size": integer | null,
    "notable_background": [string]
  },
  "relevance_tags": [
    "real_estate_tech",
    "fintech",
    "hospitality_tech",
    "proptech",
    "insuretech",
    "marketplace",
    "b2b_saas",
    "ai_tools",
    "climate_tech",
    "other"
  ],
  "summary": string,
  "confidence": number,
  "notes": string | null
}
Rules:
- If a field is unknown, use null, empty string, empty list, or empty object.
- Do not invent metrics, founders, or fundraising claims.
- confidence must be between 0.0 and 1.0.
- summary should be 2 to 4 sentences and business-readable.
""".strip()

EXTRACTION_USER_PROMPT_TEMPLATE = """
Extract structured venture deal data from the source text below.
Keep output deterministic and schema-compliant.

SOURCE:
{source_text}
""".strip()


class ExtractionInputError(ValueError):
    """Raised when extraction input is missing or invalid."""


class LLMClient(Protocol):
    async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
        """Return one JSON-compatible dictionary."""


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            clean = data.strip()
            if clean:
                self._parts.append(clean)

    def text(self) -> str:
        return " ".join(self._parts)


@dataclass(slots=True)
class HttpChatCompletionsClient:
    api_key: str
    api_base: str
    model: str
    timeout_seconds: int

    async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
        return await asyncio.to_thread(
            self._post_chat_completion, system_prompt=system_prompt, user_prompt=user_prompt
        )

    def _post_chat_completion(self, system_prompt: str, user_prompt: str) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            url=f"{self.api_base.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_seconds) as response:  # noqa: S310
            raw = response.read().decode("utf-8")
        parsed = json.loads(raw)
        content = parsed["choices"][0]["message"]["content"]
        if isinstance(content, list):
            text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        else:
            text = content
        text = _strip_json_fence(text)
        return json.loads(text)


class MockLLMClient:
    async def extract_structured(self, system_prompt: str, user_prompt: str) -> dict:
        source_text = _extract_source_text(user_prompt)
        raw = source_text.lower()
        relevance_tags = _infer_relevance_tags(raw)
        company = _guess_company_name(source_text)
        sector = _infer_sector(raw, relevance_tags)
        stage = _infer_stage(raw)
        summary = _build_summary(source_text)
        confidence = _mock_confidence(
            company_name=company,
            sector=sector,
            stage=stage,
            summary=summary,
            relevance_tags=relevance_tags,
        )
        return {
            "company_name": company,
            "company_url": None,
            "sector": sector,
            "stage": stage,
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
            "relevance_tags": relevance_tags,
            "summary": summary,
            "confidence": confidence,
            "notes": "Mock provider used. Configure LLM provider for production extraction.",
        }


class DealExtractionService:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or self._build_default_client()

    async def extract(
        self, *, raw_text: str | None = None, source_url: str | None = None
    ) -> DealExtraction:
        prepared_text = (raw_text or "").strip()
        notes: list[str] = []

        if source_url:
            try:
                url_text = await self._fetch_url_text(source_url)
                if url_text:
                    prepared_text = f"{prepared_text}\n\n{url_text}".strip()
            except ExtractionInputError:
                raise
            except ValueError as exc:
                notes.append(f"url_fetch_unavailable: {exc}")

        if not prepared_text:
            raise ExtractionInputError(
                "Extraction requires raw_text, source_url, or both with extractable text."
            )

        user_prompt = EXTRACTION_USER_PROMPT_TEMPLATE.format(source_text=prepared_text[:20_000])
        llm_payload = await self._llm_client.extract_structured(
            EXTRACTION_SYSTEM_PROMPT, user_prompt
        )
        if notes:
            existing_notes = llm_payload.get("notes")
            extra_note = "; ".join(notes)
            llm_payload["notes"] = f"{existing_notes}; {extra_note}" if existing_notes else extra_note
        self._apply_payload_fallbacks(
            payload=llm_payload,
            prepared_text=prepared_text,
            source_url=source_url,
        )
        try:
            return DealExtraction.model_validate(llm_payload)
        except ValidationError as exc:
            raise ExtractionInputError(f"LLM output failed schema validation: {exc}") from exc

    def _apply_payload_fallbacks(
        self,
        *,
        payload: dict,
        prepared_text: str,
        source_url: str | None,
    ) -> None:
        raw = prepared_text.lower()
        existing_tags = payload.get("relevance_tags")
        parsed_tags = _parse_relevance_tags(_to_object_list(existing_tags))
        if not parsed_tags:
            parsed_tags = _parse_relevance_tags(_infer_relevance_tags(raw))
        payload["relevance_tags"] = _to_relevance_tag_values(parsed_tags)

        company_name = str(payload.get("company_name") or "").strip()
        if not company_name:
            payload["company_name"] = _company_from_source_url(source_url)

        company_url = _normalize_company_url(payload.get("company_url"))
        if not company_url:
            company_url = _infer_company_url_from_source_url(source_url)
        payload["company_url"] = company_url

        sector = str(payload.get("sector") or "").strip()
        if not sector:
            payload["sector"] = _infer_sector(raw, parsed_tags)

        stage = _normalize_stage(payload.get("stage"))
        if stage is None:
            stage = _infer_stage(raw)
        payload["stage"] = stage

        summary = str(payload.get("summary") or "").strip()
        if not summary:
            payload["summary"] = _build_summary(prepared_text)

    def _build_default_client(self) -> LLMClient:
        if settings.extraction_provider.lower() == "mock":
            return MockLLMClient()
        if settings.extraction_provider.lower() in {"openai", "openai_compatible"}:
            if not settings.extraction_api_key:
                raise ExtractionInputError(
                    "EXTRACTION_API_KEY is required when EXTRACTION_PROVIDER is openai."
                )
            return HttpChatCompletionsClient(
                api_key=settings.extraction_api_key,
                api_base=settings.extraction_api_base,
                model=settings.extraction_model,
                timeout_seconds=settings.extraction_timeout_seconds,
            )
        raise ExtractionInputError(
            "Unsupported extraction provider. Use mock, openai, or openai_compatible."
        )

    async def _fetch_url_text(self, source_url: str) -> str:
        parsed = urlparse(source_url)
        if parsed.scheme not in {"http", "https"}:
            raise ExtractionInputError("Only http and https URLs are supported for source_url.")
        if not parsed.hostname:
            raise ExtractionInputError("source_url must include a valid hostname.")

        self._validate_public_source_host(parsed.hostname)

        return await asyncio.to_thread(self._fetch_url_text_blocking, source_url)

    def _validate_public_source_host(self, hostname: str) -> None:
        try:
            addresses = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ExtractionInputError(
                f"Could not resolve source_url host '{hostname}'."
            ) from exc

        blocked_addresses: set[str] = set()
        for _, _, _, _, sockaddr in addresses:
            ip_text = sockaddr[0]
            ip = ipaddress.ip_address(ip_text)
            if _is_blocked_source_ip(ip):
                blocked_addresses.add(ip_text)

        if blocked_addresses:
            blocked_values = ", ".join(sorted(blocked_addresses))
            raise ExtractionInputError(
                "source_url resolves to blocked private or reserved IP addresses: "
                f"{blocked_values}"
            )

    def _fetch_url_text_blocking(self, source_url: str) -> str:
        request = Request(
            source_url,
            headers={
                "User-Agent": "venture-studio-deal-flow/0.1 (safe text extraction)",
                "Accept": "text/plain,text/html,application/xhtml+xml",
            },
        )
        try:
            with urlopen(request, timeout=settings.extraction_timeout_seconds) as response:  # noqa: S310
                content_type = response.headers.get("Content-Type", "").lower()
                payload = response.read(settings.extraction_max_url_bytes)
        except URLError as exc:
            raise ValueError(f"Could not fetch URL content: {exc}") from exc

        decoded = payload.decode("utf-8", errors="ignore")
        if "text/html" in content_type or "<html" in decoded.lower():
            parser = _HTMLTextExtractor()
            parser.feed(decoded)
            decoded = parser.text()
        elif "text/" not in content_type and "json" not in content_type:
            raise ValueError(f"Unsupported URL content type: {content_type or 'unknown'}")

        return re.sub(r"\s+", " ", decoded).strip()


def _strip_json_fence(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _is_blocked_source_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    return (
        address.is_private
        or address.is_reserved
        or address.is_link_local
        or address.is_loopback
    )


def _extract_source_text(user_prompt: str) -> str:
    marker = "SOURCE:"
    if marker not in user_prompt:
        return user_prompt.strip()
    _, _, source = user_prompt.partition(marker)
    return source.strip() or user_prompt.strip()


def _infer_relevance_tags(raw: str) -> list[str]:
    tags: list[str] = []
    if any(keyword in raw for keyword in ("payments", "bank", "lending", "card", "fintech")):
        tags.append(RelevanceTag.fintech.value)
    if any(keyword in raw for keyword in ("hotel", "restaurant", "travel", "guest")):
        tags.append(RelevanceTag.hospitality_tech.value)
    if any(keyword in raw for keyword in ("property", "real estate", "leasing", "mortgage")):
        tags.append(RelevanceTag.real_estate_tech.value)
    if any(keyword in raw for keyword in ("insurance", "underwriting", "claims")):
        tags.append(RelevanceTag.insuretech.value)
    if any(keyword in raw for keyword in ("marketplace", "buyers and sellers")):
        tags.append(RelevanceTag.marketplace.value)
    if any(keyword in raw for keyword in ("saas", "b2b software", "workflow software")):
        tags.append(RelevanceTag.b2b_saas.value)
    if any(keyword in raw for keyword in ("llm", "machine learning", "ai ", "artificial intelligence")):
        tags.append(RelevanceTag.ai_tools.value)
    if any(keyword in raw for keyword in ("climate", "energy efficiency", "decarbonization")):
        tags.append(RelevanceTag.climate_tech.value)
    if not tags:
        tags.append(RelevanceTag.other.value)
    return list(dict.fromkeys(tags))


def _parse_relevance_tags(values: list[object]) -> list[RelevanceTag]:
    tags: list[RelevanceTag] = []
    for value in values:
        if isinstance(value, RelevanceTag | str):
            parsed = _coerce_relevance_tag(value)
            if parsed:
                tags.append(parsed)
    return list(dict.fromkeys(tags))


def _coerce_relevance_tag(value: RelevanceTag | str) -> RelevanceTag | None:
    if isinstance(value, RelevanceTag):
        return value
    try:
        return RelevanceTag(value)
    except ValueError:
        return None


def _to_relevance_tag_values(values: list[RelevanceTag | str]) -> list[str]:
    normalized: list[str] = []
    for value in values:
        tag = _coerce_relevance_tag(value)
        if not tag:
            continue
        if tag.value not in normalized:
            normalized.append(tag.value)
    return normalized


def _to_object_list(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def _infer_sector(raw: str, relevance_tags: list[str] | list[RelevanceTag]) -> str:
    sector_by_tag = {
        RelevanceTag.fintech: "Fintech",
        RelevanceTag.hospitality_tech: "Hospitality Tech",
        RelevanceTag.real_estate_tech: "Real Estate Tech",
        RelevanceTag.proptech: "Proptech",
        RelevanceTag.insuretech: "Insuretech",
        RelevanceTag.marketplace: "Marketplace",
        RelevanceTag.b2b_saas: "B2B SaaS",
        RelevanceTag.ai_tools: "AI Tools",
        RelevanceTag.climate_tech: "Climate Tech",
        RelevanceTag.other: "General",
    }
    parsed_tags = _parse_relevance_tags(list(relevance_tags))
    if parsed_tags:
        return sector_by_tag.get(parsed_tags[0], "General")
    if "ai " in raw or "llm" in raw:
        return "AI Tools"
    return "General"


def _infer_stage(raw: str) -> str | None:
    stage_rules: list[tuple[str, tuple[str, ...]]] = [
        ("Pre-seed", ("pre-seed", "pre seed")),
        ("Seed", ("seed round", "seed-stage", "seed stage", "seed startup")),
        ("Series A", ("series a",)),
        ("Series B", ("series b",)),
        ("Series C", ("series c",)),
        ("Growth", ("growth stage", "late stage", "scale-up", "scale up")),
    ]
    for stage, patterns in stage_rules:
        if any(pattern in raw for pattern in patterns):
            return stage
    return None


def _normalize_stage(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    if normalized.lower() in {
        "not specified",
        "unknown",
        "unspecified",
        "none",
        "null",
        "n/a",
        "na",
        "not available",
    }:
        return None
    return normalized


def _normalize_company_url(value: object) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        return None
    if not parsed.hostname:
        return None
    return _build_origin_url(parsed.scheme, parsed.hostname, parsed.port)


def _infer_company_url_from_source_url(source_url: str | None) -> str | None:
    if not source_url:
        return None
    parsed = urlparse(source_url)
    if parsed.scheme not in {"http", "https"}:
        return None
    if not parsed.hostname:
        return None
    hostname = parsed.hostname.lower()
    if _is_obvious_news_or_blog_host(hostname):
        return None
    if not _looks_like_homepage_path(parsed.path):
        return None
    return _build_origin_url(parsed.scheme, hostname, parsed.port)


def _build_origin_url(scheme: str, hostname: str, port: int | None) -> str:
    host = hostname.lower()
    if port is not None:
        return f"{scheme.lower()}://{host}:{port}"
    return f"{scheme.lower()}://{host}"


def _is_obvious_news_or_blog_host(hostname: str) -> bool:
    non_company_domains = (
        "techcrunch.com",
        "reuters.com",
        "bloomberg.com",
        "wsj.com",
        "nytimes.com",
        "forbes.com",
        "medium.com",
        "substack.com",
        "blogspot.com",
        "wordpress.com",
        "linkedin.com",
        "x.com",
        "twitter.com",
        "youtube.com",
        "crunchbase.com",
    )
    if any(hostname == domain or hostname.endswith(f".{domain}") for domain in non_company_domains):
        return True
    labels = set(hostname.split("."))
    return bool(labels & {"news", "blog", "blogs", "press", "media", "journal"})


def _looks_like_homepage_path(path: str) -> bool:
    normalized = path.strip("/")
    if not normalized:
        return True
    segments = [part for part in normalized.split("/") if part]
    if len(segments) != 1:
        return False
    segment = segments[0].lower()
    if segment in {"blog", "blogs", "news", "press", "articles", "post", "posts", "stories"}:
        return False
    if len(segment) > 24:
        return False
    if "." in segment:
        return False
    if "-" in segment or "_" in segment:
        return False
    if any(char.isdigit() for char in segment):
        return False
    return True


def _guess_company_name(source_text: str) -> str | None:
    patterns = [
        r"\b([A-Z][A-Za-z0-9&'./-]*(?:\s+[A-Z][A-Za-z0-9&'./-]*){0,4})\s+(?:is|builds|provides|offers|develops|creates|operates|helps|enables|raised|raising|features)\b",
        r"\b([A-Z][A-Za-z0-9&'./-]*(?:\s+[A-Z][A-Za-z0-9&'./-]*){0,4})\s*[-,]\s*(?:a|an|the)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, source_text)
        if match:
            normalized = _normalize_company_candidate(match.group(1))
            if normalized:
                return normalized

    return _first_company_name_guess(source_text)


def _first_company_name_guess(source_text: str) -> str | None:
    match = re.search(r"\b([A-Z][A-Za-z0-9&.\- ]{1,60})\b", source_text)
    if not match:
        return None
    guess = _normalize_company_candidate(match.group(1))
    if not guess:
        return None
    if len(guess.split()) > 6:
        return None
    return guess


def _normalize_company_candidate(candidate: str) -> str | None:
    value = candidate.strip()
    value = re.sub(r"^(The)\s+", "", value)
    while True:
        updated = re.sub(r"\s+(Community|Company|Blog|Platform)$", "", value)
        if updated == value:
            break
        value = updated
    value = re.sub(r"\s+", " ", value).strip(" -,:")
    if not value:
        return None
    if value.lower() in {"source", "extract", "structured", "automated"}:
        return None
    return value


def _company_from_source_url(source_url: str | None) -> str | None:
    if not source_url:
        return None
    parsed = urlparse(source_url)
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return None
    parts = [part for part in hostname.split(".") if part and part not in {"www", "m", "app", "blog"}]
    if not parts:
        return None
    label = parts[-2] if len(parts) >= 2 else parts[0]
    if not label:
        return None
    return label.replace("-", " ").replace("_", " ").title()


def _build_summary(source_text: str) -> str:
    compact = re.sub(r"\s+", " ", source_text).strip()
    if not compact:
        return "No summary extracted yet."
    sentences = re.split(r"(?<=[.!?])\s+", compact)
    selected = [sentence.strip() for sentence in sentences if sentence.strip()][:2]
    summary = " ".join(selected) if selected else compact
    return summary[:420].rstrip()


def _mock_confidence(
    *,
    company_name: str | None,
    sector: str | None,
    stage: str | None,
    summary: str,
    relevance_tags: list[str],
) -> float:
    score = 0.35
    if company_name:
        score += 0.2
    if sector and sector != "General":
        score += 0.15
    if stage:
        score += 0.1
    if summary and summary != "No summary extracted yet.":
        score += 0.1
    if relevance_tags and relevance_tags != [RelevanceTag.other.value]:
        score += 0.1
    return min(score, 0.9)

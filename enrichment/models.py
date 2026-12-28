from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---- Schemas sent to Gemini ----
class Person(BaseModel):
    name: str = Field(description="Full name of the person.")
    role: str = Field(description="Title at the company, e.g. CEO or Co-Founder.")
    linkedin_url: Optional[str] = Field(description="Personal LinkedIn URL copied from the input, else null.")


class SiteExtraction(BaseModel):
    company_name: str
    company_overview: str = Field(description="Exactly 2 sentences on what the company does.")
    target_audience_icp: str = Field(description="Who the product is built for.")
    key_leadership: List[Person] = Field(
        description="Founders and executives of THIS company. Never customers, investors or testimonial authors.")
    data_confidence_score: float = Field(description="0.0 to 1.0: how complete and clear the content was.")


class SearchPeople(BaseModel):
    people: List[Person]


class CrawlPlan(BaseModel):
    link_ids: List[int] = Field(description="IDs of the links worth visiting, best first.")


# ---- Output ----
class Leader(BaseModel):
    name: str
    role: str
    linkedin_url: Optional[str] = None
    source: Literal["website", "search"] = "website"
    evidence_url: Optional[str] = None


class Intelligence(BaseModel):
    company_name: str
    company_overview: str
    target_audience_icp: str
    contact_points: List[str]
    key_leadership: List[Leader]
    data_confidence_score: float


class CostMetrics(BaseModel):
    model: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    total_tokens: int = 0
    search_queries: int = 0
    estimated_llm_cost_usd: Optional[float] = None  # None if the model's price is unknown
    estimated_search_cost_usd: float = 0.0


class EnrichmentResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    pages_crawled: List[str] = Field(default_factory=list)
    intelligence: Optional[Intelligence] = None
    cost_metrics: Optional[CostMetrics] = None
    errors: List[str] = Field(default_factory=list)
    duration_s: float = 0.0

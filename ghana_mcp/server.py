"""Ghana Search Server: Ghana's Information Retrieval Engine & Model Context Protocol (MCP) Server.
Developed by Ghana Open AI.
"""
import os
import sys
import json
import asyncio
from typing import List, Optional, Dict, Any, Union
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
import uvicorn
from fastapi import FastAPI, Query, Body, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, PlainTextResponse, FileResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
import mcp.types as types

from ghana_mcp.providers.location_finder import LocationFinderProvider
from ghana_mcp.providers.entity_definitions import EntityDefinitionsProvider
from ghana_mcp.providers.entity_articles import EntityArticlesProvider
from ghana_mcp.entity_matcher import entity_matcher
from ghana_mcp.providers.base import SearchResult
from ghana_mcp.nlp import extract_search_terms
from ghana_mcp.analytics import analytics
from ghana_mcp.cache import search_cache
from ghana_mcp.chunk_index import ChunkIndex
from ghana_mcp.config import SERVER_HOST, SERVER_PORT

# Offline-only: no web providers, no external API calls at query time.
location_finder = LocationFinderProvider()  # uses local landmark cache only
entity_provider = EntityDefinitionsProvider()
articles_provider = EntityArticlesProvider()
chunk_index = ChunkIndex()

OFFLINE_MODE = True

# MCP Tool Annotations (All four hints explicitly declared for M8ven / OpenAI / Claude)
MCP_TOOL_ANNOTATIONS = types.ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)

# Initialize MCP Server
mcp = MCPServer(
    name="ghana-search",
    title="Ghana Search Engine",
    description="Offline Ghana search over a local chunk-vector index (Model2Vec). No web calls.",
    version="2.0.0",
)


def _execute_search(
    text: str,
    categories: Optional[List[str]] = None,
    top_k: int = 50,
    rerank: bool = True,  # kept for API compatibility; chunk index ranking is cosine
    max_wait_seconds: Optional[float] = None,
    client_type: str = "mcp_tool",
    user_agent: str = "",
) -> List[SearchResult]:
    """Offline search: query local chunk index + local entity/location DBs."""
    if not text or not text.strip():
        return []

    import time
    start_time = time.perf_counter()

    nlp_data = extract_search_terms(text)
    primary_query = nlp_data.get("primary_query") or text.strip()
    clean_chunks = nlp_data.get("clean_chunks", [])
    nouns = nlp_data.get("nouns", [])
    search_keywords = clean_chunks if clean_chunks else nouns
    if not search_keywords:
        search_keywords = [t for t in text.split() if len(t) > 1]

    cats = categories or ["named_entities", "location", "entity_articles", "news", "wikipedia", "academic", "public_services", "business"]
    local_cats = [c for c in cats if c not in ("named_entities", "location")]

    featured_top: List[SearchResult] = []
    matched_entities: List[str] = []
    if "named_entities" in cats or "entity_articles" in cats:
        matched_entities = entity_matcher.match_phrases(primary_query or text, top_k=5, min_score=0.30)
        if not matched_entities:
            fallback_defs = entity_provider.search(search_keywords, limit=3)
            matched_entities = [d.metadata.get("phrase", d.title.replace(" (Ghanaian Entity Definition)", "")) for d in fallback_defs]
        seen = set()
        matched_entities = [m for m in matched_entities if m and not (m.lower() in seen or seen.add(m.lower()))]

    if "named_entities" in cats:
        defs = entity_provider.search([primary_query] + [text.strip()] + search_keywords + matched_entities, limit=1)
        if defs:
            defs[0].score = 500.0
            defs[0].metadata = {**(defs[0].metadata or {}), "matched_entities": matched_entities[:5], "matcher": "semantic" if entity_matcher._loaded else "lexical"}
            featured_top.append(defs[0])

    if "location" in cats:
        loc = location_finder.lookup_location(primary_query)
        if loc and loc.get("found") and loc.get("coordinates"):
            coords = loc["coordinates"]
            featured_top.append(SearchResult(
                title=f"[Location] {loc['landmark']}",
                url=f"https://www.openstreetmap.org/?mlat={coords['latitude']}&mlon={coords['longitude']}#map=16/{coords['latitude']}/{coords['longitude']}",
                snippet=loc["description"],
                source="OpenStreetMap (Ghana)",
                category="location",
                content=loc["description"],
                score=480.0,
                metadata={"coordinates": coords, "type": "landmark_location"},
            ))

    if "entity_articles" in cats:
        article_terms = list(dict.fromkeys([primary_query] + matched_entities + search_keywords))
        ent_articles = articles_provider.search(article_terms, limit=2)
        for i, a in enumerate(ent_articles):
            a.score = 420.0 - (i * 5)
            a.metadata = {**(a.metadata or {}), "matched_entities": matched_entities[:5]}
        featured_top.extend(ent_articles)

    ranked: List[SearchResult] = []
    if local_cats and chunk_index.available:
        try:
            ranked = chunk_index.search(primary_query or text, top_k=max(top_k, 50), categories=local_cats, candidate_pool=max(top_k * 30, 1000))
        except Exception:
            ranked = []
    elif local_cats:
        # fallback: old local sqlite title cache (if present) for environments without built index
        offline_tokens = clean_chunks if clean_chunks else nouns
        ranked = search_cache.search_offline(offline_tokens, local_cats, limit=top_k * 3)[:top_k]

    # Top-scoring chunks irrespective of source/doc; dedupe exact chunk IDs only.
    seen_chunk_ids = set()
    merged: List[SearchResult] = []
    for r in ranked:
        cid = (r.metadata or {}).get("chunk_id")
        if cid is not None:
            if cid in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid)
        merged.append(r)
        if len(merged) >= max(top_k, 50):
            break
    # Add high-value local entity/location hits if not already present, then cap.
    for r in featured_top:
        key = (r.url or "").strip().rstrip("/") or f"{r.category}:{r.title.lower()}"
        if any(((x.url or '').strip().rstrip('/') or f"{x.category}:{x.title.lower()}") == key for x in merged):
            continue
        merged.append(r)
    merged = merged[:max(1, top_k)]

    latency_ms = (time.perf_counter() - start_time) * 1000.0
    sources_count: Dict[str, int] = {}
    for r in merged:
        sources_count[r.source] = sources_count.get(r.source, 0) + 1
    try:
        analytics.record_query_sync(
            query_text=text,
            clean_chunks=clean_chunks,
            num_results=len(merged),
            latency_ms=latency_ms,
            cached=False,
            client_type=client_type,
            user_agent=user_agent,
            categories=cats,
            sources=sources_count,
            top_results_summary=[{"title": r.title, "url": r.url, "source": r.source} for r in merged[:5]],
        )
    except Exception:
        pass
    return merged



def _result_to_dict(result: SearchResult) -> Dict[str, Any]:
    return {
        "title": result.title,
        "url": result.url,
        "snippet": result.snippet,
        "source": result.source,
        "category": result.category,
        "published_date": result.published_date,
        "content": result.content,
        "metadata": result.metadata,
        "score": round(float(result.score), 2),
    }


def normalize_categories(categories: Optional[List[str]]) -> List[str]:
    out = []
    seen = set()
    for c in categories or []:
        c = (c or "").strip().lower()
        if not c or c in seen:
            continue
        seen.add(c)
        out.append(c)
    return out


def category_counts(results: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in results:
        cat = (r.get("category") or "unknown").strip().lower()
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def normalize_search_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    results = payload.get("results") or []
    best: Dict[str, Dict[str, Any]] = {}
    order = []
    for r in results:
        key = ((r.get("url") or "").strip().rstrip("/").lower() or f"{(r.get('category') or '').lower()}:{(r.get('title') or '').lower()}")
        if key not in best:
            best[key] = r
            order.append(key)
            continue
        if float(r.get("score") or 0.0) > float(best[key].get("score") or 0.0):
            best[key] = r
    deduped = [best[k] for k in order]
    deduped.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
    cats = normalize_categories(payload.get("categories"))
    return {
        **payload,
        "results": deduped,
        "total": len(deduped),
        "categories": cats,
        "category_counts": category_counts(deduped),
    }


def _as_text_content(result: Any) -> str:
    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False, default=str)
    return str(result)

# --- MCP Tool Registrations ---


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_search(
    text: str,
    top_k: int = 50,
    categories: Optional[List[str]] = None,
    rerank: bool = True,
) -> str:
    """Search Ghana's offline knowledge index with a single query (no web calls).
    Retrieves from a local chunk-vector index (Model2Vec potion-retrieval-32M) plus local entity/location databases.
    Includes Ghana corpus content, entity definitions/articles, agencies, and other bundled offline records.

    Args:
        text: Natural language query (e.g. "Who is Mahama?", "Solar energy companies in Accra", "Where is Ridge Hospital?", "Ghana Revenue Authority VAT requirements", "KNUST battery research")
        top_k: Number of most relevant results to return (default: 50, maximum: total retrieved candidates)
        categories: Optional category filter: ["named_entities", "location", "entity_articles", "news", "academic", "public_services", "wikipedia", "business"]. When omitted, searches all sources unified.
        rerank: Whether to rerank candidates by terminology and recency (default: True)
    """
    results = _execute_search(text, categories, top_k, rerank)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_news_search(
    text: str,
    top_k: int = 50,
) -> str:
    """Search offline Ghana news records from the local index (no web calls).

    Args:
        text: News search query or phrase (e.g. "Ghana cedi exchange rate and Bank of Ghana inflation update")
        top_k: Number of relevant articles to return (default: 50)
    """
    results = _execute_search(text, categories=["news"], top_k=top_k, rerank=True)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_academic_search(
    text: str,
    top_k: int = 50,
) -> str:
    """Search offline Ghana academic records from the local index (no web calls).

    Args:
        text: Academic research topic (e.g. "renewable solar energy storage and battery technology")
        top_k: Number of thesis abstracts to return (default: 50)
    """
    results = _execute_search(text, categories=["academic"], top_k=top_k, rerank=True)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_public_services_search(
    text: str,
    top_k: int = 50,
) -> str:
    """Search offline Ghana public-services/government records from the local index (no web calls).

    Args:
        text: Government department or citizen service (e.g. "business registration, passport office, GRA tax filing")
        top_k: Number of public entities to return (default: 50)
    """
    results = _execute_search(text, categories=["public_services"], top_k=top_k, rerank=True)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_wikipedia_search(
    text: str,
    top_k: int = 50,
) -> str:
    """Search offline Ghana Wikipedia records from the local index (no web calls).

    Args:
        text: Topic of interest (e.g. "Founding fathers of Ghana and 1992 constitution")
        top_k: Number of Wikipedia summaries to return (default: 50)
    """
    results = _execute_search(text, categories=["wikipedia"], top_k=top_k, rerank=True)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_business_directory(
    query: str,
    top_k: int = 15,
) -> str:
    """Search offline Ghana business-directory records from the local index (no web calls).

    Args:
        query: Product, commodity, service, or business name to search for
        top_k: Number of business listings to return (default: 15)
    """
    results = _execute_search(query, categories=["business"], top_k=top_k, rerank=True)
    return json.dumps([r.to_dict() for r in results], indent=2)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_business_search(text: str, top_k: int = 15) -> str:
    """Alias for ghana_business_directory."""
    return ghana_business_directory(query=text, top_k=top_k)


@mcp.tool(annotations=MCP_TOOL_ANNOTATIONS)
def ghana_location_info(
    landmark: str,
) -> str:
    """Describe where a Ghanaian landmark, hospital, market, institution, or place is located.
    Tells you which town/city, neighbourhood/suburb, and region it is in, and its main access road.
    Does not give turn-by-turn directions.

    Args:
        landmark: Place, institution, market, or landmark name (e.g. 'Ridge Hospital', 'Manhyia Palace', 'Makola Market', 'Peduase Lodge', 'KNUST')
    """
    res = location_finder.lookup_location(landmark)
    return json.dumps(res, indent=2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown lifecycle cleanly."""
    await analytics.start()
    def _warm():
        try:
            if chunk_index.available:
                chunk_index._load()
                chunk_index._ensure_model()
                chunk_index.encode_query("ghana")
        except Exception:
            pass
    asyncio.create_task(asyncio.to_thread(_warm))
    yield
    await analytics.stop()


# --- FastAPI REST App & Web Interface ---

app = FastAPI(
    title="Ghana Search API",
    description="Ghana Search: National Information Retrieval Engine. Developed by Ghana Open AI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/mcp",
    mcp.sse_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        host="0.0.0.0",
    ),
)


class SearchRequest(BaseModel):
    text: str = Field(..., description="Free-form query text input")
    categories: Optional[List[str]] = Field(
        default=None,
        description="Categories to search (defaults to all sources unified: named_entities, location, entity_articles, news, wikipedia, academic, public_services, business. Or pass specific categories to filter)",
    )
    top_k: int = Field(default=50, ge=1, le=500, description="Number of results to return (default: 50)")
    rerank: bool = Field(default=True, description="Enable hybrid semantic reranking")


@app.post("/api/search")
async def api_search_post(req: SearchRequest = Body(...)):
    """REST API endpoint taking raw text input (offline chunk index)."""
    nlp_data = extract_search_terms(req.text)
    try:
        results = await asyncio.to_thread(
                _execute_search,
                text=req.text,
                categories=req.categories,
                top_k=req.top_k,
                rerank=req.rerank,
            )
    except asyncio.TimeoutError:
        results = []

    return {
        "status": "success",
        "input_text": req.text,
        "extracted_terms": {
            "clean_noun_chunks": nlp_data.get("clean_chunks", []),
            "lemma_chunks": nlp_data.get("lemma_chunks", []),
            "nouns": nlp_data.get("nouns", []),
            "primary_query": nlp_data.get("primary_query", ""),
        },
        "count": len(results),
        "requested_top_k": req.top_k,
        "results": [r.to_dict() for r in results],
    }


@app.get("/api/search")
async def api_search_get(
    text: Optional[str] = Query(None, description="Free-form text input"),
    query: Optional[str] = Query(None, description="Alias for text"),
    categories: Optional[str] = Query(None, description="Comma-separated categories"),
    top_k: int = Query(50, ge=1, le=500),
    rerank: bool = Query(True),
):
    """GET REST endpoint for quick URL queries (offline chunk index)."""
    input_str = text or query or ""
    cat_list = [c.strip() for c in categories.split(",")] if categories else None
    try:
        results = await asyncio.to_thread(
            _execute_search,
            text=input_str,
            categories=cat_list,
            top_k=top_k,
            rerank=rerank,
        )
    except asyncio.TimeoutError:
        results = []

    nlp_data = extract_search_terms(input_str)
    return {
        "status": "success",
        "input_text": input_str,
        "extracted_terms": {
            "clean_noun_chunks": nlp_data.get("clean_chunks", []),
            "lemma_chunks": nlp_data.get("lemma_chunks", []),
            "nouns": nlp_data.get("nouns", []),
        },
        "count": len(results),
        "results": [r.to_dict() for r in results],
    }


class BusinessSearchRequest(BaseModel):
    query: str = Field(..., description="Product, commodity, service, or business name to search for")
    top_k: int = Field(default=15, ge=1, le=50, description="Number of business listings to return")


class LocationLookupRequest(BaseModel):
    landmark: str = Field(..., description="Name of the place, facility, market, or landmark in Ghana")


@app.post("/api/business/search")
async def api_business_search(req: BusinessSearchRequest = Body(...)):
    """Search Ghana Business Directory & Yellow Pages for companies or product suppliers (offline index)."""
    try:
        results = await asyncio.to_thread(
            _execute_search,
            text=req.query,
            categories=["business"],
            top_k=req.top_k,
            rerank=True,
        )
    except asyncio.TimeoutError:
        results = []

    return {
        "status": "success",
        "query": req.query,
        "count": len(results),
        "results": [r.to_dict() for r in results],
    }


@app.post("/api/location/lookup")
async def api_location_lookup(req: LocationLookupRequest = Body(...)):
    """Describe where a Ghanaian landmark is located (town, neighbourhood, main road, nearby landmarks)."""
    try:
        data = await asyncio.to_thread(location_finder.lookup_location, landmark_name=req.landmark)
    except asyncio.TimeoutError:
        data = {
            "landmark": req.landmark,
            "found": False,
            "description": f"Location lookup for '{req.landmark}' timed out.",
        }

    return {
        "status": "success",
        "data": data,
    }


# --- Standard OpenAI-Compatible Tool Specifications for vLLM & SGLang ---

GHANA_SEARCH_OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ghana_search",
            "description": (
                "Search all Ghanaian sources unified with a single query: Ghanaian named entity definitions (Ghana NLP), "
                "landmark locations and access roads (OpenStreetMap), government ministries, departments and agencies (GRA, FDA, GSA), "
                "district assemblies (261 MMDAs), court judgments and legislation (GhaLII), parliamentary bills, university thesis archives "
                "(KNUST, University of Ghana, UCC), national news platforms, and Yellow Pages commercial business directories. "
                "Returns factual titles, definitions, geographic positioning, source agency, publication dates, excerpts, and direct links."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": (
                            "Natural language question, entity, or search topic regarding Ghana "
                            "(e.g., 'Who is Mahama?', 'Ridge Hospital', 'ECG power outage', 'GRA VAT requirements', 'KNUST solar battery storage research', "
                            "'solar companies in Accra', 'Supreme Court election petition judgments')."
                        ),
                    },
                    "categories": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["named_entities", "location", "entity_articles", "news", "academic", "public_services", "wikipedia", "business"],
                        },
                        "description": "Optional category filter. When omitted, searches across all Ghanaian sources unified.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of relevant documents to return (default: 10, max: 50).",
                        "default": 10,
                    },
                },
                "required": ["text"],
            },
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ghana_business_directory",
            "description": (
                "Search the Ghana Business Directory & Yellow Pages for commercial enterprises, companies, shops, and services. "
                "Works both ways: (1) Pass a product, commodity, or service (e.g. 'solar panels', 'fertilizer', 'tractor parts', "
                "'pharmacies in Kumasi') to get verified businesses that sell or supply them along with physical locations/addresses "
                "and phone numbers; (2) Pass a specific business or company name (e.g. 'Ernest Chemists', 'Solar 4 Ghana') to "
                "retrieve branch locations, telephone numbers, and profile details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Product, commodity, service, or business name to search for (e.g. 'solar panels Accra', 'fertilizer', 'Ernest Chemists').",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of business listings to return (default: 10, max: 30).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ghana_location_info",
            "description": (
                "Describe where a Ghanaian landmark, market, hospital, institution, or place is located. "
                "Tells you which town/city, neighbourhood/suburb, and region it is in, and its main access road. "
                "Does not give turn-by-turn navigation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "landmark": {
                        "type": "string",
                        "description": "Name of the place, facility, market, or landmark in Ghana (e.g. 'Ridge Hospital', 'Manhyia Palace', 'Makola Market', 'Peduase Lodge', 'KNUST').",
                    },
                },
                "required": ["landmark"],
            },
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    },
]


class ToolExecutionRequest(BaseModel):
    name: Optional[str] = Field("ghana_search", description="Tool name")
    arguments: Optional[Union[Dict[str, Any], str]] = Field(
        None,
        description="Tool arguments (either a JSON string as emitted by vLLM/SGLang tool callers, or a parsed dictionary)",
    )
    text: Optional[str] = Field(None, description="Direct search query")
    categories: Optional[List[str]] = Field(None, description="Direct category filter")
    top_k: Optional[int] = Field(10, description="Direct top_k count")


@app.get("/api/tools")
@app.get("/v1/tools")
async def api_tools():
    """Return standard OpenAI-compatible tool specifications for vLLM, SGLang, and agent runtimes."""
    return {
        "tools": GHANA_SEARCH_OPENAI_TOOLS,
        "format": "openai_compatible",
        "supported_frameworks": ["vllm", "sglang", "ollama", "litellm", "langchain"],
    }


@app.post("/api/tools/execute")
@app.post("/v1/tools/execute")
async def api_tools_execute(req: ToolExecutionRequest = Body(...)):
    """Execute a tool call emitted by vLLM, SGLang, or any OpenAI-compatible function calling model.
    Accepts tool arguments either as a parsed dictionary or as a raw JSON string (as returned in
    tool_call.function.arguments). Supports 'ghana_search' and 'ghana_business_directory'.
    """
    args = {}
    if req.arguments:
        if isinstance(req.arguments, str):
            try:
                args = json.loads(req.arguments)
            except Exception:
                args = {"text": req.arguments, "query": req.arguments}
        elif isinstance(req.arguments, dict):
            args = req.arguments

    tool_name = req.name or "ghana_search"

    # --- 1. Landmark Location Info Tool Execution ---
    if tool_name in ("ghana_location_info", "ghana_landmark_locator", "location_lookup"):
        place = args.get("landmark") or args.get("place") or args.get("text") or args.get("query") or req.text or ""
        data = await asyncio.to_thread(location_finder.lookup_location, landmark_name=place)
        llm_context_output = data.get("description") or f"Could not locate '{place}' in Ghana."
        return {
            "status": "success",
            "tool_name": tool_name,
            "landmark": place,
            "data": data,
            "output": llm_context_output,
            "content": llm_context_output,
        }

    # --- 2. Business Directory Tool Execution ---
    if tool_name in ("ghana_business_directory", "ghana_business_search"):
        biz_query = args.get("query") or args.get("text") or req.text or ""
        top_k = int(args.get("top_k") or req.top_k or 15)
        results = await asyncio.to_thread(_execute_search, text=biz_query, categories=["business"], top_k=top_k, rerank=True)
        lines = [f"Found {len(results)} verified Ghanaian business listings for '{biz_query}':\n"]
        for idx, r in enumerate(results, 1):
            lines.append(f"[{idx}] {r.title}\n{r.snippet}\nDirectory Profile: {r.url}")

        llm_context_output = "\n\n".join(lines) if results else f"No verified Ghanaian businesses found matching '{biz_query}'."
        return {
            "status": "success",
            "tool_name": tool_name,
            "query": biz_query,
            "count": len(results),
            "output": llm_context_output,
            "content": llm_context_output,
            "results": [r.to_dict() for r in results],
        }

    # --- 2. National Knowledge Search (Default) ---
    query_text = args.get("text") or req.text or ""
    if not query_text.strip():
        return {
            "status": "error",
            "message": "Missing required 'text' parameter in tool arguments",
            "output": "No search query provided.",
            "content": "No search query provided.",
            "results": [],
        }

    raw_top_k = args.get("top_k") or req.top_k or 10
    try:
        top_k = max(1, min(int(raw_top_k), 50))
    except (ValueError, TypeError):
        top_k = 10

    categories = args.get("categories") or req.categories

    try:
        results = await asyncio.to_thread(
            _execute_search,
            text=query_text,
            categories=categories,
            top_k=top_k,
            rerank=True,
            client_type="inference_tool_caller",
        )
    except Exception:
        results = []

    formatted_chunks = []
    for idx, r in enumerate(results, 1):
        snippet = r.content if r.content and len(r.content) > len(r.snippet) else r.snippet
        if snippet and len(snippet) > 800:
            snippet = snippet[:800] + "..."
        date_str = f" | Date: {r.published_date}" if r.published_date else ""
        pdf_str = f" | PDF: {r.metadata.get('pdf_url')}" if r.metadata.get("pdf_url") else ""
        formatted_chunks.append(
            f"[{idx}] {r.title}\n"
            f"Source: {r.source}{date_str}{pdf_str}\n"
            f"URL: {r.url}\n"
            f"Content: {snippet}"
        )

    llm_context_output = (
        f"Retrieved {len(results)} verified Ghanaian records for query '{query_text}':\n\n"
        + "\n\n".join(formatted_chunks)
        if formatted_chunks
        else f"No verified Ghanaian records found for query '{query_text}'."
    )

    return {
        "status": "success",
        "tool_name": tool_name,
        "query": query_text,
        "count": len(results),
        "output": llm_context_output,
        "content": llm_context_output,
        "results": [r.to_dict() for r in results],
    }


@app.get("/api/analytics/stats")
async def api_analytics_stats():
    """Return live usage statistics, query latency, cache hit rate, and trending topics."""
    return analytics.get_stats()


@app.get("/api/analytics/dataset")
async def api_analytics_dataset(
    format: str = Query("json", description="Export format: 'json' or 'jsonl'"),
    limit: int = Query(500, ge=1, le=5000),
):
    """Export logged evaluation dataset for offline testing and model improvement."""
    records = analytics.export_dataset(limit=limit)
    if format == "jsonl":
        lines = [json.dumps(r, ensure_ascii=False) for r in records]
        return PlainTextResponse(
            "\n".join(lines),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": "attachment; filename=query_evaluation_dataset.jsonl"},
        )
    return {
        "status": "success",
        "count": len(records),
        "records": records,
    }


@app.post("/api/analytics/backup-hf")
async def api_backup_hf():
    """Trigger an immediate background backup push of the permanent URL cache to Hugging Face."""
    result = {'status':'disabled','message':'Offline mode: HF sync disabled in server runtime'}
    return result


@app.get("/api/health")
async def api_health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "ghana-search",
        "version": "1.0.0",
        "nlp_engine": "spaCy (en_core_web_sm)",
        "retrieval": "Offline chunk-vector search (Model2Vec potion-retrieval-32M, local index)",
        "caching": "Two-Tier (24h Query Cache + Permanent URL Content Cache)",
        "offline_mode": OFFLINE_MODE,
        "offline_records": search_cache.get_url_cache_stats()["total_permanent_urls"],
        "workers": int(os.environ.get("WEB_CONCURRENCY", min(4, max(1, os.cpu_count() or 1)))),
        "cpu_cores": os.cpu_count(),
        "default_max_wait_seconds": 45.0,
        "evaluation_dataset": "Enabled (JSONL export)",
        "index_repo": "ghanaopenai/ghana-search-index",
        "organization": "Ghana Open AI",
        "endpoints": {
            "mcp_sse": "/mcp/sse",
            "rest_search": "/api/search",
            "rest_business_search": "/api/business/search",
            "rest_location_lookup": "/api/location/lookup",
            "tools_schema": "/api/tools",
            "tools_execute": "/api/tools/execute",
            "analytics_stats": "/api/analytics/stats",
            "analytics_dataset": "/api/analytics/dataset",
            "backup_hf": "/api/analytics/backup-hf",
            "web_ui": "/",
        },
    }


static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse)
    @app.head("/")
    @app.get("/demo", response_class=HTMLResponse)
    @app.head("/demo")
    async def serve_index():
        index_path = os.path.join(static_dir, "index.html")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
        return HTMLResponse("<h1>Ghana Search Server</h1>")

    @app.get("/stats", response_class=HTMLResponse)
    @app.head("/stats")
    async def serve_stats():
        index_path = os.path.join(static_dir, "index.html")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
        return HTMLResponse("<h1>Ghana Search Server</h1>")

    @app.get("/favicon.ico")
    async def serve_favicon():
        favicon_path = os.path.join(static_dir, "images", "favicon.ico")
        if os.path.exists(favicon_path):
            return FileResponse(favicon_path, media_type="image/x-icon")
        return Response(status_code=404)


def run():
    """CLI Entrypoint to start the server with automatic multi-core worker scaling."""
    if "--stdio" in sys.argv:
        asyncio.run(mcp.run_stdio_async())
    else:
        port = int(os.environ.get("PORT", SERVER_PORT))
        host = os.environ.get("HOST", SERVER_HOST)
        # Default to 4 workers on multi-core environments, or scale to available CPU cores
        default_workers = min(4, max(1, os.cpu_count() or 1))
        workers = int(os.environ.get("WEB_CONCURRENCY", default_workers))
        print(f"🚀 Starting Ghana Search Engine on http://{host}:{port} with {workers} worker processes")
        print(f"   MCP SSE Endpoint: http://{host}:{port}/mcp/sse")
        print(f"   REST Search API:  http://{host}:{port}/api/search")
        print(f"   Interactive UI:   http://{host}:{port}/")
        uvicorn.run("ghana_mcp.server:app", host=host, port=port, workers=workers)


if __name__ == "__main__":
    run()

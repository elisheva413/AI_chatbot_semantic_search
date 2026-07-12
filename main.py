from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from prompts import SYSTEM_PROMPT
import os
import numpy as np
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
QUERY_EXPANSION_MODEL = "gpt-4o-mini"


@dataclass
class ProductSearchData:
    product: dict
    product_id: str
    searchable_text: str
    text_hash: str


# Cache embedding by stable product id and full searchable text hash.
# If text changes, hash changes and embedding is recomputed.
_product_embedding_cache: dict[tuple[str, str], np.ndarray] = {}
_latest_hash_by_product_id: dict[str, str] = {}


STOPWORDS = {
    "אני", "את", "אתה", "אנחנו", "הם", "הן", "של", "עם", "בלי", "או", "וגם", "גם",
    "the", "and", "for", "with", "from", "this", "that", "want", "looking", "searching",
}


class IntentAnalysis(BaseModel):
    searchIntent: Literal[
        "product_search",
        "product_details",
        "comparison",
        "gift",
        "more_options",
        "selected_product",
        "general_question",
    ] = "product_search"
    query: str = ""
    category: str | None = None
    material: str | None = None
    color: str | None = None
    style: str | None = None
    theme: str | None = None
    recipient: str | None = None
    occasion: str | None = None
    budgetMin: float | None = None
    budgetMax: float | None = None
    selectedProductPosition: int | None = None
    wantsMore: bool = False
    inStock: bool | None = None


def get_embedding(text: str) -> np.ndarray:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return np.array(response.data[0].embedding)


def get_embeddings_batch(texts: list[str]) -> list[np.ndarray]:
    if not texts:
        return []
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [np.array(item.embedding) for item in response.data]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def product_to_text(p: dict) -> str:
    stock = "במלאי" if p.get("inStock") else "אזל מהמלאי"
    parts = [
        f"product_id: {p.get('productId')}",
        p.get("name") or "",
        p.get("description") or "",
        p.get("category") or "",
        p.get("material") or "",
        p.get("color") or "",
        f"price: {p.get('price')}" if p.get("price") is not None else "",
        f"stock_status: {stock}",
    ]
    return " ".join(part for part in parts if part)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def get_product_id(p: dict, index: int) -> str:
    product_id = p.get("productId")
    if product_id is None:
        return f"fallback-{index}"
    return str(product_id)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_search_data(products: list[dict]) -> list[ProductSearchData]:
    data: list[ProductSearchData] = []
    for idx, product in enumerate(products):
        searchable_text = product_to_text(product)
        data.append(
            ProductSearchData(
                product=product,
                product_id=get_product_id(product, idx),
                searchable_text=searchable_text,
                text_hash=text_hash(searchable_text),
            )
        )
    return data


def get_product_embeddings(search_data: list[ProductSearchData]) -> list[np.ndarray]:
    embeddings: list[np.ndarray | None] = [None] * len(search_data)
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for i, item in enumerate(search_data):
        cache_key = (item.product_id, item.text_hash)
        cached_embedding = _product_embedding_cache.get(cache_key)

        if cached_embedding is not None:
            embeddings[i] = cached_embedding
            continue

        missing_indices.append(i)
        missing_texts.append(item.searchable_text)

    # Prefer one batch request for all uncached/changed product embeddings.
    missing_embeddings = get_embeddings_batch(missing_texts)
    for idx, emb in zip(missing_indices, missing_embeddings):
        item = search_data[idx]
        previous_hash = _latest_hash_by_product_id.get(item.product_id)
        if previous_hash is not None and previous_hash != item.text_hash:
            _product_embedding_cache.pop((item.product_id, previous_hash), None)

        _product_embedding_cache[(item.product_id, item.text_hash)] = emb
        _latest_hash_by_product_id[item.product_id] = item.text_hash
        embeddings[idx] = emb

    return [emb for emb in embeddings if emb is not None]


def prune_embedding_cache(search_data: list[ProductSearchData]) -> None:
    """Keep cache aligned with current catalog snapshot and latest hashes."""
    current_ids = {item.product_id for item in search_data}

    stale_latest = [pid for pid in _latest_hash_by_product_id if pid not in current_ids]
    for pid in stale_latest:
        _latest_hash_by_product_id.pop(pid, None)

    stale_keys = [
        key for key in _product_embedding_cache
        if key[0] not in current_ids
    ]
    for key in stale_keys:
        _product_embedding_cache.pop(key, None)


def expand_query_phrases(query: str) -> list[str]:
    query = query.strip()
    if not query:
        return []

    instruction = (
        "Generate semantic search phrases for retail product retrieval. "
        "Return strict JSON: {\"phrases\":[...]} with 3-5 short phrases total. "
        "Include the original query exactly once in the list. "
        "Use generic language, no hardcoded motif dictionary."
    )

    try:
        response = client.chat.completions.create(
            model=QUERY_EXPANSION_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": f"Original query: {query}"},
            ],
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        raw_phrases = payload.get("phrases", [])
    except Exception:
        raw_phrases = []

    phrases = [query]
    normalized_seen = {normalize_text(query)}
    for phrase in raw_phrases:
        value = str(phrase).strip()
        normalized = normalize_text(value)
        if value and normalized and normalized not in normalized_seen:
            phrases.append(value)
            normalized_seen.add(normalized)

    if len(phrases) > 5:
        phrases = phrases[:5]

    # If expansion fails to generate extra safe terms, still proceed with original query.
    return phrases


def extract_meaningful_terms(phrases: list[str]) -> set[str]:
    terms: set[str] = set()
    for phrase in phrases:
        for token in re.findall(r"[\w\u0590-\u05FF]+", normalize_text(phrase)):
            if len(token) >= 3 and token not in STOPWORDS and not token.isdigit():
                terms.add(token)
    return terms


def lexical_boost(product: dict, terms: set[str]) -> float:
    if not terms:
        return 0.0

    name = normalize_text(str(product.get("name") or ""))
    description = normalize_text(str(product.get("description") or ""))
    matched = {term for term in terms if term in name or term in description}

    # Slight boost only; semantic score remains dominant.
    return min(0.03 * len(matched), 0.15)


def has_exact_keyword_match(product: dict, terms: set[str]) -> bool:
    if not terms:
        return False

    haystacks = [
        normalize_text(str(product.get("name") or "")),
        normalize_text(str(product.get("description") or "")),
        normalize_text(str(product.get("category") or "")),
        normalize_text(str(product.get("material") or "")),
        normalize_text(str(product.get("color") or "")),
    ]
    return any(term in field for term in terms for field in haystacks)


def analyze_intent(message: str, history: list) -> IntentAnalysis:
    instruction = (
        "Analyze the user shopping intent from the latest message and full conversation history. "
        "Return strict JSON with keys: "
        "searchIntent, query, category, material, color, style, theme, recipient, occasion, "
        "budgetMin, budgetMax, selectedProductPosition, wantsMore, inStock. "
        "Use only explicit user-stated preferences. If not explicit, return null. "
        "Do not invent preferences."
    )

    payload = {
        "message": message,
        "history": history,
    }

    try:
        response = client.chat.completions.create(
            model=QUERY_EXPANSION_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        raw = json.loads(response.choices[0].message.content or "{}")
        return IntentAnalysis(**raw)
    except Exception:
        return IntentAnalysis(query=message.strip())


def build_semantic_query(intent: IntentAnalysis, original_query: str) -> str:
    parts: list[str] = []
    base_query = intent.query.strip() or original_query.strip()
    if base_query:
        parts.append(base_query)

    if intent.category:
        parts.append(f"קטגוריה {intent.category}")
    if intent.material:
        parts.append(f"חומר {intent.material}")
    if intent.color:
        parts.append(f"צבע {intent.color}")
    if intent.style:
        parts.append(f"סגנון {intent.style}")
    if intent.theme:
        parts.append(f"תמה {intent.theme}")
    if intent.recipient:
        parts.append(f"מתנה עבור {intent.recipient}")
    if intent.occasion:
        parts.append(f"לאירוע {intent.occasion}")

    return " ".join(parts).strip()


def apply_explicit_filters(search_data: list[ProductSearchData], intent: IntentAnalysis) -> list[ProductSearchData]:
    result = search_data

    if intent.budgetMin is not None:
        result = [x for x in result if x.product.get("price") is not None and float(x.product["price"]) >= intent.budgetMin]
    if intent.budgetMax is not None:
        result = [x for x in result if x.product.get("price") is not None and float(x.product["price"]) <= intent.budgetMax]

    if intent.category:
        category = normalize_text(intent.category)
        result = [x for x in result if category in normalize_text(str(x.product.get("category") or ""))]

    if intent.material:
        material = normalize_text(intent.material)
        result = [x for x in result if material in normalize_text(str(x.product.get("material") or ""))]

    if intent.color:
        color = normalize_text(intent.color)
        result = [x for x in result if color in normalize_text(str(x.product.get("color") or ""))]

    if intent.inStock is True:
        result = [x for x in result if bool(x.product.get("inStock"))]

    return result


def extract_recommended_names(history: list) -> set[str]:
    names: set[str] = set()
    for turn in history:
        if turn.get("role") != "assistant":
            continue
        content = str(turn.get("content") or "")
        for line in content.splitlines():
            if "| מחיר:" in line:
                name = line.strip().lstrip("- ").split("| מחיר:", 1)[0].strip()
                if name:
                    names.add(name)
    return names


def extract_last_recommendations(history: list) -> list[dict]:
    for turn in reversed(history):
        if turn.get("role") != "assistant":
            continue
        content = str(turn.get("content") or "")
        recs: list[dict] = []
        for line in content.splitlines():
            if "| מחיר:" not in line:
                continue
            text = line.strip().lstrip("- ")
            parts = [p.strip() for p in text.split("|")]
            if not parts:
                continue
            name = parts[0]
            rec = {
                "name": name,
                "price": None,
                "category": None,
                "material": None,
                "color": None,
                "description": None,
            }
            for part in parts[1:]:
                if part.startswith("מחיר:"):
                    rec["price"] = part.replace("מחיר:", "").strip()
                elif part.startswith("קטגוריה:"):
                    rec["category"] = part.replace("קטגוריה:", "").strip()
                elif part.startswith("חומר:"):
                    rec["material"] = part.replace("חומר:", "").strip()
                elif part.startswith("צבע:"):
                    rec["color"] = part.replace("צבע:", "").strip()
            recs.append(rec)
        if recs:
            return recs
    return []


def resolve_selected_product(intent: IntentAnalysis, message: str, recommendations: list[dict]) -> dict | None:
    if not recommendations:
        return None

    if intent.selectedProductPosition is not None:
        idx = intent.selectedProductPosition - 1
        if 0 <= idx < len(recommendations):
            return recommendations[idx]

    message_normalized = normalize_text(message)
    for rec in recommendations:
        if normalize_text(str(rec.get("name") or "")) in message_normalized:
            return rec

    if any(token in message_normalized for token in ["זה", "זו", "הזה", "הזו", "הראשון", "הראשונה"]):
        return recommendations[0]

    return None


def resolve_comparison_products(message: str, recommendations: list[dict]) -> list[dict]:
    if len(recommendations) < 2:
        return []

    message_normalized = normalize_text(message)
    selected = [r for r in recommendations if normalize_text(str(r.get("name") or "")) in message_normalized]
    if len(selected) >= 2:
        return selected[:2]

    if "ראשון" in message_normalized and "שני" in message_normalized:
        return recommendations[:2]

    return recommendations[:2]


def build_selected_product_reply(product: dict) -> str:
    return (
        f"מעולה, נתמקד במוצר: {product.get('name')}. "
        f"מחיר: {product.get('price') or 'לא צוין'}. "
        f"קטגוריה: {product.get('category') or 'לא צוין'}, "
        f"חומר: {product.get('material') or 'לא צוין'}, "
        f"צבע: {product.get('color') or 'לא צוין'}. "
        "אם תרצי, אוכל לעזור לבדוק התאמה לתקציב או להציע אלטרנטיבה קרובה."
    )


def build_comparison_reply(first: dict, second: dict) -> str:
    return (
        "השוואה בין שני המוצרים שביקשת:\n"
        f"1. {first.get('name')} - מחיר: {first.get('price') or 'לא צוין'}, "
        f"חומר: {first.get('material') or 'לא צוין'}, צבע: {first.get('color') or 'לא צוין'}.\n"
        f"2. {second.get('name')} - מחיר: {second.get('price') or 'לא צוין'}, "
        f"חומר: {second.get('material') or 'לא צוין'}, צבע: {second.get('color') or 'לא צוין'}.\n"
        "אם תרצי, אמליץ על הבחירה המתאימה יותר לפי התקציב והסגנון שלך."
    )

class ChatRequest(BaseModel):
    message: str
    history: list = []
    products: list = []


class SearchRequest(BaseModel):
    query: str
    products: list = []
    history: list = []
    top_k: int = 5
    min_score: float = 0.25  # products below this threshold are considered irrelevant


@app.get("/")
def root():
    return {"status": "ai_service is running"}


@app.post("/search")
def search(request: SearchRequest):
    if not request.products:
        return {"results": []}

    # Regression-safe flow: keep semantic query identical to user input.
    semantic_query = (request.query or "").strip()
    if not semantic_query:
        return {"results": []}

    query_embeddings = get_embeddings_batch([semantic_query])
    search_data = build_search_data(request.products)

    if not search_data:
        return {"results": []}

    prune_embedding_cache(search_data)
    product_embeddings = get_product_embeddings(search_data)
    terms = extract_meaningful_terms([semantic_query])

    exact_matches = []
    semantic_matches = []
    for item, product_embedding in zip(search_data, product_embeddings):
        semantic_score = max(
            cosine_similarity(query_embedding, product_embedding)
            for query_embedding in query_embeddings
        )
        boost = lexical_boost(item.product, terms)
        final_score = semantic_score + boost

        row = {
            **item.product,
            "searchableText": item.searchable_text,
            "semanticScore": round(semantic_score, 4),
            "lexicalBoost": round(boost, 4),
            "finalScore": round(final_score, 4),
            "score": round(final_score, 4),
        }

        if has_exact_keyword_match(item.product, terms):
            exact_matches.append(row)
            continue

        if final_score >= request.min_score:
            semantic_matches.append(row)

    exact_matches.sort(key=lambda x: x["finalScore"], reverse=True)
    semantic_matches.sort(key=lambda x: x["finalScore"], reverse=True)

    merged = []
    seen_ids = set()

    for row in exact_matches + semantic_matches:
        product_id = row.get("productId")
        if product_id in seen_ids:
            continue
        seen_ids.add(product_id)
        merged.append(row)

    return {"results": merged[: request.top_k]}

@app.get("/")
def root():
    return {"status": "ai_service is running"}

@app.post("/chat")
def chat(request: ChatRequest):
    intent = analyze_intent(request.message, request.history)
    last_recommendations = extract_last_recommendations(request.history)

    if intent.searchIntent == "selected_product":
        selected = resolve_selected_product(intent, request.message, last_recommendations)
        if selected is not None:
            return {"reply": build_selected_product_reply(selected)}

    if intent.searchIntent == "comparison":
        items = resolve_comparison_products(request.message, last_recommendations)
        if len(items) >= 2:
            return {"reply": build_comparison_reply(items[0], items[1])}

    if not request.products:
        return {
            "reply": "לא נמצאו כרגע מוצרים רלוונטיים מספיק לבקשה שלך. "
            "כדי לדייק את החיפוש, האם תרצי להתמקד בקטגוריה מסוימת, בטווח מחיר, בחומר או בצבע?"
        }

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += request.history

    lines = []
    for p in request.products:
        stock = "במלאי" if p.get("inStock") else "אזל מהמלאי"
        lines.append(
            f"- {p.get('name')} | מחיר: ₪{p.get('price')} | קטגוריה: {p.get('category')} | "
            f"חומר: {p.get('material')} | צבע: {p.get('color')} | {stock}\n"
            f"  תיאור: {p.get('description')}"
        )
    catalog_text = (
        "להלן המוצרים הרלוונטיים היחידים שנמצאו בקטלוג עבור פנייה זו.\n"
        "המלץ אך ורק מתוך רשימה זו. ציין את שם המוצר ומחירו. "
        "הסבר התאמה רק לפי עובדות שמופיעות במפורש בשם, בתיאור, בקטגוריה, בחומר או בצבע. "
        "אסור להמציא טענות כמו משמעות של לב/גל/נצנוץ/צורות אם זה לא כתוב במפורש בנתוני המוצר.\n\n"
        + "\n".join(lines)
    )

    messages.append({"role": "system", "content": catalog_text})
    messages.append({"role": "user", "content": request.message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )
    return {"reply": response.choices[0].message.content}

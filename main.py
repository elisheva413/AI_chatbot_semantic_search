from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from prompts import SYSTEM_PROMPT
import os
import numpy as np

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
_embedding_cache: dict[str, np.ndarray] = {}


# ── Embedding helpers ──────────────────────────────────────────────────────────

def get_embedding(text: str) -> np.ndarray:
    if text in _embedding_cache:
        return _embedding_cache[text]
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    embedding = np.array(response.data[0].embedding)
    _embedding_cache[text] = embedding
    return embedding


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def product_to_text(p: dict) -> str:
    """Build a rich natural-language string from all real product fields for embedding.
    Uses semanticDescription if available, otherwise falls back to standard fields.
    No hardcoded theme rules — the embedding model handles semantic meaning.
    """
    stock = "במלאי" if p.get("inStock") else "אזל מהמלאי"
    parts = [
        p.get("semanticDescription") or "",  # optional enriched field, future use
        p.get("name") or "",
        p.get("description") or "",
        p.get("category") or "",
        p.get("material") or "",
        p.get("color") or "",
        f"מחיר {p['price']}" if p.get("price") is not None else "",
        stock,
    ]
    return " ".join(part for part in parts if part)


# ── Conversation analysis helpers ─────────────────────────────────────────────

# Words that indicate the user is referring to a previously recommended product
REFERENCE_WORDS = {
    "הראשון", "השני", "השלישי", "הרביעי",
    "זה", "זו", "ההוא", "ההיא", "האחרון", "האחרונה",
    "הטבעת", "העגילים", "השרשרת", "הצמיד", "התליון", "הקסם",
    "אותו", "אותה", "הזה", "הזו",
}

PREFERENCE_KEYS = {
    "תקציב": "budget", "מחיר": "budget",
    "חומר": "material", "זהב": "material", "כסף": "material",
    "צבע": "color", "קטגוריה": "category",
    "סגנון": "style", "אלגנטי": "style", "עדין": "style", "קלאסי": "style",
    "מתנה": "occasion", "יום הולדת": "occasion", "חתונה": "occasion",
    "לאמא": "recipient", "לאחות": "recipient", "לחברה": "recipient", "לאישה": "recipient",
}


def is_reference_message(message: str) -> bool:
    """Return True if the user is referring to a previously mentioned product."""
    words = set(message.strip().split())
    return bool(words & REFERENCE_WORDS)


def extract_last_recommendations(history: list) -> list[str]:
    """Extract product names mentioned in the last assistant message."""
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            content = turn.get("content", "")
            # Extract lines that start with a product name pattern (dash or number)
            names = []
            for line in content.splitlines():
                line = line.strip().lstrip("-•*123456789. ")
                if "|" in line:
                    name = line.split("|")[0].strip()
                    if name:
                        names.append(name)
                elif len(line) > 3:
                    names.append(line)
            if names:
                return names[:5]
    return []


def extract_preferences(history: list) -> dict:
    """Scan full history for user-stated preferences."""
    prefs: dict[str, list[str]] = {}
    for turn in history:
        if turn.get("role") != "user":
            continue
        content = turn.get("content", "")
        for keyword, pref_key in PREFERENCE_KEYS.items():
            if keyword in content:
                prefs.setdefault(pref_key, []).append(keyword)
    return prefs


def extract_already_recommended(history: list) -> set[str]:
    """Collect all product names the assistant has already recommended."""
    recommended: set[str] = set()
    for turn in history:
        if turn.get("role") == "assistant":
            for line in turn.get("content", "").splitlines():
                line = line.strip().lstrip("-•*123456789. ")
                if "|" in line:
                    name = line.split("|")[0].strip()
                    if name:
                        recommended.add(name)
    return recommended


def build_context_message(
    message: str,
    products: list,
    history: list,
) -> str:
    """
    Build the system context injected just before the user message.
    Handles: product catalog, reference resolution, preference summary,
    already-recommended tracking, and gift context.
    """
    parts: list[str] = []

    # 1. Preferences extracted from history
    prefs = extract_preferences(history)
    if prefs:
        pref_lines = []
        if "budget" in prefs:
            pref_lines.append(f"תקציב/מחיר: {', '.join(set(prefs['budget']))}")
        if "material" in prefs:
            pref_lines.append(f"חומר מועדף: {', '.join(set(prefs['material']))}")
        if "color" in prefs:
            pref_lines.append(f"צבע מועדף: {', '.join(set(prefs['color']))}")
        if "occasion" in prefs:
            pref_lines.append(f"אירוע/הזדמנות: {', '.join(set(prefs['occasion']))}")
        if "recipient" in prefs:
            pref_lines.append(f"מקבל המתנה: {', '.join(set(prefs['recipient']))}")
        if "style" in prefs:
            pref_lines.append(f"סגנון: {', '.join(set(prefs['style']))}")
        if pref_lines:
            parts.append("העדפות הלקוח שנאספו מהשיחה:\n" + "\n".join(f"- {l}" for l in pref_lines))

    # 2. Reference resolution — user is pointing to a previous recommendation
    if is_reference_message(message):
        last_recs = extract_last_recommendations(history)
        if last_recs:
            parts.append(
                "הלקוח מתייחס למוצר שהומלץ קודם בשיחה. "
                "המוצרים שהוזכרו לאחרונה:\n" +
                "\n".join(f"- {n}" for n in last_recs) +
                "\nאם הלקוח בחר מוצר ספציפי, תן עליו הסבר מפורט: "
                "מדוע הוא מתאים, חומר, מחיר, ערך רגשי, התאמה למתנה. "
                "אל תמליץ על רשימה חדשה אלא אם הלקוח ביקש."
            )

    # 3. Already-recommended products — avoid repetition
    already = extract_already_recommended(history)
    if already:
        parts.append(
            "מוצרים שכבר הומלצו בשיחה זו (הימנע מלהמליץ עליהם שוב אלא אם הלקוח שאל עליהם במפורש):\n" +
            "\n".join(f"- {n}" for n in sorted(already))
        )

    # 4. Product catalog from semantic search
    if products:
        lines = []
        for p in products:
            stock = "במלאי" if p.get("inStock") else "אזל מהמלאי"
            image_note = "תמונה זמינה בדף המוצר" if p.get("imageUrl") else ""
            line = (
                f"- {p.get('name')} | מחיר: ₪{p.get('price')} | "
                f"קטגוריה: {p.get('category')} | חומר: {p.get('material')} | "
                f"צבע: {p.get('color')} | {stock}"
            )
            if image_note:
                line += f" | {image_note}"
            line += f"\n  תיאור: {p.get('description')}"
            lines.append(line)

        more_note = (
            "אם הלקוח ביקש 'עוד' או 'אחר' — המלץ רק על מוצרים שטרם הוזכרו בשיחה זו. "
            "אם הקטלוג מכיל מוצרים נוספים שלא הומלצו עדיין, הצג אותם. "
            "אל תאמר שאין עוד מוצרים אלא אם כל המוצרים ברשימה כבר הוזכרו.\n"
        )
        parts.append(
            "מוצרים רלוונטיים מהקטלוג (דורגו לפי התאמה לבקשה):\n"
            "המלץ רק מתוך רשימה זו. ציין שם ומחיר. הסבר בקצרה מדוע כל מוצר מתאים. "
            "הצג מגוון כשאפשר. סיים בשאלת המשך אחת.\n" +
            more_note +
            "\n".join(lines)
        )
    else:
        parts.append(
            "לא נמצאו מוצרים תואמים בקטלוג לפנייה זו. "
            "ציין זאת בצורה ברורה ללקוח והצע לו לנסח את הבקשה אחרת או לבחור קטגוריה."
        )

    return "\n\n".join(parts)


# ── Models ─────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: list = []
    products: list = []


class SearchRequest(BaseModel):
    query: str
    products: list = []
    top_k: int = 5
    min_score: float = 0.25  # products below this threshold are considered irrelevant


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ai_service is running"}


@app.post("/search")
def search(request: SearchRequest):
    if not request.products:
        return {"results": []}

    query_embedding = get_embedding(request.query)

    scored = []
    for product in request.products:
        text = product_to_text(product)
        product_embedding = get_embedding(text)
        score = cosine_similarity(query_embedding, product_embedding)
        if score >= request.min_score:
            scored.append({**product, "score": round(score, 4)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return {"results": scored[: request.top_k]}


@app.post("/chat")
def chat(request: ChatRequest):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += request.history

    context = build_context_message(request.message, request.products, request.history)
    messages.append({"role": "system", "content": context})
    messages.append({"role": "user", "content": request.message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )
    return {"reply": response.choices[0].message.content}

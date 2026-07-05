# AI Chatbot Semantic Search Service

This folder contains the standalone Python AI service for the Pandora project.

It exposes two endpoints:
- `POST /search` - ranks products by semantic relevance to a user query
- `POST /chat` - generates the final assistant reply using the ranked products and conversation history

## Requirements

- Python 3.10+ recommended
- An OpenAI API key

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in this folder with your OpenAI key:

```env
OPENAI_API_KEY=your_key_here
```

## Run

Start the service with Uvicorn:

```bash
uvicorn main:app --reload --port 8000
```

The service will be available at:

```text
http://127.0.0.1:8000
```

## Endpoints

### `POST /search`

Request body example:

```json
{
  "query": "אני רוצה תכשיט בהשראת הטבע",
  "products": [
    {
      "name": "טבעת פרח כסף",
      "description": "טבעת עדינה בהשראת עלי כותרת",
      "category": "Rings",
      "material": "כסף סטרלינג",
      "color": "כסף",
      "price": 300,
      "inStock": true,
      "imageUrl": null,
      "imageUrl2": null
    }
  ],
  "top_k": 5,
  "min_score": 0.25
}
```

Response example:

```json
{
  "results": []
}
```

### `POST /chat`

Request body example:

```json
{
  "message": "אני רוצה תכשיט בהשראת הטבע",
  "history": [],
  "products": []
}
```

## Notes

- The service uses embedding-based ranking plus conversation context.
- `main.py` includes a small in-memory embedding cache for repeated requests.
- `.env`, `venv/`, and `__pycache__/` are ignored by git.
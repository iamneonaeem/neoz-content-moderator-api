from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import requests
import logging

app = FastAPI(title="Neoz Content Moderator API")
logger = logging.getLogger(__name__)

# Hugging Face Inference API details for the same model
# You need to get a FREE API token from https://huggingface.co/settings/tokens
# For now, we'll use a mock. Replace with real token later.
HF_API_URL = "https://api-inference.huggingface.co/models/unitary/toxic-bert"
# Set your token as an environment variable named HF_TOKEN on Render
HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_TOKEN_HERE")

headers = {"Authorization": f"Bearer {HF_TOKEN}"}

def query_huggingface(payload):
    """Send request to Hugging Face Inference API."""
    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
        return response.json()
    except Exception as e:
        logger.error(f"Hugging Face API error: {e}")
        return None

class TextRequest(BaseModel):
    text: str
    api_key: str

@app.post("/moderate")
def moderate(request: TextRequest):
    if not request.api_key.startswith("neoz_"):
        raise HTTPException(status_code=402, detail="Invalid API key")

    # Try to get real results from Hugging Face
    hf_result = query_huggingface({"inputs": request.text})
    
    if hf_result and isinstance(hf_result, list):
        # Success: return the real AI results
        return {"input": request.text, "results": hf_result[0], "source": "huggingface-api"}
    else:
        # Fallback to mock data if API fails (for now)
        logger.warning("Using mock data. Set HF_TOKEN for real AI.")
        mock_results = [
            {"label": "toxic", "score": 0.05},
            {"label": "severe_toxic", "score": 0.01},
            {"label": "obscene", "score": 0.02},
            {"label": "threat", "score": 0.01},
            {"label": "insult", "score": 0.03},
            {"label": "identity_hate", "score": 0.01}
        ]
        aggressive_words = ["stupid", "hate", "idiot", "fight"]
        if any(word in request.text.lower() for word in aggressive_words):
            for item in mock_results:
                item["score"] = min(item["score"] + 0.5, 0.95)
        return {"input": request.text, "results": mock_results, "source": "mock"}

@app.get("/health")
def health():
    return {"status": "active", "service": "content-moderation"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

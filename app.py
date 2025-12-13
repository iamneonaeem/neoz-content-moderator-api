from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import requests
import logging

app = FastAPI(title="Neoz Content Moderator API")
logger = logging.getLogger(__name__)

# Hugging Face Inference API
HF_API_URL = "https://api-inference.huggingface.co/models/unitary/toxic-bert"
HF_TOKEN = os.getenv("HF_TOKEN")
logger.info(f"HF_TOKEN is set: {HF_TOKEN is not None}")  # This will appear in Render logs

headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

def query_huggingface(payload):
    """Send request to Hugging Face Inference API, handle model loading."""
    if not HF_TOKEN:
        logger.warning("No HF_TOKEN set. Using mock.")
        return None
    try:
        # First, try a normal request
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=45)
        logger.info(f"HF API Status: {response.status_code}")
        
        # If model is loading (status 503), it returns an 'estimated_time'
        if response.status_code == 503:
            estimate = response.json().get('estimated_time', 20)
            logger.info(f"Model loading. Waiting ~{estimate}s...")
            # Wait a bit longer than estimated, then retry once
            import time
            time.sleep(estimate + 5)
            response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
            logger.info(f"Retry Status: {response.status_code}")
        
        if response.status_code == 200:
            return response.json()
        else:
            logger.warning(f"HF API Error: {response.text}")
            return None
    except Exception as e:
        logger.error(f"Hugging Face API request failed: {e}")
        return None

class TextRequest(BaseModel):
    text: str
    api_key: str

@app.post("/moderate")
def moderate(request: TextRequest):
    if not request.api_key.startswith("neoz_"):
        raise HTTPException(status_code=402, detail="Invalid API key")

    # Try to get real results
    hf_result = query_huggingface({"inputs": request.text})
    
    if hf_result and isinstance(hf_result, list):
        return {"input": request.text, "results": hf_result[0], "source": "huggingface-api"}
    else:
        # Fallback to mock
        logger.warning("Falling back to mock data.")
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

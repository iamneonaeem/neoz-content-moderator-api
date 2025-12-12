from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Neoz Content Moderator API")

# Load the real AI model
model = pipeline("text-classification", model="unitary/toxic-bert")

class TextRequest(BaseModel):
    text: str
    api_key: str

@app.post("/moderate")
def moderate(request: TextRequest):
    """Check text for toxicity. Returns scores for 6 categories."""
    if not request.api_key.startswith("neoz_"):
        raise HTTPException(status_code=402, detail="Invalid API key")

    results = model(request.text)
    return {"input": request.text, "results": results, "model_used": "toxic-bert"}

@app.get("/health")
def health():
    return {"status": "active", "service": "content-moderation"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

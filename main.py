import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

app = FastAPI(
    title="AI API",
    description="Production AI API — summarize, chat, analyze",
    version="1.0.0"
)

# Allow requests from any frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# REQUEST/RESPONSE MODELS
# ============================================================

class SummarizeRequest(BaseModel):
    url: str
    max_length: int = 150

class ChatRequest(BaseModel):
    message: str
    system_prompt: str = "You are a helpful assistant. Be concise."

class SummarizeResponse(BaseModel):
    url: str
    summary: str
    word_count: int

class ChatResponse(BaseModel):
    message: str
    tokens_used: int

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/health")
async def health():
    """Check if API is running"""
    return {
        "status": "healthy",
        "version": "1.0.0"
    }

@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    """
    Fetch any URL and return an AI summary.
    Send: {"url": "https://example.com"}
    """
    
    # Step 1 — fetch the webpage
    try:
        async with httpx.AsyncClient(timeout=10) as client_http:
            response = await client_http.get(
                request.url,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            response.raise_for_status()
            raw_html = response.text
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=408,
            detail="URL took too long to respond"
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not fetch URL: {str(e)}"
        )
    
    # Step 2 — clean the HTML (basic)
    import re
    text = re.sub(r'<[^>]+>', ' ', raw_html)
    text = re.sub(r'\s+', ' ', text).strip()
    text = text[:3000]  # limit to first 3000 chars
    
    if len(text) < 50:
        raise HTTPException(
            status_code=422,
            detail="Page content too short to summarize"
        )
    
    # Step 3 — summarize with AI
    try:
        ai_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": f"Summarize the following webpage content in {request.max_length} words or less. Be concise and capture the main point."
                },
                {
                    "role": "user",
                    "content": f"URL: {request.url}\n\nContent: {text}"
                }
            ],
            temperature=0.3,
            max_tokens=300
        )
        
        summary = ai_response.choices[0].message.content.strip()
        
        return SummarizeResponse(
            url=request.url,
            summary=summary,
            word_count=len(summary.split())
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"AI summarization failed: {str(e)}"
        )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Simple stateless chat endpoint.
    Send: {"message": "your question here"}
    """
    
    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )
    
    if len(request.message) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Message too long. Max 1000 characters."
        )
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.message}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        return ChatResponse(
            message=response.choices[0].message.content.strip(),
            tokens_used=response.usage.total_tokens
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"AI chat failed: {str(e)}"
        )

# ============================================================
# ROOT
# ============================================================

@app.get("/")
async def root():
    return {
        "message": "AI API is running",
        "docs": "/docs",
        "endpoints": ["/health", "/summarize", "/chat"]
    }
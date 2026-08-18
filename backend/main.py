"""
FASTAPI BACKEND — main.py
==========================
What this does:
- Runs a web server (API) that the Streamlit UI talks to
- Exposes the endpoints your slides specify:
    POST /triage          → full pipeline on one ticket
    GET  /inbox           → returns pre-triaged tickets list
    POST /approve         → marks a ticket approved (saves to DB)
    POST /reject          → marks a ticket rejected
    GET  /health          → just to check if server is alive

Why FastAPI?
- It's fast, async, auto-generates API docs at /docs
- Separates the heavy ML models from the UI (Streamlit doesn't load models itself)
- Both Streamlit and any other client can call these endpoints

How it starts:
- When FastAPI starts, pipeline.py is imported → all models load once
- Then requests come in → pipeline.triage() is called per ticket
"""

import os
import json
import uuid
from datetime import datetime
from typing import Optional, List
from pathlib import Path

import requests
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load env vars regardless of which directory uvicorn is launched from.
# backend/.env takes precedence; the project-root .env fills in anything missing.
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# This import loads all models at startup
from pipeline import pipeline

app = FastAPI(
    title="SupportIQ API",
    description="AI-Powered Ticket Triage Backend",
    version="1.0.0",
)

# Allow Streamlit (running on different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Simple file-based storage (no Postgres needed for demo) ───────────────────
# In production you'd replace this with a real DB
APPROVED_PATH = Path(os.environ.get("DATA_DIR", "../data")) / "approved_tickets.json"
REJECTED_PATH = Path(os.environ.get("DATA_DIR", "../data")) / "rejected_tickets.json"
INBOX_PATH    = Path(os.environ.get("DATA_DIR", "../data")) / "inbox_data.csv"
TRIAGE_CACHE  = Path(os.environ.get("DATA_DIR", "../data")) / "triage_cache.json"


# ── Jira Configuration ────────────────────────────────────────────────────────
JIRA_SERVER = os.environ.get("JIRA_SERVER", "")
JIRA_USER = os.environ.get("JIRA_USER", "")
JIRA_API_TOKEN = os.environ.get("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY = os.environ.get("JIRA_PROJECT_KEY", "")

def create_jira_ticket(triage_result: dict) -> dict:
    """
    Creates a Jira ticket from triage results.
    Returns {"jira_key": "PROJ-123", "jira_url": "..."} on success.
    """
    if not all([JIRA_SERVER, JIRA_USER, JIRA_API_TOKEN, JIRA_PROJECT_KEY]):
        return {"error": "Jira credentials not configured"}
    
    # Map priority P1-P5 to Jira priority names
    priority_map = {
        "P1": "Highest",
        "P2": "High", 
        "P3": "Medium",
        "P4": "Low",
        "P5": "Lowest"
    }
    
    # Map issue type to the issue types that actually exist in the TRIAG
    # Jira Service Management project (Task, Incident, Service Request, Support, Epic, Subtask)
    issue_type_map = {
        "Bug": "Support",
        "Feature": "Service Request",
        "Task": "Task",
        "Incident": "Incident"
    }
    
    # Build description with AI insights
    description_parts = [
        f"*AI-Generated Summary:*",
        triage_result.get("summary", ""),
        "",
        f"*Root Cause Hypothesis:*",
        triage_result.get("root_cause_hypothesis", ""),
        "",
        f"*Original Description:*",
        triage_result.get("description", ""),
    ]
    
    # Add key details if present
    key_details = triage_result.get("key_details", {})
    if key_details:
        description_parts.append("")
        description_parts.append("*Key Details:*")
        for k, v in key_details.items():
            description_parts.append(f"• {k.replace('_', ' ').title()}: {v}")
    
    # Add entities if present
    entities = triage_result.get("entities", {})
    if entities:
        description_parts.append("")
        description_parts.append("*Extracted Entities:*")
        for entity_type, values in entities.items():
            description_parts.append(f"• {entity_type.title()}: {', '.join(values)}")
    
    description = "\n".join(description_parts)
    
    # Jira API payload - using Atlassian Document Format (ADF) for description
    # Convert plain text description to ADF format
    adf_description = {
        "type": "doc",
        "version": 1,
        "content": []
    }
    
    # Add each paragraph as a separate block
    for para in description.split("\n\n"):
        if para.strip():
            adf_description["content"].append({
                "type": "paragraph",
                "content": [{"type": "text", "text": para.strip()}]
            })
    
    payload = {
        "fields": {
            "project": {"key": JIRA_PROJECT_KEY},
            "summary": triage_result.get("title", "Untitled Ticket")[:255],  # Jira has 255 char limit
            "description": adf_description,
            "issuetype": {"name": issue_type_map.get(triage_result.get("issue_type", "Task"), "Task")},
        }
    }
    
    # Add priority only if it exists in your Jira (optional field)
    # Some Jira instances don't have priority or use different names
    # Comment this out if you get priority-related errors
    # payload["fields"]["priority"] = {"name": priority_map.get(triage_result.get("priority", "P3"), "Medium")}
    
    # Add labels (also optional)
    payload["fields"]["labels"] = [
        "ai-triaged",
        f"sla-{triage_result.get('sla_risk', 'medium').lower()}",
    ]
    
    # Make request to Jira
    try:
        response = requests.post(
            f"{JIRA_SERVER}/rest/api/3/issue",
            auth=(JIRA_USER, JIRA_API_TOKEN),
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        result = response.json()
        jira_key = result.get("key")
        return {
            "jira_key": jira_key,
            "jira_url": f"{JIRA_SERVER}/browse/{jira_key}",
            "success": True
        }
    except requests.exceptions.RequestException as e:
        print(f"[Jira Error] {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"[Jira Response] {e.response.text}")
        return {"error": str(e), "success": False}


def load_json_list(path: Path) -> list:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []

def save_json_list(path: Path, data: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


# ── Request/Response models ────────────────────────────────────────────────────

class TriageRequest(BaseModel):
    title: str
    description: str
    ticket_id: Optional[str] = None

class ApproveRequest(BaseModel):
    ticket_id: str
    triage_result: dict  # the full triage output
    reviewer_note: Optional[str] = ""

class RejectRequest(BaseModel):
    ticket_id: str
    reason: Optional[str] = ""


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Quick check that the server is running + which models are loaded."""
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "models": {
            "bert_classifier": "loaded" if pipeline.clf_model else "fallback",
            "xgboost": "loaded" if pipeline.priority_model else "fallback",
            "chromadb": f"loaded ({pipeline.chroma_collection.count():,} vectors)" if pipeline.chroma_collection else "not ready",
            "llm": "groq/openai-gpt-oss-120b" if pipeline.groq_client else "missing API key",
        }
    }


@app.post("/triage")
def triage_ticket(req: TriageRequest):
    """
    Core endpoint: runs the full AI pipeline on one ticket.
    Takes title + description, returns everything the dashboard needs.
    """
    try:
        result = pipeline.triage(req.title, req.description)
        if req.ticket_id:
            result["ticket_id"] = req.ticket_id
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/inbox")
def get_inbox(limit: int = 50):
    """
    Returns pre-triaged tickets for the inbox view.
    
    Strategy:
    - First time: reads inbox_data.csv, runs triage on first N, caches results
    - Subsequent calls: returns cached triage results
    
    This avoids re-running all models on every page refresh.
    """
    # Check cache first
    cache = load_json_list(TRIAGE_CACHE)
    if cache:
        return {"tickets": cache[:limit], "total": len(cache)}

    # No cache — load from CSV and triage a sample
    if not INBOX_PATH.exists():
        return {"tickets": [], "total": 0, "message": "inbox_data.csv not found"}

    df = pd.read_csv(INBOX_PATH).fillna("")
    sample = df.head(min(limit, 100))  # cap at 100 to keep startup fast

    triaged = []
    for i, row in sample.iterrows():
        title = str(row.get("key", f"TICKET-{i}"))
        description = str(row.get("description", ""))[:2000]
        if not description.strip():
            continue
        try:
            result = pipeline.triage(title, description)
            result["ticket_id"] = str(row.get("id", str(uuid.uuid4())))
            result["created"] = str(row.get("created", ""))
            result["project_name"] = str(row.get("project_name", "Unknown"))
            result["original_priority"] = str(row.get("priority", ""))
            triaged.append(result)
        except Exception as e:
            print(f"[Inbox] Error on row {i}: {e}")
            continue

    save_json_list(TRIAGE_CACHE, triaged)
    return {"tickets": triaged[:limit], "total": len(triaged)}


@app.delete("/inbox/cache")
def clear_cache():
    """Force re-triage of inbox tickets (clears cache)."""
    if TRIAGE_CACHE.exists():
        TRIAGE_CACHE.unlink()
    return {"message": "Cache cleared. Next /inbox call will re-triage."}


@app.post("/approve")
def approve_ticket(req: ApproveRequest):
    """
    Human approves a pre-triaged ticket.
    Saves it with 'approved' status + timestamp.
    Creates a Jira ticket if credentials are configured.
    """
    # Create Jira ticket
    jira_result = create_jira_ticket(req.triage_result)
    
    # Save approval record
    approved = load_json_list(APPROVED_PATH)
    record = {
        "ticket_id": req.ticket_id,
        "approved_at": datetime.utcnow().isoformat(),
        "reviewer_note": req.reviewer_note,
        "triage_result": req.triage_result,
        "status": "approved",
        "jira": jira_result  # includes jira_key, jira_url, or error
    }
    approved.append(record)
    save_json_list(APPROVED_PATH, approved)
    
    return {
        "status": "approved",
        "ticket_id": req.ticket_id,
        "jira": jira_result
    }


@app.post("/reject")
def reject_ticket(req: RejectRequest):
    """Human rejects a ticket — logged for audit trail."""
    rejected = load_json_list(REJECTED_PATH)
    record = {
        "ticket_id": req.ticket_id,
        "rejected_at": datetime.utcnow().isoformat(),
        "reason": req.reason,
        "status": "rejected",
    }
    rejected.append(record)
    save_json_list(REJECTED_PATH, rejected)
    return {"status": "rejected", "ticket_id": req.ticket_id}


@app.get("/approved")
def get_approved(limit: int = 50):
    """Returns all human-approved tickets."""
    approved = load_json_list(APPROVED_PATH)
    return {"tickets": approved[-limit:], "total": len(approved)}



@app.post("/inbox/add")
def add_to_inbox(req: TriageRequest):
    """
    Adds a manually triaged ticket to the inbox cache.
    This makes it show up in the Inbox view and Analytics.
    """
    try:
        # Run triage
        result = pipeline.triage(req.title, req.description)
        result["ticket_id"] = req.ticket_id or str(uuid.uuid4())
        result["created"] = datetime.utcnow().isoformat()
        result["project_name"] = "Manual Entry"
        result["original_priority"] = ""
        
        # Load existing cache
        cache = load_json_list(TRIAGE_CACHE)
        
        # Add new ticket to the front
        cache.insert(0, result)
        
        # Save back
        save_json_list(TRIAGE_CACHE, cache)
        
        return {"status": "added", "ticket": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
def get_stats():
    """Quick stats for the analytics view in Streamlit."""
    cache = load_json_list(TRIAGE_CACHE)
    approved = load_json_list(APPROVED_PATH)
    rejected = load_json_list(REJECTED_PATH)

    if not cache:
        return {"error": "No triaged tickets yet"}

    priorities = {}
    types = {}
    sla_risks = {}
    for t in cache:
        p = t.get("priority", "Unknown")
        tp = t.get("issue_type", "Unknown")
        sr = t.get("sla_risk", "Unknown")
        priorities[p] = priorities.get(p, 0) + 1
        types[tp] = types.get(tp, 0) + 1
        sla_risks[sr] = sla_risks.get(sr, 0) + 1

    return {
        "total_triaged": len(cache),
        "total_approved": len(approved),
        "total_rejected": len(rejected),
        "priority_distribution": priorities,
        "type_distribution": types,
        "sla_risk_distribution": sla_risks,
    }



@app.get("/stack")
def get_stack_status():
    """Returns which AI layers are loaded and active."""
    return {
        "layers": [
            {
                "id": 1,
                "name": "PostgreSQL · ChromaDB · Docker",
                "status": "active" if pipeline.chroma_collection else "inactive",
                "description": "Data storage and vector search"
            },
            {
                "id": 2,
                "name": "BERT Classifier · XGBoost",
                "status": "active" if pipeline.clf_model and pipeline.priority_model else "partial",
                "description": "ML models for classification"
            },
            {
                "id": 2,
                "name": "spaCy Entities · RAG",
                "status": "active",
                "description": "Entity extraction and retrieval"
            },
            {
                "id": 2,
                "name": "Llama 3.3-70B · Groq",
                "status": "active" if pipeline.groq_client else "inactive",
                "description": "LLM for summary generation"
            },
            {
                "id": 3,
                "name": "FastAPI · Streamlit · HITL",
                "status": "active",
                "description": "API and dashboard interface"
            },
        ],
        "bert_loaded": bool(pipeline.clf_model),
        "xgboost_loaded": bool(pipeline.priority_model),
        "chromadb_loaded": bool(pipeline.chroma_collection),
        "llm_loaded": bool(pipeline.groq_client),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

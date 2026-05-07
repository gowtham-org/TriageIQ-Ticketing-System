"""
BACKEND PIPELINE — pipeline.py
================================
What this does:
- This is the BRAIN of SupportIQ — runs on every new ticket
- Loads all 3 components at startup (once, not per request):
    1. BERT classifier (issue type)
    2. XGBoost models (priority + SLA)
    3. ChromaDB (similar past tickets)
- When a ticket comes in, runs all 3 in sequence, then calls Groq LLM
  to generate: summary, key details, suggested response

Think of this file as the pipeline your slides describe:
  Raw text → ML models → ChromaDB → LLM → structured output
"""

import os
import json
import pickle
import re
from typing import Optional
import numpy as np
from scipy.sparse import hstack, csr_matrix

import torch
from transformers import AutoTokenizer, DistilBertForSequenceClassification
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq

# ── Paths ─────────────────────────────────────────────────────────────────────
_BACKEND_DIR   = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR   = os.path.dirname(_BACKEND_DIR)
BASE_DIR       = _PROJECT_DIR
CLASSIFIER_DIR = os.path.join(_PROJECT_DIR, "models", "saved", "classifier")
PRIORITY_DIR   = os.path.join(_PROJECT_DIR, "models", "saved", "priority")
CHROMA_DIR     = os.path.join(_PROJECT_DIR, "chroma_store")

GROQ_API_KEY   = os.environ.get("GROQ_API_KEY", "")
COLLECTION_NAME = "jira_tickets"


class SupportIQPipeline:
    """
    Loads all models once at startup.
    Call .triage(title, description) to process any ticket.
    """

    def __init__(self):
        print("[Pipeline] Loading models...")
        self._load_classifier()
        self._load_priority_models()
        self._load_chroma()
        self._load_llm()
        print("[Pipeline] All models loaded. Ready.")

    # ── Model loaders ─────────────────────────────────────────────────────────

    def _load_classifier(self):
        model_config   = os.path.join(CLASSIFIER_DIR, "config.json")
        label_map_path = os.path.join(CLASSIFIER_DIR, "label_map.json")
        if not os.path.isfile(model_config) or not os.path.isfile(label_map_path):
            print("  WARNING: BERT not found - keyword fallback active")
            self.clf_tokenizer = None
            self.clf_model = None
            self.id2label = {0: "Bug", 1: "Feature", 2: "Task", 3: "Incident"}
            return
        try:
            print("  Loading BERT classifier...")
            self.clf_tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_DIR)
            self.clf_model = DistilBertForSequenceClassification.from_pretrained(CLASSIFIER_DIR)
            self.clf_model.eval()
            with open(label_map_path) as f:
                maps = json.load(f)
            self.id2label = {int(k): v for k, v in maps["id2label"].items()}
            print("  BERT classifier loaded OK")
        except Exception as e:
            print(f"  BERT failed ({e}) - keyword fallback active")
            self.clf_tokenizer = None
            self.clf_model = None
            self.id2label = {0: "Bug", 1: "Feature", 2: "Task", 3: "Incident"}

    def _load_priority_models(self):
        tfidf_path = os.path.join(PRIORITY_DIR, "tfidf.pkl")
        if not os.path.isfile(tfidf_path):
            print("  WARNING: XGBoost not found - rule-based fallback active")
            self.tfidf = None; self.priority_model = None
            self.sla_model = None; self.le_priority = None
            return
        try:
            print("  Loading XGBoost models...")
            with open(tfidf_path, "rb") as f:
                self.tfidf = pickle.load(f)
            with open(os.path.join(PRIORITY_DIR, "priority_model.pkl"), "rb") as f:
                self.priority_model = pickle.load(f)
            with open(os.path.join(PRIORITY_DIR, "sla_model.pkl"), "rb") as f:
                self.sla_model = pickle.load(f)
            with open(os.path.join(PRIORITY_DIR, "label_encoder.pkl"), "rb") as f:
                self.le_priority = pickle.load(f)
            print("  XGBoost models loaded OK")
        except Exception as e:
            print(f"  XGBoost failed ({e}) - rule-based fallback active")
            self.tfidf = None; self.priority_model = None
            self.sla_model = None; self.le_priority = None

    def _load_chroma(self):
        """Connect to ChromaDB. Skips gracefully if not yet populated."""
        try:
            print("  Connecting to ChromaDB...")
            embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            # Just try to get the collection directly - no list_collections
            self.chroma_collection = client.get_collection(
                name=COLLECTION_NAME,
                embedding_function=embedding_fn,
            )
            count = self.chroma_collection.count()
            print(f"  ChromaDB loaded: {count:,} vectors")
        except ValueError as e:
            # Collection doesn't exist
            print(f"  WARNING: ChromaDB collection '{COLLECTION_NAME}' not found - run 02_setup_chroma.py")
            self.chroma_collection = None
        except Exception as e:
            print(f"  ChromaDB failed: {e}")
            self.chroma_collection = None

    def _load_llm(self):
        """Initialize Groq client for LLaMA 3.3-70B"""
        print("  Connecting to Groq LLM...")
        self.groq_client = Groq(api_key=GROQ_API_KEY)

    # ── Core inference methods ────────────────────────────────────────────────

    def classify_issue_type(self, text: str) -> dict:
        """
        Run DistilBERT to predict issue type.
        Returns predicted label + confidence score.
        """
        enc = self.clf_tokenizer(
            text, truncation=True, padding="max_length",
            max_length=256, return_tensors="pt"
        )
        with torch.no_grad():
            logits = self.clf_model(**enc).logits
        probs = torch.softmax(logits, dim=1).squeeze().numpy()
        pred_id = int(np.argmax(probs))
        return {
            "issue_type": self.id2label[pred_id],
            "confidence": float(probs[pred_id]),
            "all_probs": {self.id2label[i]: float(p) for i, p in enumerate(probs)},
        }

    def predict_priority(self, text: str) -> dict:
        """
        Run XGBoost to predict priority + SLA breach probability.
        """
        text_feat = self.tfidf.transform([text])
        numeric = csr_matrix([[len(text), len(text.split())]])
        X = hstack([text_feat, numeric])

        priority_id = self.priority_model.predict(X)[0]
        priority_label = self.le_priority.inverse_transform([priority_id])[0]
        sla_breach_prob = float(self.sla_model.predict_proba(X)[0][1])

        return {
            "priority": priority_label,   # e.g. "P2"
            "sla_breach_probability": round(sla_breach_prob, 3),
            "sla_risk": "High" if sla_breach_prob > 0.6 else ("Medium" if sla_breach_prob > 0.3 else "Low"),
        }

    def retrieve_similar(self, text: str, n_results: int = 3) -> list:
        """
        Query ChromaDB for the top N most similar past resolved tickets.
        Returns empty list if ChromaDB not loaded.
        """
        if self.chroma_collection is None:
            return []  # ChromaDB not ready yet
        
        results = self.chroma_collection.query(
            query_texts=[text],
            n_results=n_results,
        )
        similar = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            similar.append({
                "text": doc[:500],
                "priority": meta.get("priority", ""),
                "issue_type": meta.get("issue_type", ""),
                "project_name": meta.get("project_name", ""),
                "resolution": meta.get("resolution", ""),
                "key": meta.get("key", ""),
            })
        return similar

    def extract_entities(self, text: str) -> dict:
        """
        Simple rule-based entity extraction.
        Pulls out version numbers, error codes, component names.
        (Replaces a full NLP pipeline — good enough for demo, as per slides)
        """
        entities = {}

        # Version numbers like 1.2.3, v2.0, 2.x
        versions = re.findall(r'\bv?(\d+\.\d+(?:\.\d+)?)\b', text)
        if versions:
            entities["versions"] = list(set(versions[:3]))

        # Error codes / HTTP codes
        error_codes = re.findall(r'\b(error[-_\s]?\d+|[A-Z]{2,10}-\d+|HTTP[-_\s]?\d{3}|[45]\d\d)\b', text, re.I)
        if error_codes:
            entities["error_codes"] = list(set(error_codes[:3]))

        # Stack trace classes (com.something.SomethingException)
        exceptions = re.findall(r'([A-Z][a-zA-Z]+Exception|[A-Z][a-zA-Z]+Error)', text)
        if exceptions:
            entities["exceptions"] = list(set(exceptions[:3]))

        # Component names (words that look like system components)
        components = re.findall(r'\b(api|database|db|auth|login|payment|cache|queue|webhook|oauth|jwt|s3|redis|kafka)\b', text, re.I)
        if components:
            entities["components"] = list(set([c.upper() for c in components[:5]]))

        return entities

    def generate_llm_output(
        self,
        title: str,
        description: str,
        issue_type: str,
        priority: str,
        sla_risk: str,
        similar_tickets: list,
        entities: dict,
    ) -> dict:
        """
        Calls Groq LLaMA 3.3-70B to generate:
        - 3-sentence summary of the ticket
        - Key details (structured)
        - Suggested response to send back to the reporter

        The prompt includes ML predictions + similar past tickets as context.
        This is the RAG step from your slides.
        """
        # Build context from similar tickets
        similar_ctx = ""
        for i, t in enumerate(similar_tickets, 1):
            similar_ctx += f"\n[Past Ticket {i}] ({t['project_name']}, {t['priority']})\n{t['text'][:300]}\nResolution: {t['resolution'][:200]}\n"

        system_prompt = """You are SupportIQ, an AI assistant for IT ticket triage.
Given a support ticket and context from similar past tickets, you must respond in valid JSON only.
No extra text before or after the JSON.

Your JSON must have exactly these keys:
{
  "summary": "2-3 sentence plain English summary of the issue",
  "root_cause_hypothesis": "Your best guess at the root cause based on the description",
  "key_details": {
    "affected_component": "...",
    "impact_scope": "...",
    "urgency_reason": "..."
  },
  "clarifying_questions": ["question 1", "question 2"],
  "suggested_response": "Professional response to send to the ticket reporter"
}"""

        user_prompt = f"""TICKET:
Title: {title}
Description: {description[:1500]}

PREDICTED CLASSIFICATION:
- Issue Type: {issue_type}
- Priority: {priority}
- SLA Risk: {sla_risk}
- Extracted Entities: {json.dumps(entities)}

SIMILAR PAST TICKETS (for context):
{similar_ctx}

Generate your triage output as JSON now."""

        try:
            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,   # low temp = more consistent, structured output
                max_tokens=800,
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown fences if present
            raw = re.sub(r"^```json\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)
        except Exception as e:
            print(f"[LLM Error] {e}")
            return {
                "summary": f"Ticket about: {title}. Please review description manually.",
                "root_cause_hypothesis": "Unable to determine — LLM unavailable.",
                "key_details": {
                    "affected_component": ", ".join(entities.get("components", ["Unknown"])),
                    "impact_scope": "Unknown",
                    "urgency_reason": f"Priority {priority}, SLA Risk: {sla_risk}",
                },
                "clarifying_questions": ["Can you provide steps to reproduce?", "What environment is affected?"],
                "suggested_response": f"Thank you for submitting this ticket. We have classified it as {issue_type} with {priority} priority. Our team will review and respond shortly.",
            }

    # ── Main triage entrypoint ────────────────────────────────────────────────

    def triage(self, title: str, description: str) -> dict:
        """
        Full pipeline: text in → structured triage output.
        Called by FastAPI on every ticket.
        """
        full_text = f"{title} {description}"

        # Run in sequence (could parallelize, but sequential is simpler + debuggable)
        issue_type_result  = self.classify_issue_type(full_text)
        priority_result    = self.predict_priority(full_text)
        similar_tickets    = self.retrieve_similar(full_text)
        entities           = self.extract_entities(description)

        llm_output = self.generate_llm_output(
            title=title,
            description=description,
            issue_type=issue_type_result["issue_type"],
            priority=priority_result["priority"],
            sla_risk=priority_result["sla_risk"],
            similar_tickets=similar_tickets,
            entities=entities,
        )

        return {
            "title": title,
            "description": description,
            "issue_type": issue_type_result["issue_type"],
            "issue_type_confidence": issue_type_result["confidence"],
            "issue_type_breakdown": issue_type_result["all_probs"],
            "priority": priority_result["priority"],
            "sla_breach_probability": priority_result["sla_breach_probability"],
            "sla_risk": priority_result["sla_risk"],
            "entities": entities,
            "similar_tickets": similar_tickets,
            "summary": llm_output.get("summary", ""),
            "root_cause_hypothesis": llm_output.get("root_cause_hypothesis", ""),
            "key_details": llm_output.get("key_details", {}),
            "clarifying_questions": llm_output.get("clarifying_questions", []),
            "suggested_response": llm_output.get("suggested_response", ""),
        }


# Singleton — loaded once when the module is imported
pipeline = SupportIQPipeline()

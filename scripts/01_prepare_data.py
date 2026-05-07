"""
STEP 1 — DATA PREPARATION
==========================
What this does:
- Loads your jira_issues.csv
- Cleans up messy/empty descriptions
- Maps priority labels (Major/Minor/Critical/Blocker/Trivial) → P1 to P5
  because your models need numeric-ish labels, not Jira's words
- Derives issue_type (Bug/Feature/Task/Incident) from description keywords
  because your dataset doesn't have this column — we create it
- Splits into two outputs:
    • chroma_data.csv  → resolved tickets only, loaded into ChromaDB as "past knowledge"
    • train_data.csv   → labeled data for BERT + XGBoost training
    • inbox_data.csv   → sample of tickets to simulate "incoming" tickets in the dashboard

Run this FIRST before anything else.
"""

import pandas as pd
import re
import os

RAW_CSV = os.path.join(os.path.dirname(__file__), "../data/jira_issues.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "../data")

# ── Priority mapping ─────────────────────────────────────────────────────────
# Jira uses words, we map to P1-P5 for XGBoost and display
PRIORITY_MAP = {
    "blocker":  "P1",
    "critical": "P2",
    "major":    "P3",
    "minor":    "P4",
    "trivial":  "P5",
}

# ── Issue type rules ─────────────────────────────────────────────────────────
# We derive issue type from keywords in the title/description
# This is a heuristic — good enough for training purposes
BUG_KEYWORDS = [
    "error", "fail", "crash", "exception", "broken", "bug", "defect",
    "npe", "nullpointer", "stacktrace", "regression", "wrong", "incorrect",
    "not working", "doesn't work", "unable to", "cannot", "fix"
]
FEATURE_KEYWORDS = [
    "add", "support", "implement", "feature", "enhancement", "improve",
    "request", "new", "allow", "provide", "extend", "introduce"
]
TASK_KEYWORDS = [
    "update", "upgrade", "migrate", "refactor", "cleanup", "clean up",
    "rename", "move", "document", "test", "review", "release", "bump"
]
INCIDENT_KEYWORDS = [
    "outage", "down", "unavailable", "service", "incident", "degraded",
    "slow", "timeout", "performance", "latency", "memory leak", "cpu"
]


def derive_issue_type(text: str) -> str:
    """
    Simple keyword matching to label issue type.
    Order matters — incident > bug > feature > task > unknown
    """
    text_lower = str(text).lower()
    if any(kw in text_lower for kw in INCIDENT_KEYWORDS):
        return "Incident"
    if any(kw in text_lower for kw in BUG_KEYWORDS):
        return "Bug"
    if any(kw in text_lower for kw in FEATURE_KEYWORDS):
        return "Feature"
    if any(kw in text_lower for kw in TASK_KEYWORDS):
        return "Task"
    return "Bug"  # default — most common in Jira datasets


def clean_text(text: str) -> str:
    """Remove HTML tags, extra whitespace, and very short noise."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)        # strip HTML
    text = re.sub(r"\{[^}]+\}", " ", text)       # strip Jira macros like {code}
    text = re.sub(r"http\S+", "[URL]", text)     # replace URLs
    text = re.sub(r"\s+", " ", text).strip()     # collapse whitespace
    return text


def main():
    print("Loading CSV...")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    print(f"  Loaded {len(df):,} rows, columns: {list(df.columns)}")

    # ── Basic cleaning ────────────────────────────────────────────────────────
    # Drop rows with no description — can't do anything without text
    df = df.dropna(subset=["description"])
    df["description"] = df["description"].apply(clean_text)
    df = df[df["description"].str.len() > 30]   # drop very short descriptions
    print(f"  After cleaning: {len(df):,} rows")

    # ── Priority mapping ──────────────────────────────────────────────────────
    df["priority_clean"] = (
        df["priority"].str.strip().str.lower()
        .map(PRIORITY_MAP)
        .fillna("P3")   # default to Major/P3 if unknown
    )

    # ── Issue type derivation ─────────────────────────────────────────────────
    df["issue_type"] = df["description"].apply(derive_issue_type)

    # ── SLA feature: days to resolve ─────────────────────────────────────────
    # Used by XGBoost to learn urgency patterns
    df["created"] = pd.to_datetime(df["created"], errors="coerce", utc=True)
    df["resolved"] = pd.to_datetime(df["resolved"], errors="coerce", utc=True)
    df["days_to_resolve"] = (
        (df["resolved"] - df["created"]).dt.total_seconds() / 86400
    ).clip(lower=0)

    # SLA breach: P1 > 1 day breach, P2 > 3 days, P3 > 7 days, else no breach
    SLA_THRESHOLDS = {"P1": 1, "P2": 3, "P3": 7, "P4": 14, "P5": 30}
    def sla_breach(row):
        if pd.isna(row["days_to_resolve"]):
            return 0
        threshold = SLA_THRESHOLDS.get(row["priority_clean"], 7)
        return 1 if row["days_to_resolve"] > threshold else 0
    df["sla_breach"] = df.apply(sla_breach, axis=1)

    # ── Keep only the columns we actually need downstream ────────────────────
    keep_cols = [
        "id", "key", "description", "priority", "priority_clean",
        "issue_type", "project_name", "repositoryname",
        "resolution", "created", "resolved",
        "days_to_resolve", "sla_breach"
    ]
    # Only keep columns that exist in the CSV
    keep_cols = [c for c in keep_cols if c in df.columns or c in [
        "priority_clean", "issue_type", "days_to_resolve", "sla_breach"
    ]]
    df = df[[c for c in keep_cols if c in df.columns]]

    # ── Split 1: ChromaDB data — resolved tickets only ────────────────────────
    # We only load tickets that were actually resolved so ChromaDB
    # has real "solved" examples to retrieve from
    resolved_mask = df["resolution"].notna() & (df["resolution"].str.lower() != "unresolved")
    chroma_df = df[resolved_mask].sample(
        n=min(10000, resolved_mask.sum()), random_state=42
    ).reset_index(drop=True)
    chroma_df.to_csv(f"{OUT_DIR}/chroma_data.csv", index=False)
    print(f"  ChromaDB data: {len(chroma_df):,} resolved tickets")

    # ── Split 2: Training data ────────────────────────────────────────────────
    # Use a balanced sample for training (cap at 20k to keep training fast)
    train_df = df.sample(n=min(20000, len(df)), random_state=42).reset_index(drop=True)
    train_df.to_csv(f"{OUT_DIR}/train_data.csv", index=False)
    print(f"  Training data: {len(train_df):,} tickets")

    # ── Split 3: Inbox simulation data ───────────────────────────────────────
    # These are tickets the dashboard will show as "incoming" to triage
    inbox_df = df[~df.index.isin(train_df.index)].sample(
        n=min(500, len(df) - len(train_df)), random_state=99
    ).reset_index(drop=True)
    inbox_df.to_csv(f"{OUT_DIR}/inbox_data.csv", index=False)
    print(f"  Inbox simulation data: {len(inbox_df):,} tickets")

    print("\nDone! Files saved to data/")
    print("  chroma_data.csv  → for ChromaDB")
    print("  train_data.csv   → for BERT + XGBoost training")
    print("  inbox_data.csv   → for dashboard demo")


if __name__ == "__main__":
    main()

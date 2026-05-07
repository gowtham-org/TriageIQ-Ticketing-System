"""
STREAMLIT DASHBOARD — app.py
=============================
"""

import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ── Config ─────────────────────────────────────────────────────────────────────
import os
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="SupportIQ Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .priority-P1 { color: #ef4444; font-weight: bold; }
    .priority-P2 { color: #f97316; font-weight: bold; }
    .priority-P3 { color: #eab308; font-weight: bold; }
    .priority-P4 { color: #22c55e; font-weight: bold; }
    .priority-P5 { color: #6b7280; font-weight: bold; }
    .stButton > button { border-radius: 6px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def priority_color(p: str) -> str:
    return {"P1": "🔴", "P2": "🟠", "P3": "🟡", "P4": "🟢", "P5": "⚪"}.get(p, "⚪")

def sla_color(risk: str) -> str:
    return {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪")

def type_emoji(t: str) -> str:
    return {"Bug": "🐛", "Feature": "✨", "Task": "📋", "Incident": "🚨"}.get(t, "📌")

def call_api(method: str, endpoint: str, data: dict = None) -> dict:
    url = f"{BACKEND_URL}{endpoint}"
    try:
        if method == "GET":
            r = requests.get(url, params=data, timeout=120)
        else:
            r = requests.post(url, json=data, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to backend at {BACKEND_URL}. Is it running?")
        return {}
    except Exception as e:
        st.error(f"API error: {e}")
        return {}

# ── Session state init ─────────────────────────────────────────────────────────
if "selected_ticket" not in st.session_state:
    st.session_state.selected_ticket = None
if "inbox_tickets" not in st.session_state:
    st.session_state.inbox_tickets = None

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 SupportIQ")
    st.markdown("*AI-Powered Ticket Triage*")
    st.divider()
    page = st.radio("Navigation", ["📥 Inbox", "🔍 Triage a Ticket", "📊 Analytics"], index=0)
    st.divider()
    health = call_api("GET", "/health")
    if health.get("status") == "ok":
        st.success("Backend: Online ✓")
    else:
        st.error("Backend: Offline ✗")

# ══════════════════════════════════════════════════════════════════════════════
# INBOX PAGE
# ══════════════════════════════════════════════════════════════════════════════
if page == "📥 Inbox":
    st.title("📥 Support Ticket Inbox")
    
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔄 Refresh"):
            call_api("DELETE", "/inbox/cache")
            st.session_state.inbox_tickets = None
            st.rerun()
    
    if st.session_state.inbox_tickets is None:
        with st.spinner("Loading tickets..."):
            result = call_api("GET", "/inbox", {"limit": 50})
            if result:
                st.session_state.inbox_tickets = result.get("tickets", [])
    
    tickets = st.session_state.inbox_tickets or []
    
    if tickets:
        total = len(tickets)
        p1_p2 = sum(1 for t in tickets if t.get("priority") in ["P1", "P2"])
        high_sla = sum(1 for t in tickets if t.get("sla_risk") == "High")
        bugs = sum(1 for t in tickets if t.get("issue_type") == "Bug")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total", total)
        m2.metric("P1/P2", p1_p2)
        m3.metric("High SLA", high_sla)
        m4.metric("Bugs", bugs)
        st.divider()
        
        # Ticket list
        for i, ticket in enumerate(tickets[:20]):  # Show first 20
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 1, 1])
            with c1:
                st.markdown(f"**{ticket.get('title', 'Unknown')[:60]}**")
            with c2:
                st.markdown(f"{priority_color(ticket.get('priority', '?'))} **{ticket.get('priority', '?')}**")
            with c3:
                st.markdown(f"{type_emoji(ticket.get('issue_type', '?'))} {ticket.get('issue_type', '?')}")
            with c4:
                st.markdown(f"{sla_color(ticket.get('sla_risk', '?'))} {ticket.get('sla_risk', '?')}")
            with c5:
                if st.button("View", key=f"view_{i}"):
                    st.session_state.selected_ticket = ticket
                    st.rerun()
            st.markdown("---")
        
        # Show detail if selected
        if st.session_state.selected_ticket:
            st.divider()
            ticket = st.session_state.selected_ticket
            st.subheader(f"🔍 {ticket.get('title', 'Unknown')}")
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Type", f"{type_emoji(ticket.get('issue_type'))} {ticket.get('issue_type')}")
            m2.metric("Priority", f"{priority_color(ticket.get('priority'))} {ticket.get('priority')}")
            m3.metric("SLA Risk", f"{sla_color(ticket.get('sla_risk'))} {ticket.get('sla_risk')}")
            
            st.divider()
            st.markdown("### 📝 AI Summary")
            st.info(ticket.get("summary", "No summary"))
            
            st.markdown("### 🔎 Root Cause")
            st.warning(ticket.get("root_cause_hypothesis", "Unknown"))
            
            st.markdown("### 💬 Suggested Response")
            response = st.text_area("Edit before approving:", ticket.get("suggested_response", ""), height=150)
            
            st.divider()
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                if st.button("✅ Approve", type="primary", use_container_width=True):
                    ticket["suggested_response"] = response
                    result = call_api("POST", "/approve", {
                        "ticket_id": ticket.get("ticket_id"),
                        "triage_result": ticket,
                        "reviewer_note": f"Approved at {datetime.utcnow().isoformat()}"
                    })
                    if result.get("status") == "approved":
                        st.success("✓ Approved!")
                        st.balloons()
                        jira = result.get("jira", {})
                        if jira.get("success"):
                            st.success(f"🎫 Jira: **{jira['jira_key']}**")
                            st.markdown(f"[Open →]({jira['jira_url']})")
                        elif jira.get("error"):
                            st.warning(f"⚠ Jira failed: {jira['error']}")
                    st.session_state.selected_ticket = None
                    st.rerun()
            with ac2:
                if st.button("❌ Reject", use_container_width=True):
                    call_api("POST", "/reject", {"ticket_id": ticket.get("ticket_id"), "reason": "Manual reject"})
                    st.session_state.selected_ticket = None
                    st.rerun()
            with ac3:
                if st.button("← Back", use_container_width=True):
                    st.session_state.selected_ticket = None
                    st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TRIAGE PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Triage a Ticket":
    st.title("🔍 Triage a New Ticket")
    title = st.text_input("Title")
    desc = st.text_area("Description", height=200)
    
    if st.button("🚀 Run AI Triage", type="primary"):
        if title and desc:
            with st.spinner("Running AI..."):
                result = call_api("POST", "/triage", {"title": title, "description": desc})
                if result:
                    st.success("✓ Triage Complete!")
                    st.session_state.selected_ticket = result
                    st.rerun()
    
    # Show detail view if triaged
    if st.session_state.selected_ticket and page == "🔍 Triage a Ticket":
        st.divider()
        ticket = st.session_state.selected_ticket
        st.subheader(f"🔍 Analysis: {ticket.get('title', 'Unknown')}")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Type", f"{type_emoji(ticket.get('issue_type'))} {ticket.get('issue_type')}")
        m2.metric("Priority", f"{priority_color(ticket.get('priority'))} {ticket.get('priority')}")
        m3.metric("SLA Risk", f"{sla_color(ticket.get('sla_risk'))} {ticket.get('sla_risk')}")
        
        st.divider()
        st.markdown("### 📝 AI Summary")
        st.info(ticket.get("summary", "No summary"))
        
        st.markdown("### 🔎 Root Cause Hypothesis")
        st.warning(ticket.get("root_cause_hypothesis", "Unknown"))
        
        st.markdown("### 💬 Suggested Response")
        response = st.text_area("Edit before approving:", ticket.get("suggested_response", ""), height=150, key="triage_response")
        
        st.divider()
        st.markdown("### ✅ Actions")
        ac1, ac2 = st.columns(2)
        with ac1:
            if st.button("✅ Approve & Create Jira", type="primary", use_container_width=True):
                # First add to inbox
                ticket["suggested_response"] = response
                inbox_result = call_api("POST", "/inbox/add", {"title": ticket.get("title"), "description": ticket.get("description")})
                if inbox_result.get("status") == "added":
                    # Now approve it
                    ticket_id = inbox_result["ticket"]["ticket_id"]
                    approve_result = call_api("POST", "/approve", {
                        "ticket_id": ticket_id,
                        "triage_result": inbox_result["ticket"],
                        "reviewer_note": f"Manual triage approved at {datetime.utcnow().isoformat()}"
                    })
                    if approve_result.get("status") == "approved":
                        st.success("✓ Ticket approved!")
                        st.balloons()
                        jira = approve_result.get("jira", {})
                        if jira.get("success"):
                            st.success(f"🎫 Jira ticket created: **{jira['jira_key']}**")
                            st.markdown(f"[Open in Jira →]({jira['jira_url']})")
                        elif jira.get("error"):
                            st.warning(f"⚠ Jira creation failed: {jira['error']}")
                st.session_state.selected_ticket = None
                st.rerun()
        with ac2:
            if st.button("← Clear", use_container_width=True):
                st.session_state.selected_ticket = None
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.title("📊 Analytics")
    stats = call_api("GET", "/stats")
    if "error" not in stats:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Triaged", stats.get("total_triaged", 0))
        m2.metric("Approved", stats.get("total_approved", 0))
        m3.metric("Rejected", stats.get("total_rejected", 0))

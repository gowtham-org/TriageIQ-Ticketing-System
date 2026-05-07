# TriageIQ - AI-Powered IT Ticket Triage System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![AI](https://img.shields.io/badge/AI-BERT%20%7C%20XGBoost%20%7C%20LLaMA-orange)

**Intelligent IT ticket classification and prioritization using multi-model AI pipeline**

[Quick Start](#-quick-start) • [Features](#-what-it-does) • [Usage](#-usage) • [Tech Stack](#-tech-stack)

</div>

---

## 📸 Screenshots

### Dashboard - Inbox View
![Dashboard Inbox](https://raw.githubusercontent.com/gowtham-org/TraigeIQ-Ticketing-System/master/docs/images/dashboard.png)

*AI-powered inbox showing 50 pre-triaged tickets with priority, type, and SLA risk indicators*

### Jira Integration
![Jira Ticket](https://raw.githubusercontent.com/gowtham-org/TraigeIQ-Ticketing-System/master/docs/images/jira-ticket.png)

*Automatically created Jira ticket with AI-generated summary, root cause, and key details*

---

## 🎯 What It Does

✅ **Classifies tickets** into Bug/Feature/Task/Incident with **98% accuracy**  
✅ **Predicts priority** (P1-P5) and **SLA breach risk**  
✅ **Finds similar past tickets** using semantic vector search  
✅ **Generates AI summaries**, root cause analysis, and suggested responses  
✅ **Creates Jira tickets** automatically with all AI insights  

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- 4GB RAM minimum (8GB recommended)
- Internet connection (for API calls)

### Installation (5 minutes)

```bash
# 1. Clone repository
git clone https://github.com/gowtham-org/TraigeIQ-Ticketing-System.git
cd TraigeIQ-Ticketing-System/supportiq/supportiq

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt

# 4. Setup credentials
cp .env.example .env
nano .env  # Add your API keys (see below)

# 5. Download dataset
# Place your Jira CSV dataset at: data/jira_issues.csv

# 6. Train models (one-time, ~30 minutes)
python scripts/01_prepare_data.py      # Prepare data splits
python scripts/02_setup_chroma.py      # Embed 10k tickets
python scripts/03_train_classifier.py  # Train BERT (15 min)
python scripts/04_train_priority.py    # Train XGBoost (5 min)
```

### Get API Keys

**Groq API Key** (Required - Free):
1. Visit [https://console.groq.com](https://console.groq.com)
2. Sign up and create API key
3. Copy key to `.env` file

**Jira Credentials** (Optional - for ticket creation):
1. **Server**: `https://your-domain.atlassian.net`
2. **User**: Your Jira email
3. **Token**: Generate at [https://id.atlassian.com/manage-profile/security/api-tokens](https://id.atlassian.com/manage-profile/security/api-tokens)
4. **Project Key**: Find in Jira (e.g., "KAN", "SUP")

**Edit `.env` file:**
```bash
GROQ_API_KEY=gsk_your_actual_key_here
JIRA_SERVER=https://your-domain.atlassian.net
JIRA_USER=your-email@example.com
JIRA_API_TOKEN=your_jira_token_here
JIRA_PROJECT_KEY=KAN
```

### Run Application

**Terminal 1 - Start Backend:**
```bash
cd backend
source ../.env  # Load credentials
uvicorn main:app --port 8000
```

**Terminal 2 - Start Frontend:**
```bash
cd frontend
BACKEND_URL=http://localhost:8000 streamlit run app.py
```

**Open Dashboard:** http://localhost:8501

---

## 💡 Usage

### 1️⃣ Inbox View (Pre-Triaged Tickets)

1. Navigate to **"📥 Inbox"** tab
2. See 50 tickets automatically triaged by AI
3. **Metrics displayed:**
   - Total tickets, P1/P2 critical count
   - High SLA risk count, Bug count
4. Click **"View"** on any ticket to see:
   - AI summary (3 sentences)
   - Root cause hypothesis
   - Key details (component, impact, urgency)
   - Suggested response
   - Similar past tickets
5. Click **"✅ Approve"** to create Jira ticket

**Result:** Jira ticket created with AI insights in description

### 2️⃣ Manual Triage (New Tickets)

1. Navigate to **"🔍 Triage a Ticket"** tab
2. Enter ticket **Title** and **Description**
3. Click **"🚀 Run AI Triage"**
4. Review complete AI analysis:
   - Issue type with confidence score
   - Priority level (P1-P5)
   - SLA breach probability
   - AI-generated summary and root cause
5. Edit suggested response if needed
6. Click **"✅ Approve & Create Jira"**

**Result:** Ticket saved to inbox AND Jira ticket created

### 3️⃣ Analytics Dashboard

1. Navigate to **"📊 Analytics"** tab
2. View charts:
   - **Priority distribution** (pie chart)
   - **Issue type breakdown** (bar chart)
   - **SLA risk levels** (pie chart)
3. See table of recently approved tickets

---
---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Classification** | BERT (DistilBERT) | Issue type detection (Bug/Feature/Task/Incident) |
| **Priority** | XGBoost | P1-P5 classification + SLA breach prediction |
| **Search** | ChromaDB | Semantic similarity search across 10k tickets |
| **Generation** | Groq LLaMA 3.3-70B | AI summaries, root cause, responses |
| **Backend** | FastAPI | High-performance REST API |
| **Frontend** | Streamlit | Interactive dashboard |
| **Integration** | Jira API | Automatic ticket creation |

---
---

## 🔌 API Endpoints

All endpoints documented at: **http://localhost:8000/docs**

### Core Endpoints

**POST `/triage`** - Run AI pipeline on single ticket
```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Login fails with 500 error",
    "description": "Users cannot log in after v2.3 deploy"
  }'
```

**GET `/inbox`** - Get pre-triaged tickets
```bash
curl http://localhost:8000/inbox?limit=50
```

**POST `/approve`** - Approve and create Jira ticket
```bash
curl -X POST http://localhost:8000/approve \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "abc123",
    "triage_result": {...},
    "reviewer_note": "Approved"
  }'
```

**GET `/stats`** - Analytics data
```bash
curl http://localhost:8000/stats
```

---

## 🔧 Troubleshooting

### Models Not Loading

**Error:** `BERT failed - keyword fallback active`

**Solution:**
```bash
python scripts/03_train_classifier.py
```

### ChromaDB Empty

**Error:** `ChromaDB collection not found`

**Solution:**
```bash
python scripts/02_setup_chroma.py
```

### Jira Integration Failing

**Error:** `400 Bad Request` when creating tickets

**Solutions:**
1. Verify credentials in `.env` are correct
2. Check project key exists in your Jira instance
3. Verify issue types (Task, Bug) exist in project:
```bash
curl -u "email:token" \
  "https://your-domain.atlassian.net/rest/api/3/issue/createmeta?projectKeys=YOUR-KEY"
```

### Groq API Errors

**Error:** `Invalid API key`

**Solution:** Verify `GROQ_API_KEY` in `.env` is correct. Get a new one at [https://console.groq.com](https://console.groq.com)

---

## 📊 Model Performance

| Model | Task | Accuracy | Details |
|-------|------|----------|---------|
| BERT Classifier | Issue Type | **98.2%** | F1-score: 0.97 |
| XGBoost Priority | P1-P5 Classification | **86%** | F1-score: 0.89 |
| XGBoost SLA | Breach Prediction | **85%** | AUC-ROC: 0.85 |
| ChromaDB | Semantic Search | <100ms | Top-3 results |

---

---

## 📄 License

Academic project for educational purposes only.

---

## 🙏 Acknowledgments

- **Dataset:** Kaggle - Jira Issue Reports (701k tickets)
- **Models:** Google (DistilBERT), XGBoost, Sentence Transformers, Meta (LLaMA)
- **Tools:** HuggingFace, FastAPI, Streamlit, ChromaDB, Groq

---

<div align="center">

**⭐ Star this repo if you found it helpful! ⭐**

[Report Bug](https://github.com/gowtham-org/TraigeIQ-Ticketing-System/issues) • [Request Feature](https://github.com/gowtham-org/TraigeIQ-Ticketing-System/issues)

</div>

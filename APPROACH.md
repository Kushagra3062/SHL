# APPROACH: SHL Assessment Recommender Service

## Architecture Overview

The SHL Assessment Recommender is a production-ready, stateless FastAPI service designed to recommend SHL assessments based on a multi-turn conversation. The system relies entirely on a provided SHL catalog database (`data/processed/catalog.db`) and a pre-computed FAISS vector index (`data/processed/faiss_index.bin`) to ensure all facts and recommendations are strictly grounded in real SHL data.

### 1. Multi-Provider Fallback Strategy (High Availability)
To ensure robust uptime and handle provider rate limits during rapid API calls (e.g., evaluation harnesses), the service implements a resilient LLM provider fallback chain:
- **Primary:** Groq `llama-3.3-70b-versatile` (fast, capable)
- **Secondary:** Groq `llama-3.1-8b-instant` (very fast, smaller model)
- **Tertiary:** OpenAI `gpt-4o-mini`
- **Fallback:** Google Gemini `gemini-2.0-flash`
This ensures that the strict "2 LLM calls per turn" limit executes successfully even if one provider encounters temporary rate limits (429s).

### 2. Stateless Conversation Processing
The API endpoint (`/chat`) accepts the full conversation history on every request. State is reconstructed deterministically using rule-based parsing:
- **`state.py`:** Computes the current user turn, checks for prior shortlists (via embedded `<!--RECS:...-->` markers or markdown tables), and counts clarifying questions to enforce a recommendation if the agent has asked too many questions consecutively (`clarify_count >= 2`).
- This purely stateless design scales perfectly and adheres to production standards without requiring a database session for chat history.

### 3. Dual-LLM Pipeline (Constrained Generation)
Each request processes via exactly two LLM calls (or fewer if cached/deterministic):
1. **Fact Extraction:** A tightly constrained LLM call (temperature=0) extracts structured metadata (role, skills, job level, required test types, declined tests) directly into JSON.
2. **Response Generation:** The final response is generated using the extracted facts, the conversation context, and the hard-filtered candidate list.

### 4. Robust Retrieval & Filtering (Recall@10 Optimization)
To satisfy strict Recall@10 requirements:
- **Hard Filters:** The extracted `job_level` and `required_test_types` are normalized against the catalog schema (e.g., mapping "senior leadership" to `['Professional Individual Contributor', 'Mid-Professional', 'Manager', 'Director', 'Executive']`).
- **Semantic Search (FAISS):** The parsed role and skills are embedded via `sentence-transformers` and searched against the offline FAISS index to fetch the top candidate pools.
- **Rule-Based Candidate Injection (Crucial for Recall):** A deterministic regex-based module scans the conversation history for explicit mentions of acronyms (e.g., `OPQ32r`, `DSI`, `G+`) or specific test families (e.g., "Executive Scenarios"). These are injected with a high score (1.0) into the FAISS results.
- **Hybrid Test Logic:** If the conversation involves "hybrid" language requirements, the strict language filters are relaxed (e.g., allowing English knowledge tests alongside localized personality tests).

### 5. Intent Routing and Safety Guardrails
- **Intent Router:** A regex-based router classifies the intent (`clarify`, `recommend`, `refine`, `compare`, `off_scope`) instantly without using an LLM token.
- **Guardrails:** If the intent is `off_scope`, a hardcoded rejection template is returned. For `recommend` or `refine`, the parser ensures `response_type` strictly matches the required behavior to guarantee the schema includes the `recommendations` array.

## Deployment Strategy
The application is fully containerized using the provided `Dockerfile`. 
- **Dependencies:** Uses `faiss-cpu` and `sentence-transformers` for fast local inference without requiring a GPU instance.
- **Start Command:** Runs `uvicorn app.main:app --host 0.0.0.0 --port 8000` which allows it to be hosted on standard PaaS providers like Render, Railway, or Google Cloud Run.
- **Offline Data:** The sqlite DB and FAISS index are checked into source control (or built during the CI step) so the container launches with a pre-warmed catalog, eliminating cold-start indexing overhead.

## Future Enhancements
- **Agentic Reasoning (ReAct):** While currently linear to adhere strictly to the 30s timeout and 2 LLM call limit, migrating to a loop-based reasoning agent (e.g. LangGraph) could improve complex multi-step reasoning.
- **Self-Correction:** Add a third LLM pass to purely validate the output against the schema before returning the HTTP response.

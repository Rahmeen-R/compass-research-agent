# 🧭 Compass — Multi-Agent Research Assistant

Compass is a self-reflective, multi-agent research assistant built with **LangGraph**. It intelligently routes queries between a direct answer path and a full research pipeline — combining **semantic PDF retrieval (FAISS + HuggingFace embeddings)**, **live web search**, and an **iterative self-reflection loop** to keep refining its answer until it's actually complete.

Unlike a simple RAG pipeline that just retrieves-then-answers, Compass **checks its own work**. If its reflection step decides an answer is incomplete, it loops back, searches again, and re-synthesizes — up to a capped number of retries — instead of blindly returning a first-draft response.

---

## 🔍 Why This Project

Most beginner RAG projects stop at "retrieve chunks → generate answer." Compass goes a step further by introducing **conditional routing** and a **feedback loop**, both core patterns in modern agentic AI systems:

- Not every query needs the full research pipeline — a router classifies queries as `simple` or `complex` and skips unnecessary steps for simple ones, saving time and API cost.
- Not every first answer is good enough — a reflection node evaluates the synthesized answer and decides whether to search again.

This mirrors how real production agent systems are designed: cheap, fast models for simple decisions; stronger models reserved for the steps that actually need reasoning.

---

## 🏗️ Architecture

```
                        ┌─────────┐
                        │  Router │
                        └────┬────┘
                 ┌───────────┴───────────┐
             "simple"                "complex"
                 │                       │
                 ▼                       ▼
        ┌────────────────┐      ┌───────────────┐
        │ Direct Answer   │      │  PDF Retrieval │
        │ (Gemini Flash)  │      │ (FAISS + HF    │
        └────────┬────────┘      │  Embeddings)   │
                 │                └───────┬───────┘
                 │                        ▼
                 │                ┌───────────────┐
                 │                │  Web Search    │
                 │                │ (DuckDuckGo)   │
                 │                └───────┬───────┘
                 │                        ▼
                 │                ┌───────────────┐
                 │                │   Synthesis    │
                 │                │ (Gemini Pro)   │
                 │                └───────┬───────┘
                 │                        ▼
                 │                ┌───────────────┐
                 │        ┌───────┤  Reflection    │
                 │        │       │ (Gemini Flash) │
                 │        │       └───────┬───────┘
                 │    "incomplete"        │ "complete"
                 │   (loops back,         │
                 │    max 2 retries)      │
                 │        │               │
                 │        └───► Web Search│
                 │                        │
                 ▼                        ▼
              ┌─────────────────────────────┐
              │         Final Answer          │
              └─────────────────────────────┘
```

**Flow summary:**
1. **Router** — classifies the query as `simple` (general knowledge) or `complex` (needs research), using a fast, cheap model.
2. **Direct Answer** — for simple queries, Gemini answers immediately. No retrieval, no search, no wasted calls.
3. **Retrieval** — for complex queries, a FAISS vector index (built from a local knowledge base PDF using HuggingFace sentence embeddings) is searched semantically, not just by keyword.
4. **Web Search** — supplements the retrieved context with live results from DuckDuckGo.
5. **Synthesis** — a stronger model combines everything into one coherent answer.
6. **Reflection** — checks whether the synthesized answer actually addresses the question. If not, it loops back to Web Search with fresh results and tries again — capped at a fixed number of retries so it can never loop forever or run away on API cost.

---

## ⚙️ Tech Stack

| Component | Tool |
|---|---|
| Orchestration | LangGraph (`StateGraph`, conditional edges) |
| LLM | Google Gemini (`gemini-2.5-flash` for routing/reflection, `gemini-2.5-pro` for synthesis) |
| Vector Store | FAISS |
| Embeddings | HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`) |
| Document Loading | LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`) |
| Web Search | DuckDuckGo Search (`langchain_community.tools`) |
| Language | Python |

---

## ✨ Key Features

- **Conditional routing** — the graph branches based on query complexity instead of always running the full pipeline.
- **Semantic retrieval** — FAISS + embeddings understand meaning, not just exact keyword matches (e.g. a query about "car" can still match a document chunk about "automobile").
- **Self-reflection loop** — the agent evaluates its own answer and re-researches if it falls short, instead of returning a first draft.
- **Bounded retries** — a hard cap on reflection loops prevents runaway API costs or infinite loops.
- **Cost-aware model selection** — cheaper/faster models handle classification and yes/no judgments; the stronger model is only used where real reasoning is needed (synthesis).

---

## 📂 Project Structure

```
compass-research-agent/
├── Compass_Graph.py       # Main LangGraph pipeline
├── knowledge_base.pdf     # Local reference document for retrieval
├── requirements.txt       # Python dependencies
├── .env.example            # Template for API key setup
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Rahmeen-R/compass-research-agent.git
cd compass-research-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up your API key
Copy `.env.example` to `.env` and add your Gemini API key:
```
GOOGLE_API_KEY=your_actual_api_key_here
```

### 4. Run it
```bash
python Compass_Graph.py
```
You'll be prompted to type a question. On first run, the embedding model will download and the FAISS index will be built from `knowledge_base.pdf` — this may take a moment.

---

## 💡 Example

```
Ask any question: What is Titanium used for?

> Titanium is prized for its strength-to-weight ratio and is widely used
  in aerospace components, medical implants, and other applications where
  durability without excess weight matters...
```

For a query like this, Compass recognizes it as general knowledge and answers directly — no retrieval or web search needed.

```
Ask any question: Summarize recent developments in renewable energy adoption

> [Compass routes this as "complex," retrieves relevant context from the
  knowledge base, supplements it with a live web search, synthesizes an
  answer, and reflects on whether it's complete before returning it.]
```

---

## 🧠 What This Project Demonstrates

- Designing multi-step agentic workflows with conditional branching and loops using LangGraph
- Building a semantic retrieval pipeline with FAISS and HuggingFace embeddings
- Integrating multiple tools (PDF retrieval, live web search) into a single reasoning pipeline
- Practical cost/latency tradeoffs in LLM system design (model selection per task)
- Implementing safe iteration patterns (bounded self-reflection loops) in agentic systems

---

## 👩‍💻 Author

Built by **Rahmeen** — self-taught AI/Generative AI developer based in the UK, focused on practical, end-to-end LLM applications.

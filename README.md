# AI Product Management Portfolio (`#AIwithSaket` | `#100DaysOfAIPM`)

A 10-week build-in-public series shipping **one working AI product, script, or automation every weekday**—moving from API fundamentals and unit economics to RAG, evals, guardrails, MCP servers, and deployed capstone apps.

## Builds Index

| Day | Phase | Build | Stack |
| :--- | :--- | :--- | :--- |
| [Day 01](./day-01-hello-gemini) | Phase 1: LLM Foundations | Hello Gemini & Production Token Cost Receipt | Python, `google-genai` |
| [Day 02](./day-02-provider-compare) | Phase 1: LLM Foundations | Multi-Provider LLM Benchmark (Latency, Quality & Cost) | Python, `google-genai`, `groq`, `anthropic` |
| [Day 03](./day-03-streaming-vs-waiting) | Phase 1: LLM Foundations | Streaming vs. Waiting UX Lab (TTFT Benchmark) | Python, Streamlit, `google-genai` |
| [Day 04](./day-04-unified-gateway) | Phase 1: LLM Foundations | Unified LLM Gateway & Model Routing | Python, LiteLLM, `google-genai` |
| [Day 05](./day-05-local-ollama) | Phase 1: LLM Foundations | Local vs. Cloud LLM Benchmark (Ollama `qwen3.5:4b`) | Python, Ollama, `google-genai` |
| [Day 06](./day-06-system-prompt-lab) | Phase 2: Structured Outputs & Hero v1 | System Prompt Lab (Tone & Persona Switcher) | Python, Streamlit, `google-genai` |
| [Day 07](./day-07-messy-text-to-json) | Phase 2: Structured Outputs & Hero v1 | Messy Text to Validated JSON (with Auto-Retry) | Python, Pydantic v2, `google-genai` |
| [Day 08](./day-08-zero-shot-vs-few-shot) | Phase 2: Structured Outputs & Hero v1 | Zero-Shot vs. Few-Shot Policy Routing Benchmark | Python, Pydantic v2, Rich, `google-genai` |
| [Day 09](./day-09-cot-vs-direct) | Phase 2: Structured Outputs & Hero v1 | Chain-of-Thought vs. Direct Prompting Benchmark | Python, Pydantic v2, Rich, `google-genai` |
| [Day 10](./day-10-hero-triage-engine) | Phase 2: Structured Outputs & Hero v1 | Hero Product v1: AI Customer Ticket Triage Engine | Python, Streamlit, Pydantic v2, Ollama, `google-genai` |
| [Day 11](./day-11-naive-rag-from-scratch) | Phase 3: RAG & Knowledge Grounding | Naive RAG from Scratch (Embeddings, Cosine Sim & Strict Grounding) | Python, NumPy, Pydantic v2, Rich, `google-genai` |

## Quick Setup
1. Clone the repo and navigate into any day's folder.
2. Copy `.env.example` to `.env` in the repo root and add your API key (`GEMINI_API_KEY` from Google AI Studio; optional `GROQ_API_KEY` / `ANTHROPIC_API_KEY` for multi-provider days).
3. Install dependencies and run the Jupyter Notebook—or launch interactive Streamlit apps (Days 03, 06, 10) with `python -m streamlit run <app_file>.py`.
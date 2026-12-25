import os
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(
    page_title="Day 6: System Prompt Lab (Tone & Persona Switcher)",
    page_icon="🎛️",
    layout="wide",
)

st.title("🎛️ System Prompt Lab: Tone & Persona Switcher")
st.caption(
    "Day 6 of #100DaysOfAIPM (#AIwithSaket) · Built by "
    "[Saket Narayane](https://www.linkedin.com/in/saketnarayane/)"
)

MODEL_PRICING_PER_1M = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},
}

PERSONAS = {
    "Empathetic Support": {
        "badge": "High CSAT / De-escalation",
        "system_prompt": (
            "You are a warm, empathetic Customer Support Specialist. "
            "Acknowledge the customer's frustration sincerely in the first sentence, "
            "take ownership without making excuses, explain the exact next step clearly, "
            "and offer a concrete resolution timeline. Keep the reply under 90 words."
        ),
    },
    "Ultra-Concise": {
        "badge": "Low Token Cost / Fast Resolution",
        "system_prompt": (
            "You are a crisp, zero-fluff support agent. "
            "Reply in maximum 3 short bullet points (under 45 words total): "
            "1) Issue acknowledged, 2) Action taken, 3) Resolution ETA. "
            "No filler, no apologies longer than 4 words."
        ),
    },
    "Legal-Safe / Compliance": {
        "badge": "Zero Liability / Regulated Industries",
        "system_prompt": (
            "You are a Compliance-Approved Customer Support Representative for a regulated fintech/SaaS company. "
            "STRICT RULES: Never admit fault, negligence, or system failure. Never promise refunds, credits, or exact SLAs "
            "without verification. Use neutral, factual language, state that the billing team is reviewing the ticket, "
            "and direct the user to standard Terms of Service if needed. Keep under 90 words."
        ),
    },
    "Executive Escalation": {
        "badge": "Enterprise Account / VP-Ready",
        "system_prompt": (
            "You are a VP of Customer Success responding personally to an enterprise account escalation. "
            "Adopt an authoritative, calm, accountable executive tone. Confirm immediate priority routing, "
            "name a dedicated follow-up checkpoint (within 2 hours), and reinforce long-term partnership value. "
            "Keep under 90 words."
        ),
    },
}

DEFAULT_TICKET = (
    "I was charged TWICE for my annual Pro subscription ($299 x 2) this morning, "
    "and on top of that your dashboard has been throwing a 500 error for 3 hours! "
    "We have a client demo at 4 PM. Refund the duplicate charge immediately or we are canceling and posting about this."
)

# Sidebar controls
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Loaded automatically from .env if present.",
    )
    model_id = st.selectbox(
        "Gemini Model (Free Tier)",
        options=list(MODEL_PRICING_PER_1M.keys()),
        index=0,
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
    st.markdown("---")
    st.markdown(
        "**PM Lens:** A system prompt is a product spec, not creative writing. "
        "Notice how swapping instructions changes legal risk, empathy, and token overhead on the exact same ticket."
    )

# Shared User Ticket Input
user_ticket = st.text_area(
    "Incoming Customer Support Ticket (Same Input Across All Personas):",
    value=DEFAULT_TICKET,
    height=105,
)


def call_with_persona(client: genai.Client, model: str, sys_prompt: str, ticket: str, temp: float) -> dict:
    # Measure exact system prompt token overhead independently
    sys_tok_resp = client.models.count_tokens(model=model, contents=sys_prompt)
    sys_tokens = sys_tok_resp.total_tokens or 0

    cfg_kwargs = {
        "system_instruction": sys_prompt,
        "temperature": temp,
    }
    if model == "gemini-4-hydrogen":
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")

    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=ticket,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    latency = time.perf_counter() - t0

    usage = resp.usage_metadata
    in_tok = usage.prompt_token_count or 0
    out_tok = (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)

    rates = MODEL_PRICING_PER_1M[model]
    cost_per_call = (in_tok / 1_000_000) * rates["input"] + (out_tok / 1_000_000) * rates["output"]

    return {
        "text": (resp.text or "").strip(),
        "sys_tokens": sys_tokens,
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "latency": latency,
        "cost_100k": cost_per_call * 100_000,
    }


tab_single, tab_compare = st.tabs(["🎛️ Live Persona Switcher", "📊 Compare All 4 Side-by-Side"])

with tab_single:
    col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    with col_sel:
        selected_persona = st.selectbox(
            "Choose Persona (System Prompt Spec):",
            options=list(PERSONAS.keys()),
        )
    with col_btn:
        run_single = st.button("✨ Generate Reply", type="primary", use_container_width=True)

    st.caption(f"**Target Trade-off:** {PERSONAS[selected_persona]['badge']}")
    edited_sys_prompt = st.text_area(
        "Active System Prompt (editable product spec):",
        value=PERSONAS[selected_persona]["system_prompt"],
        height=95,
    )

    if run_single:
        if not api_key:
            st.error("Please enter your GEMINI_API_KEY in the sidebar or set it in .env.")
            st.stop()

        client = genai.Client(api_key=api_key)
        with st.spinner(f"Generating reply as {selected_persona}..."):
            res = call_with_persona(client, model_id, edited_sys_prompt, user_ticket, temperature)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("System Prompt Overhead", f"{res['sys_tokens']} tok")
        m2.metric("Total In / Out Tokens", f"{res['in_tokens']} / {res['out_tokens']}")
        m3.metric("Latency", f"{res['latency']:.2f}s")
        m4.metric("Est. Cost / 100k Calls", f"${res['cost_100k']:.2f}")

        st.markdown(f"### Reply — {selected_persona}")
        st.info(res["text"])

        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({
            "Persona": selected_persona,
            "Sys Tok": res["sys_tokens"],
            "In / Out": f"{res['in_tokens']} / {res['out_tokens']}",
            "Latency": f"{res['latency']:.2f}s",
            "100k Calls": f"${res['cost_100k']:.2f}",
        })

    if st.session_state.get("history"):
        st.markdown("#### Session Token Overhead Log")
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)

with tab_compare:
    if st.button("🚀 Run All 4 Personas on This Ticket", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your GEMINI_API_KEY in the sidebar or set it in .env.")
            st.stop()

        client = genai.Client(api_key=api_key)
        cols = st.columns(2, gap="medium")
        summary_rows = []

        for idx, (name, meta) in enumerate(PERSONAS.items()):
            with cols[idx % 2]:
                with st.spinner(f"Running {name}..."):
                    res = call_with_persona(client, model_id, meta["system_prompt"], user_ticket, temperature)
                st.subheader(name)
                st.caption(
                    f"{meta['badge']} · Sys: **{res['sys_tokens']} tok** · "
                    f"Out: **{res['out_tokens']} tok** · 100k calls: **${res['cost_100k']:.2f}**"
                )
                st.success(res["text"])
                summary_rows.append({
                    "Persona": name,
                    "System Prompt Tokens": res["sys_tokens"],
                    "Total Input Tokens": res["in_tokens"],
                    "Output Tokens": res["out_tokens"],
                    "Latency (s)": round(res["latency"], 2),
                    "Est. 100k Calls ($)": round(res["cost_100k"], 2),
                })

        st.markdown("---")
        st.markdown("### Token Overhead & Margin Comparison")
        st.dataframe(summary_rows, use_container_width=True, hide_index=True)

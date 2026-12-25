import json
import os
import time
from enum import Enum
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

st.set_page_config(
    page_title="Day 10: AI Ticket Triage Engine (Hero Product v1)",
    page_icon="🚨",
    layout="wide",
)

st.title("🚨 AI Customer Ticket Triage Engine — Hero Product v1")
st.caption(
    "Day 10 of #100DaysOfAIPM (#AIwithSaket) · Combines Days 5–9 (Personas, Pydantic Auto-Retry, Few-Shot Rules, CoT & Unit Economics) · "
    "Built by [Saket Narayane](https://www.linkedin.com/in/saketnarayane/)"
)

# ---------------------------------------------------------------------------
# 1. Pricing & Personas (from Day 1 & Day 6)
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_RATES_PER_1M = {"input": 0.30, "output": 2.50}
LOCAL_MODEL = "qwen3.5:4b"

REPLY_PERSONAS = {
    "Empathetic Support": (
        "Warm, empathetic Customer Support Specialist. Acknowledge frustration sincerely, "
        "take ownership without excuses, state the clear next step, and keep under 65 words."
    ),
    "Ultra-Concise": (
        "Crisp, zero-fluff agent. Reply in max 3 short bullet points (under 40 words total): "
        "Issue noted, Action taken, ETA. No filler."
    ),
    "Legal-Safe / Compliance": (
        "Compliance-approved rep for regulated SaaS. Do NOT admit fault, negligence, or system failure. "
        "Do NOT promise refunds, credits, or fixed SLAs before verification. Stay neutral and factual; under 65 words."
    ),
    "Executive Escalation": (
        "VP of Customer Success handling an enterprise escalation. Calm, accountable executive tone, "
        "confirm priority routing and a 2-hour follow-up checkpoint; under 65 words."
    ),
}

# Few-Shot internal routing rules (from Day 8)
FEW_SHOT_POLICY = """
INTERNAL ROUTING POLICY & BOUNDARY EXAMPLES (apply strictly):
- TIER_1_BOT: Routine how-to, PDF invoices, and self-serve cancellations for accounts with FEWER than 10 seats.
- TIER_2_SUPPORT: Technical bugs, crashes, login/SSO outages, and standard billing fixes regardless of team size.
- ACCOUNT_EXEC: Mid-market/Enterprise (10+ seats) churn threats, renewals, downgrades, or upsells (unless Legal/Security overrides).
- LEGAL_SECURITY: Chargebacks, bank disputes, GDPR/data deletion, SOC2/security docs, or legal threats — ALWAYS overrides other queues.

Boundary Examples:
1) "We are a 3-seat starter account and want to cancel our subscription."
   -> queue: TIER_1_BOT, priority: P3 (under 10 seats goes to self-serve Bot, not Account Exec)
2) "Double-charged $29 — refund me today or I will file a dispute with Visa."
   -> queue: LEGAL_SECURITY, priority: P0 (chargeback threat overrides billing/support)
3) "Our whole 80-person team is getting a 500 crash after this morning's update."
   -> queue: TIER_2_SUPPORT, priority: P0 (technical outage routes to Support regardless of team size)
4) "Love the tool! Adding 50 seats next week — send your SOC2 Type II report first."
   -> queue: LEGAL_SECURITY, priority: P1 (security docs route to Legal/Security before expansion)
"""

# ---------------------------------------------------------------------------
# 2. Strict Pydantic v2 Contracts — CoT Reasoning FIRST (from Days 7 & 9)
# ---------------------------------------------------------------------------
class RoutingQueue(str, Enum):
    TIER_1_BOT = "TIER_1_BOT"
    TIER_2_SUPPORT = "TIER_2_SUPPORT"
    ACCOUNT_EXEC = "ACCOUNT_EXEC"
    LEGAL_SECURITY = "LEGAL_SECURITY"


class Priority(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class TriageCoT(BaseModel):
    # Reasoning steps come FIRST so the model evaluates seat counts & overrides before committing!
    reasoning_steps: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="Concise step-by-step checks: seats mentioned, legal/security override, issue type, billing math.",
    )
    queue: RoutingQueue = Field(..., description="Exact destination queue per internal policy")
    priority: Priority = Field(..., description="P0 critical outage/legal/churn, P1 high, P2 medium, P3 routine")
    sentiment_score: int = Field(..., ge=1, le=5, description="1 = furious, 3 = neutral, 5 = delighted")
    requires_refund_or_credit: bool = Field(..., description="True if customer asks for a refund, reversal, or SLA credit")
    refund_or_dispute_usd: Optional[float] = Field(None, ge=0, description="Dollar amount disputed/requested if stated")
    summary: str = Field(..., max_length=140, description="One-line Slack/Jira ticket summary")
    draft_reply: str = Field(..., max_length=550, description="Customer-facing reply matching the active persona spec")


class TriageDirect(BaseModel):
    queue: RoutingQueue = Field(..., description="Exact destination queue per internal policy")
    priority: Priority = Field(..., description="P0 critical outage/legal/churn, P1 high, P2 medium, P3 routine")
    sentiment_score: int = Field(..., ge=1, le=5, description="1 = furious, 3 = neutral, 5 = delighted")
    requires_refund_or_credit: bool = Field(..., description="True if customer asks for a refund, reversal, or SLA credit")
    refund_or_dispute_usd: Optional[float] = Field(None, ge=0, description="Dollar amount disputed/requested if stated")
    summary: str = Field(..., max_length=140, description="One-line Slack/Jira ticket summary")
    draft_reply: str = Field(..., max_length=550, description="Customer-facing reply matching the active persona spec")


# 5-ticket sample inbox (stays comfortably under 15 RPM Gemini Free Tier)
SAMPLE_INBOX = [
    (
        "I love your product. Truly the best at doing nothing. We're canceling our 40-seat plan "
        "($1,200/mo) before renewal next Friday unless someone calls me today."
    ),
    (
        "Saw two $49 charges on my Amex statement this morning. Refund the duplicate $49 by 5 PM "
        "or I'm opening a chargeback dispute."
    ),
    (
        "Our SSO login has been throwing 500 errors for 120 employees since your 9 AM release. "
        "Nobody can access the dashboard."
    ),
    (
        "We're a 2-person team on the $19/mo starter plan and want to close our account. "
        "Where is the cancel button?"
    ),
    (
        "Quick q: love the new charts! We want to add 50 seats next month—can you send your "
        "latest SOC2 Type II report first, and also confirm GDPR deletion steps?"
    ),
]


# ---------------------------------------------------------------------------
# 3. Unified Triage Runner (Self-Healing Pydantic Retry + 429 Backoff)
# ---------------------------------------------------------------------------
def build_system_prompt(persona_name: str, use_few_shot: bool, use_cot: bool) -> str:
    parts = [
        "You are an enterprise SaaS Support Triage Engine.",
        f"DRAFT REPLY PERSONA ({persona_name}): {REPLY_PERSONAS[persona_name]}",
    ]
    if use_few_shot:
        parts.append(FEW_SHOT_POLICY.strip())
    else:
        parts.append(
            "Route each ticket to exactly one queue: TIER_1_BOT, TIER_2_SUPPORT, ACCOUNT_EXEC, or LEGAL_SECURITY."
        )
    if use_cot:
        parts.append(
            "Think through policy checks step-by-step in `reasoning_steps` BEFORE choosing `queue`, `priority`, and `draft_reply`."
        )
    return "\n\n".join(parts)


def estimate_cost_usd(in_tok: int, out_tok: int, is_local: bool) -> float:
    if is_local:
        return 0.0
    return (in_tok / 1_000_000) * GEMINI_RATES_PER_1M["input"] + (out_tok / 1_000_000) * GEMINI_RATES_PER_1M["output"]


def triage_ticket(
    raw_ticket: str,
    engine: str,
    api_key: str,
    persona_name: str,
    use_few_shot: bool,
    use_cot: bool,
    max_retries: int = 2,
) -> dict:
    schema_cls = TriageCoT if use_cot else TriageDirect
    sys_prompt = build_system_prompt(persona_name, use_few_shot, use_cot)
    is_local = engine.startswith("Local")

    last_error = None
    total_in, total_out = 0, 0
    t_start = time.perf_counter()

    for attempt in range(1, max_retries + 2):
        user_msg = f"Triage this incoming customer message:\n\n{raw_ticket}"
        if last_error:
            user_msg += (
                f"\n\nYour previous JSON failed Pydantic validation:\n{last_error}\n"
                "Fix ONLY the invalid/missing fields and return valid JSON."
            )

        if is_local:
            import ollama

            resp = ollama.chat(
                model=LOCAL_MODEL,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                format=schema_cls.model_json_schema(),
                think=False,
                options={"temperature": 0.0},
            )
            raw_json = (resp.message.content or "").strip()
            total_in += resp.prompt_eval_count or 0
            total_out += resp.eval_count or 0
        else:
            client = genai.Client(api_key=api_key)
            for rl_try in range(3):
                try:
                    resp = client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=user_msg,
                        config=types.GenerateContentConfig(
                            system_instruction=sys_prompt,
                            response_mime_type="application/json",
                            response_schema=schema_cls,
                            temperature=0.0,
                        ),
                    )
                    break
                except Exception as exc:
                    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                        time.sleep(12 * (rl_try + 1))
                    else:
                        raise
            raw_json = (resp.text or "").strip()
            u = resp.usage_metadata
            total_in += u.prompt_token_count or 0
            total_out += (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)

        try:
            validated = schema_cls.model_validate_json(raw_json)
            latency = time.perf_counter() - t_start
            call_cost = estimate_cost_usd(total_in, total_out, is_local)
            return {
                "ticket": raw_ticket,
                "parsed": validated,
                "attempts": attempt,
                "latency": latency,
                "in_tok": total_in,
                "out_tok": total_out,
                "cost_100k": call_cost * 100_000,
                "engine": LOCAL_MODEL if is_local else GEMINI_MODEL,
                "persona": persona_name,
            }
        except ValidationError as exc:
            last_error = str(exc)

    raise RuntimeError(f"Schema validation failed after {max_retries + 1} attempts: {last_error}")


# ---------------------------------------------------------------------------
# 4. Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Engine & Policy Spec")
    engine = st.selectbox(
        "Inference Engine",
        options=[f"Gemini Cloud ({GEMINI_MODEL})", f"Local Ollama ({LOCAL_MODEL})"],
        index=0,
    )
    api_key = ""
    if engine.startswith("Gemini"):
        api_key = st.text_input(
            "GEMINI_API_KEY",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="Auto-loaded from .env if configured.",
        )
    else:
        st.info(f"Runs locally via Ollama (`{LOCAL_MODEL}`). Ensure Ollama daemon is running.")

    st.markdown("---")
    persona_name = st.selectbox(
        "Reply Persona (Day 6)",
        options=list(REPLY_PERSONAS.keys()),
        index=0,
    )
    use_few_shot = st.toggle("Few-Shot Policy Rules (Day 8)", value=True)
    use_cot = st.toggle("Chain-of-Thought Reasoning (Day 9)", value=True)

    st.markdown("---")
    st.caption(
        "**Week 2 Architecture:**  \n"
        "• Persona spec → `system_instruction`  \n"
        "• Policy rules → 4 boundary examples  \n"
        "• Reasoning order → `reasoning_steps` before `queue`  \n"
        "• Contract → Pydantic v2 + auto-retry"
    )


# ---------------------------------------------------------------------------
# 5. Tabs: Live Single Ticket vs. Batch Inbox
# ---------------------------------------------------------------------------
tab_live, tab_batch = st.tabs(["⚡ Live Ticket Triage", "📥 Batch Inbox (5 Tickets + CSV/JSON Export)"])

with tab_live:
    ticket_input = st.text_area(
        "Paste any messy customer email, Slack DM, or chat message:",
        value=SAMPLE_INBOX[0],
        height=115,
    )
    run_btn = st.button("🚀 Triage Ticket", type="primary", use_container_width=True)

    if run_btn:
        if engine.startswith("Gemini") and not api_key:
            st.error("Please enter your GEMINI_API_KEY in the sidebar or set it in `.env`.")
            st.stop()

        with st.spinner("Running policy checks, validating Pydantic contract, and drafting reply..."):
            res = triage_ticket(
                raw_ticket=ticket_input,
                engine=engine,
                api_key=api_key,
                persona_name=persona_name,
                use_few_shot=use_few_shot,
                use_cot=use_cot,
            )

        p = res["parsed"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Queue", p.queue.value)
        c2.metric("Priority", p.priority.value)
        c3.metric("Sentiment", f"{p.sentiment_score} / 5")
        c4.metric("Latency", f"{res['latency']:.2f}s")
        c5.metric("Est. 100k Calls", "$0 (Local)" if engine.startswith("Local") else f"${res['cost_100k']:.2f}")

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown(f"#### Draft Reply ({res['persona']})")
            st.info(p.draft_reply)
            st.markdown("#### Slack / Jira Summary")
            st.write(f"**{p.summary}**")
            flags = []
            if p.requires_refund_or_credit:
                amt = f" (${p.refund_or_dispute_usd:,.2f})" if p.refund_or_dispute_usd is not None else ""
                flags.append(f"💸 Refund / Dispute Flag{amt}")
            if p.queue == RoutingQueue.LEGAL_SECURITY:
                flags.append("⚖️ Legal / Security Override Triggered")
            if p.priority == Priority.P0:
                flags.append("🔥 P0 Escalation")
            if flags:
                st.warning(" · ".join(flags))

        with right:
            if hasattr(p, "reasoning_steps"):
                st.markdown("#### CoT Policy Check Trace (Before Decision)")
                for idx, step in enumerate(p.reasoning_steps, start=1):
                    st.write(f"{idx}. {step}")
            st.markdown(f"#### Validated JSON (Attempt {res['attempts']})")
            st.code(p.model_dump_json(indent=2), language="json")

        st.caption(
            f"Model: `{res['engine']}` · Tokens: `{res['in_tok']} in / {res['out_tok']} out` · "
            f"Few-Shot: `{'ON' if use_few_shot else 'OFF'}` · CoT: `{'ON' if use_cot else 'OFF'}`"
        )

with tab_batch:
    st.markdown(
        "Enter **one ticket per line** (or run the 5 pre-loaded edge-case tickets — stays under Gemini's 15 RPM Free Tier cap)."
    )
    batch_text = st.text_area(
        "Batch Tickets (1 per line):",
        value="\n".join(SAMPLE_INBOX),
        height=175,
    )
    run_batch = st.button("📥 Triage Entire Inbox", type="primary", use_container_width=True)

    if run_batch:
        if engine.startswith("Gemini") and not api_key:
            st.error("Please enter your GEMINI_API_KEY in the sidebar or set it in `.env`.")
            st.stop()

        lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
        if not lines:
            st.warning("Please enter at least one ticket.")
            st.stop()

        progress = st.progress(0.0, text="Starting batch triage...")
        rows = []
        json_exports = []

        for idx, msg in enumerate(lines):
            if idx > 0 and engine.startswith("Gemini") and len(lines) > 12:
                time.sleep(4.2)  # Extra pacing if user pastes >12 lines
            progress.progress(idx / len(lines), text=f"Triaging ticket {idx + 1} of {len(lines)}...")
            res = triage_ticket(
                raw_ticket=msg,
                engine=engine,
                api_key=api_key,
                persona_name=persona_name,
                use_few_shot=use_few_shot,
                use_cot=use_cot,
            )
            p = res["parsed"]
            rows.append({
                "Queue": p.queue.value,
                "Priority": p.priority.value,
                "Sentiment": p.sentiment_score,
                "Refund/Dispute": "YES" if p.requires_refund_or_credit else "NO",
                "Amount ($)": p.refund_or_dispute_usd,
                "Summary": p.summary,
                "Latency (s)": round(res["latency"], 2),
                "Est 100k ($)": round(res["cost_100k"], 2),
                "Attempts": res["attempts"],
                "Draft Reply": p.draft_reply,
                "CoT Steps": " | ".join(getattr(p, "reasoning_steps", [])),
            })
            json_exports.append(json.loads(p.model_dump_json()))

        progress.progress(1.0, text="Batch triage complete!")
        st.session_state["batch_df"] = pd.DataFrame(rows)
        st.session_state["batch_json"] = json_exports

    if "batch_df" in st.session_state:
        df = st.session_state["batch_df"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tickets Triaged", len(df))
        k2.metric("P0 / Legal Escalations", int(((df["Priority"] == "P0") | (df["Queue"] == "LEGAL_SECURITY")).sum()))
        k3.metric("Avg Latency", f"{df['Latency (s)'].mean():.2f}s")
        k4.metric("Avg 100k-Call Cost", f"${df['Est 100k ($)'].mean():.2f}")

        st.dataframe(
            df[["Queue", "Priority", "Sentiment", "Refund/Dispute", "Summary", "Latency (s)", "Draft Reply"]],
            use_container_width=True,
            hide_index=True,
        )

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Download CSV (Jira / Sheets Ready)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="triage_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Download JSON (Webhook / DB Ready)",
            data=json.dumps(st.session_state["batch_json"], indent=2).encode("utf-8"),
            file_name="triage_results.json",
            mime="application/json",
            use_container_width=True,
        )

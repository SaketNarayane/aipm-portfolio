import os
import time
import threading
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(
    page_title="Day 3: Streaming vs. Waiting UX Demo",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Streaming vs. Waiting: Why Perceived Latency Wins AI UX")
st.caption(
    "Day 3 of #100DaysOfAIPM (#AIwithSaket) · Built by "
    "[Saket Narayane](https://www.linkedin.com/in/saketnarayane/)"
)

# Sidebar configuration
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
        options=["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        index=0,
    )
    st.markdown("---")
    st.markdown(
        "**What to watch:** Both columns fire the exact same prompt to the "
        "exact same model at the exact same millisecond. Notice how long the "
        "left screen stays blank compared to when the right screen starts reading."
    )

default_prompt = (
    "You are a Senior AI Product Manager. Write a crisp 200-word launch memo "
    "explaining to engineering and design why Time-to-First-Token (TTFT) matters "
    "more than total generation latency in user-facing AI features. Include 3 "
    "concrete UX takeaways."
)

prompt = st.text_area("Prompt to race:", value=default_prompt, height=100)
run_race = st.button("🚀 Start Side-by-Side Race", type="primary", use_container_width=True)

if run_race:
    if not api_key:
        st.error("Please enter your GEMINI_API_KEY in the sidebar or set it in your .env file.")
        st.stop()

    client = genai.Client(api_key=api_key)

    # Keep thinking concise on Hydrogen so the race stays snappy
    gen_config = (
        types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="low")
        )
        if model_id == "gemini-4-hydrogen"
        else None
    )

    col_block, col_stream = st.columns(2, gap="large")

    with col_block:
        st.subheader("🐢 Blocking Call (Waiting)")
        block_metrics = st.empty()
        block_status = st.empty()
        block_box = st.empty()

    with col_stream:
        st.subheader("⚡ Streaming Call (Token-by-Token)")
        stream_metrics = st.empty()
        stream_status = st.empty()
        stream_box = st.empty()

    # Shared state for background blocking thread (UI updates stay on main thread)
    block_state = {"done": False, "text": "", "total_time": 0.0, "error": None}
    t0 = time.perf_counter()

    def run_blocking():
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=gen_config,
            )
            block_state["text"] = (resp.text or "").strip()
        except Exception as exc:
            block_state["error"] = str(exc)
        finally:
            block_state["total_time"] = time.perf_counter() - t0
            block_state["done"] = True

    def render_blocking_if_ready(now_elapsed: float):
        if block_state["done"]:
            if block_state["error"]:
                block_status.error(f"Error: {block_state['error']}")
            else:
                block_metrics.metric(
                    label="Time to First Word (Blank Screen)",
                    value=f"{block_state['total_time']:.2f}s",
                    delta="User waited for 100% completion",
                    delta_color="inverse",
                )
                block_status.success(f"Done in {block_state['total_time']:.2f}s")
                block_box.markdown(block_state["text"])
        else:
            block_status.info(f"⏳ Blank spinner... waiting ({now_elapsed:.1f}s)")

    # 1. Start blocking call in background at t0
    bg_thread = threading.Thread(target=run_blocking, daemon=True)
    bg_thread.start()

    # 2. Run streaming call on main thread simultaneously
    stream_status.info("⚡ Connecting to stream...")
    streamed_text = ""
    ttft = None

    try:
        stream = client.models.generate_content_stream(
            model=model_id,
            contents=prompt,
            config=gen_config,
        )
        for chunk in stream:
            now = time.perf_counter() - t0
            chunk_text = getattr(chunk, "text", None) or ""
            if chunk_text:
                if ttft is None:
                    ttft = now
                    stream_metrics.metric(
                        label="Time to First Token (TTFT)",
                        value=f"{ttft:.2f}s",
                        delta="User starts reading immediately",
                    )
                    stream_status.info("⚡ Streaming tokens live...")
                streamed_text += chunk_text
                stream_box.markdown(streamed_text + "▌")
            render_blocking_if_ready(now)

        stream_total = time.perf_counter() - t0
        stream_box.markdown(streamed_text)
        stream_status.success(f"Done in {stream_total:.2f}s (TTFT: {ttft:.2f}s)")
    except Exception as exc:
        stream_status.error(f"Streaming error: {exc}")
        stream_total = time.perf_counter() - t0

    # 3. If blocking thread is still running after stream finished, keep ticking its timer
    while not block_state["done"]:
        render_blocking_if_ready(time.perf_counter() - t0)
        time.sleep(0.05)

    bg_thread.join()
    render_blocking_if_ready(block_state["total_time"])

    # 4. Final PM Verdict Banner
    if ttft is not None and block_state["total_time"] > 0:
        perceived_gain = ((block_state["total_time"] - ttft) / block_state["total_time"]) * 100
        st.markdown("---")
        st.success(
            f"**PM Verdict:** Blocking finished in **{block_state['total_time']:.2f}s** "
            f"(all blank screen), while Streaming finished in **{stream_total:.2f}s** "
            f"but delivered the first word in **{ttft:.2f}s** — a **{perceived_gain:.0f}% "
            f"reduction in perceived wait time**."
        )

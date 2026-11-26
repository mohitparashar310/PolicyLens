"""Stage 7: the PolicyLens web app. It only talks to the API, never to Chroma or Gemini directly.

    uv add streamlit requests
    uv run streamlit run app.py       (embedded mode: everything in one process)

    set POLICYLENS_API_URL=http://127.0.0.1:8000     (API mode, cmd; terminal 1: uv run uvicorn api:app)
    uv run streamlit run app.py

Why go through the API instead of importing ask.py? The app stays small (no models, no keys), the API
can be reused by anything else (a WhatsApp bot, another team), and each part can be deployed and scaled
on its own.
"""

import os

import requests
import streamlit as st

# Two ways to run, same app:
#   API mode       POLICYLENS_API_URL is set (Docker Compose, a cloud API): the app only calls the API.
#   Embedded mode  no URL (Streamlit Community Cloud, or plain `streamlit run app.py`): the app runs the
#                  pipeline itself, in this process. One free host, no second service.
API_URL = os.getenv("POLICYLENS_API_URL", "").rstrip("/")
EMBEDDED = not API_URL
# Where citation links find the PDFs in embedded mode: Streamlit serves ./static/ at app/static/
PDF_BASE = os.getenv("POLICYLENS_PDF_BASE", "app/static").rstrip("/")
EXAMPLES = [
    "Is knee replacement surgery covered?",
    "I already have diabetes. When will it be covered?",
    "What is the maximum room rent per day?",
    "Will the policy pay for my wife's delivery?",
]

st.set_page_config(page_title="PolicyLens", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner="Loading the search models (only on the first visit)...")
def pipeline():
    """Embedded mode: import the pipeline and load both models ONCE per server, shared by every visitor
    (cache_resource, not cache_data: models are objects to share, not data to copy)."""
    import api
    import search
    search._embedder()
    if search.MODE == "rerank":
        search._reranker()
    return api


@st.cache_data(ttl=3600, show_spinner=False)
def load_plans() -> list[dict]:
    """The plan list changes only when we re-index, so fetch it once an hour, not on every rerun."""
    if EMBEDDED:
        return [{"insurer": i, "plan": p, "uin": u} for i, p, u in pipeline().available_plans()]
    r = requests.get(f"{API_URL}/plans", timeout=30)
    r.raise_for_status()
    return r.json()


def ask_api(question: str, insurer: str, plan: str) -> tuple[dict | None, str | None]:
    """Returns (answer, None) or (None, a message the user can act on)."""
    if EMBEDDED:
        if not 5 <= len(question) <= 500:
            return None, "Please write a question between 5 and 500 characters."
        try:
            return pipeline().answer(question, insurer, plan, pdf_base=PDF_BASE).model_dump(), None
        except RuntimeError:                          # every LLM provider busy or out of quota
            return None, "The AI model is busy right now. Please try again in a minute."
    try:
        r = requests.post(f"{API_URL}/ask", json={"question": question, "insurer": insurer, "plan": plan},
                          timeout=120)          # retries and fallbacks inside the API can take a while
    except requests.ConnectionError:
        return None, "Can't reach the PolicyLens service. Is the API running?"
    except requests.Timeout:
        return None, "The answer took too long. Please try again."
    if r.status_code == 200:
        return r.json(), None
    if r.status_code == 503:
        return None, "The AI model is busy right now. Please try again in a minute."
    if r.status_code == 422:
        return None, "Please write a question between 5 and 500 characters."
    return None, f"Something went wrong ({r.status_code}): {r.json().get('detail', r.text)[:200]}"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("PolicyLens")
st.caption("Ask about your health insurance policy in plain words. Every answer cites the exact page of the "
           "policy wording, so you can check it yourself.")

try:
    plans = load_plans()
except requests.RequestException:
    st.error(f"Can't reach the PolicyLens API at {API_URL}. Start it with `uv run uvicorn api:app`, "
             "or unset POLICYLENS_API_URL to run everything inside this app.")
    st.stop()

labels = {f"{p['insurer']} – {p['plan']}": p for p in plans}
choice = st.selectbox("Your policy", list(labels), index=None, placeholder="Choose your insurer and plan")

if "question" not in st.session_state:
    st.session_state.question = ""
st.write("Try an example:")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    if cols[i % 2].button(example, use_container_width=True):
        st.session_state.question = example          # buttons rerun the script; session_state remembers

question = st.text_area("Your question", key="question", height=80,
                        placeholder="e.g. Is cataract surgery covered, and up to how much?")

if st.button("Ask", type="primary", disabled=not (choice and question.strip())):
    plan = labels[choice]
    with st.spinner("Reading the policy wording..."):
        result, error = ask_api(question.strip(), plan["insurer"], plan["plan"])
    if error:
        st.error(error)
    else:
        st.session_state.last = (choice, question.strip(), result)

# Show the last answer (kept in session_state, so it survives reruns like clicking an expander)
if "last" in st.session_state:
    policy, asked, result = st.session_state.last
    st.divider()
    st.markdown(f"**{policy}** · *{asked}*")
    if result["found"]:
        st.markdown(result["answer"])
    else:
        st.warning(result["answer"])

    if result["citations"]:
        st.markdown("**Sources** (open the policy at the cited page, or read the excerpt)")
        for c in result["citations"]:
            pages = f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"pp.{c['page_start']}–{c['page_end']}"
            with st.expander(f"{c['label'].split(' ')[0]} {c['section']} · {pages}"):
                st.markdown(f"[Open the policy PDF at page {c['page_start']}]({c['url']})")
                st.text(c["excerpt"] + " ...")
    for w in result["warnings"]:
        st.caption(f"⚠ {w}")
    steps = " · ".join(f"{k.removesuffix('_s')} {v:.1f} s" for k, v in result.get("timings", {}).items())
    by = f" by {result['model']}" if result.get("model") else ""
    st.caption(f"Answered{by} in {result['latency_ms'] / 1000:.1f} s ({steps}) · PolicyLens explains policy wordings; "
               "it is not advice. Your insurer's decision on a claim is final.")

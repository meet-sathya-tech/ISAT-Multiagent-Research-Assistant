import html
import os
import re
import time
from urllib.parse import urlparse

import streamlit as st

st.set_page_config(
    page_title="ISAT Research Crew",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# On Streamlit Cloud the keys live in st.secrets; copy them to environment
# variables BEFORE importing the agents (tools.py reads the Tavily key on import).
try:
    for _key in ("GROQ_API_KEY", "TAVILY_API_KEY", "MODEL_NAME",
                 "SMALL_MODEL_NAME", "VISION_MODEL_NAME"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass  # running locally with a .env file

from src.files import make_thumbnail  # noqa: E402
from src.graph import build_graph  # noqa: E402

MAX_FILES = 6

# ---------------------------------------------------------------------------
# Visual design
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Source+Sans+3:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --ink:#12202b; --muted:#566872; --paper:#f3f5f4; --white:#ffffff; --line:#d9e1df;
  --teal-900:#0c2a30; --teal-700:#14525a; --amber:#f2a93b; --amber-soft:#fdf0d5;
  --ok:#1f9d6b; --ok-soft:#e1f5ec; --warn:#b45f06; --warn-soft:#fdeacf;
}
html, body, .stApp, [class*="css"]{ font-family:'Source Sans 3', sans-serif; color:var(--ink); }
.stApp{ background:var(--paper); }
footer, [data-testid="stToolbar"], [data-testid="stDecoration"]{ display:none; }
.block-container{ padding-top:2rem; padding-bottom:3rem; max-width:1180px; }
:focus-visible{ outline:3px solid var(--amber); outline-offset:2px; }

/* ----- sidebar ----- */
[data-testid="stSidebar"]{ background:var(--teal-900); }
.brand{ display:flex; align-items:center; gap:12px; margin:4px 0 22px; }
.mono-badge{
  width:46px; height:46px; border-radius:11px; background:var(--amber); color:var(--teal-900);
  display:grid; place-items:center; font-family:'Sora',sans-serif; font-weight:700; font-size:.82rem;
  letter-spacing:.5px;
}
.brand-text{ color:#e8f1ef; font-family:'Sora',sans-serif; font-weight:600; font-size:1.05rem; line-height:1.2; }
.brand-text small{ display:block; font-family:'Source Sans 3',sans-serif; font-weight:400; opacity:.7; font-size:.85rem; }
[data-testid="stSidebar"] label p{ color:#e8f1ef; font-weight:600; }
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small{ color:#a9bfbb; }

/* ----- buttons ----- */
.stButton > button, .stDownloadButton > button{
  font-family:'Sora',sans-serif; font-weight:600; border-radius:9px; transition:transform .08s;
}
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"]{
  background:var(--amber); color:var(--teal-900); border:none; padding:.6rem 1rem;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover{
  background:#f7b954; color:var(--teal-900); transform:translateY(-1px);
}
button[data-testid="stBaseButton-primary"]:disabled{ background:#5c7c80; color:#c9d8d6; }

/* ----- masthead ----- */
.masthead{ display:flex; align-items:center; gap:18px; margin-bottom:.4rem; }
.masthead .mono-badge{ width:58px; height:58px; border-radius:14px; font-size:.95rem; }
.title{ font-family:'Sora',sans-serif; font-weight:700; font-size:clamp(1.9rem,4vw,2.6rem); line-height:1.1; letter-spacing:-.5px; }
.subtitle{ color:var(--muted); font-size:1.08rem; max-width:46rem; margin:.5rem 0 1.4rem; }

/* ----- pipeline ----- */
.pipeline{ display:grid; grid-template-columns:repeat(5,1fr); margin:1.2rem 0 1rem; }
.stage{ position:relative; text-align:center; padding:0 8px; }
.stage:not(:last-child)::after{
  content:""; position:absolute; top:19px; left:calc(50% + 25px); width:calc(100% - 50px);
  height:2px; background:var(--line);
}
.stage.done:not(:last-child)::after{ background:var(--ok); }
.dot{
  position:relative; z-index:1; width:38px; height:38px; margin:0 auto; border-radius:50%;
  display:grid; place-items:center; background:var(--white); border:2px solid var(--line);
  color:var(--muted); font-family:'Sora',sans-serif; font-weight:600;
}
.stage.running .dot{ border-color:var(--amber); background:var(--amber-soft); color:var(--ink); animation:ring 1.4s ease-out infinite; }
.stage.done .dot{ background:var(--ok); border-color:var(--ok); color:#fff; }
.stage.skipped .dot{ border-style:dashed; }
@keyframes ring{ 0%{ box-shadow:0 0 0 0 rgba(242,169,59,.55); } 100%{ box-shadow:0 0 0 13px rgba(242,169,59,0); } }
@media (prefers-reduced-motion:reduce){ .stage.running .dot{ animation:none; } }
.s-name{ font-family:'Sora',sans-serif; font-weight:600; margin-top:10px; }
.s-role{ color:var(--muted); font-size:.88rem; }
.s-note{ margin-top:6px; font-size:.88rem; font-weight:600; min-height:2.6em; }
.stage.pending .s-note, .stage.skipped .s-note{ color:var(--muted); font-weight:400; }
@media (max-width:820px){
  .pipeline{ grid-template-columns:1fr; gap:14px; }
  .stage{ text-align:left; display:grid; grid-template-columns:48px 1fr; }
  .stage::after{ display:none; }
  .dot{ margin:0; grid-row:span 3; }
  .s-name{ margin-top:0; }
}

/* ----- activity log ----- */
.log{
  background:var(--white); border:1px solid var(--line); border-radius:10px;
  padding:8px 16px; max-height:230px; overflow:auto;
}
.log-row{ display:flex; gap:14px; padding:6px 0; border-bottom:1px solid #edf1f0; font-size:.95rem; }
.log-row:last-child{ border-bottom:none; }
.log-row time{ font-family:'JetBrains Mono',monospace; font-size:.8rem; color:var(--muted); min-width:66px; padding-top:2px; }

/* ----- empty state and facts ----- */
.panel{ background:var(--white); border:1px solid var(--line); border-radius:12px; padding:20px 24px; margin-top:1.2rem; }
.panel h3{ font-family:'Sora',sans-serif; font-size:1.1rem; margin:0 0 .6rem; }
.panel ul{ margin:0; padding-left:1.1rem; color:var(--muted); line-height:1.8; }
.facts{
  background:var(--white); border:1px solid var(--line); border-left:5px solid var(--ok);
  border-radius:10px; padding:12px 18px; margin:1.2rem 0; font-weight:600;
}

/* ----- results ----- */
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"]{ font-family:'Sora',sans-serif; font-weight:600; padding:10px 16px; height:auto; }
.stTabs [aria-selected="true"]{ color:var(--teal-700); }
.st-key-report_box{
  background:var(--white); border:1px solid var(--line); border-radius:12px;
  padding:2rem 2.4rem; margin:1rem 0; font-size:1.06rem; line-height:1.7;
}
.st-key-report_box h1, .st-key-report_box h2, .st-key-report_box h3{ font-family:'Sora',sans-serif; letter-spacing:-.3px; }
.sec{ font-family:'Sora',sans-serif; font-weight:600; font-size:1.05rem; margin:1.2rem 0 .6rem; }
.filebox{
  width:88px; height:88px; border-radius:10px; background:var(--teal-900); color:var(--amber);
  display:grid; place-items:center; font-family:'Sora',sans-serif; font-weight:700;
}
.fname{ font-weight:700; }
.fmeta{ color:var(--muted); font-size:.92rem; margin-bottom:6px; }
.chip{ display:inline-block; border-radius:999px; padding:2px 12px; font-size:.85rem; font-weight:700; margin-right:8px; }
.chip.ok{ background:var(--ok-soft); color:#146c49; }
.chip.warn{ background:var(--warn-soft); color:var(--warn); }
.chip.plain{ background:#e6ecea; color:var(--ink); }
.src{
  display:block; text-decoration:none; color:var(--ink); background:var(--white);
  border:1px solid var(--line); border-radius:10px; padding:10px 16px; margin-bottom:10px; font-weight:600;
}
.src:hover{ border-color:var(--teal-700); background:#f0f6f5; }
.src span{ display:block; color:var(--muted); font-weight:400; font-size:.88rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Pipeline definition and small helpers
# ---------------------------------------------------------------------------
STAGES = [
    ("intake", "Intake", "Reads files"),
    ("researcher", "Research", "Searches the web"),
    ("summarizer", "Synthesis", "Combines evidence"),
    ("writer", "Writing", "Drafts the report"),
    ("reviewer", "Review", "Checks the draft"),
]
DEFAULT_NOTE = {"pending": "Waiting", "running": "Working", "done": "Done", "skipped": "Skipped"}


def pipeline_html(stage, notes):
    cells = []
    for i, (key, name, role) in enumerate(STAGES, 1):
        s = stage[key]
        mark = "✓" if s == "done" else ("–" if s == "skipped" else str(i))
        note = notes.get(key) or DEFAULT_NOTE[s]
        cells.append(
            f'<div class="stage {s}"><div class="dot">{mark}</div>'
            f'<div class="s-name">{name}</div><div class="s-role">{role}</div>'
            f'<div class="s-note">{html.escape(note)}</div></div>'
        )
    return '<div class="pipeline">' + "".join(cells) + "</div>"


def log_html(entries, limit=None):
    rows = entries[-limit:] if limit else entries
    if not rows:
        return ""
    body = "".join(
        f'<div class="log-row"><time>{t}</time><div>{html.escape(m)}</div></div>'
        for t, m in rows
    )
    return f'<div class="log">{body}</div>'


def clean(md):
    """Small models sometimes put <br> inside tables; show them as plain text."""
    return re.sub(r"<br\s*/?>", "; ", md or "")


def draw(stage_slot, log_slot, stage, notes, log, limit=6):
    stage_slot.markdown(pipeline_html(stage, notes), unsafe_allow_html=True)
    log_slot.markdown(log_html(log, limit), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar: all the inputs
# ---------------------------------------------------------------------------
st.session_state.setdefault("topic", "")
st.session_state.setdefault("use_web", True)

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="mono-badge">ISAT</div>'
        '<div class="brand-text">Research Crew<small>Inputs</small></div></div>',
        unsafe_allow_html=True,
    )
    st.text_area(
        "Research question",
        key="topic",
        height=120,
        placeholder="e.g. How accurate is AI at detecting breast cancer?",
    )
    st.file_uploader(
        "Documents and images",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="files",
        help="PDFs are read as text. Images are described by a vision model.",
    )
    st.toggle("Search the web", key="use_web")

    topic_in = st.session_state.topic.strip()
    n_files = len(st.session_state.get("files") or [])
    can_run = bool(topic_in or n_files) and (st.session_state.use_web or n_files > 0)
    run = st.button("Start research", type="primary", use_container_width=True, disabled=not can_run)

    if n_files > MAX_FILES:
        st.warning(f"Only the first {MAX_FILES} files will be used.")
    if not st.session_state.use_web and n_files == 0:
        st.caption("Add a file or turn on web search.")
    st.caption(f"Up to {MAX_FILES} files, 10 MB each. PDFs: first 25 pages.")

# ---------------------------------------------------------------------------
# Main: header, pipeline, live log
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="masthead"><div class="mono-badge">ISAT</div>'
    '<div class="title">ISAT Research Crew</div></div>'
    '<div class="subtitle">Ask a question, add PDFs and images, or both. Five AI agents '
    "read your material, search the web, and write a cited report.</div>",
    unsafe_allow_html=True,
)

stage_slot = st.empty()
log_slot = st.empty()
result = st.session_state.get("result")

if not run:
    if result:
        draw(stage_slot, log_slot, result["stage"], result["notes"], result["log"])
    else:
        idle = {k: "pending" for k, _, _ in STAGES}
        draw(stage_slot, log_slot, idle, {}, [])
        st.markdown(
            '<div class="panel"><h3>What you can give the crew</h3><ul>'
            "<li>A question typed in the sidebar</li>"
            "<li>One or more PDFs, such as papers, reports or notes</li>"
            "<li>Images such as charts, screenshots or photographed pages</li>"
            "<li>Any mix of these. Turn off web search to analyse only your files.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Run the crew
# ---------------------------------------------------------------------------
if run:
    from_ui_files = (st.session_state.get("files") or [])[:MAX_FILES]
    uploads, previews = [], []
    for f in from_ui_files:
        data = f.getvalue()
        kind = "pdf" if f.name.lower().endswith(".pdf") else "image"
        uploads.append({"name": f.name, "kind": kind, "data": data})
        thumb = None
        if kind == "image":
            try:
                thumb = make_thumbnail(data)
            except Exception:
                thumb = None
        previews.append({"name": f.name, "kind": kind, "thumb": thumb})

    topic = topic_in or "Summary and analysis of the uploaded material"
    use_web = st.session_state.use_web

    stage = {k: "pending" for k, _, _ in STAGES}
    notes = {k: "" for k, _, _ in STAGES}
    log = []

    def push(message):
        log.append((time.strftime("%H:%M:%S"), message))
        draw(stage_slot, log_slot, stage, notes, log)

    stage["intake"] = "running"
    notes["intake"] = f"Reading {len(uploads)} file(s)" if uploads else "No files to read"
    push("Crew started")

    started = time.time()
    final, drafts = {}, 0
    init = {"topic": topic, "use_web": use_web, "uploads": uploads}

    try:
        for step in build_graph().stream(init, stream_mode="updates"):
            for node, update in step.items():
                final.update(update)
                stage[node] = "done"
                nxt, nxt_note = None, ""

                if node == "intake":
                    docs = update.get("documents", [])
                    n_ok = sum(1 for d in docs if d["ok"])
                    if docs:
                        notes[node] = f"{n_ok} of {len(docs)} files read"
                        push(f"Intake: {n_ok} of {len(docs)} files read")
                    else:
                        notes[node] = "No files"
                        push("Intake: no files, moving on")
                    if use_web:
                        nxt = "researcher"
                    else:
                        stage["researcher"] = "skipped"
                        notes["researcher"] = "Web search off"
                        nxt = "summarizer"

                elif node == "researcher":
                    n_src = len(update.get("sources", []))
                    n_q = len(update.get("queries", []))
                    notes[node] = f"{n_src} sources found"
                    push(f"Research: {n_src} sources from {n_q} searches")
                    nxt = "summarizer"

                elif node == "summarizer":
                    notes[node] = "Findings ready"
                    push("Synthesis: evidence combined")
                    nxt = "writer"

                elif node == "writer":
                    drafts += 1
                    notes[node] = f"Draft {drafts} ready"
                    push(f"Writing: draft {drafts} ready")
                    nxt = "reviewer"

                elif node == "reviewer":
                    approved = bool(update.get("report_ok"))
                    rounds = update.get("revisions", 0)
                    feedback = (update.get("feedback") or "").strip()
                    if feedback.startswith("Review skipped"):
                        notes[node] = "Review skipped"
                        push(feedback)
                    elif approved:
                        notes[node] = "Approved"
                        push("Review: approved")
                    elif rounds >= 2:
                        notes[node] = "Revision limit reached"
                        push("Review: some issues remain, revision limit reached")
                    else:
                        notes[node] = "Changes requested"
                        push("Review: changes requested. " + feedback[:140])
                        nxt, nxt_note = "writer", f"Revision {rounds}"

                if nxt:
                    stage[nxt] = "running"
                    notes[nxt] = nxt_note
                draw(stage_slot, log_slot, stage, notes, log)
    except Exception as e:
        message = str(e)
        if "429" in message or "rate" in message.lower():
            st.error("The free tier hit its rate limit. Wait a minute, then start again.")
        elif "413" in message or "too large" in message.lower():
            st.error("A file was too large for the model. Try fewer or smaller files.")
        else:
            st.error(f"The run stopped with an error: {message}")
        st.stop()

    st.session_state.result = {
        "topic": topic,
        "use_web": use_web,
        "report": final.get("report", ""),
        "sources": final.get("sources", []),
        "queries": final.get("queries", []),
        "summary": final.get("summary", ""),
        "feedback": final.get("feedback", ""),
        "documents": final.get("documents", []),
        "previews": previews,
        "drafts": drafts,
        "seconds": round(time.time() - started),
        "stage": stage,
        "notes": notes,
        "log": log,
    }
    result = st.session_state.result
    st.toast("Report ready")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if result:
    docs = result["documents"]
    parts = []
    if result["use_web"]:
        parts.append(f"{len(result['sources'])} web sources")
    if docs:
        n_ok = sum(1 for d in docs if d["ok"])
        parts.append(f"{n_ok} of {len(docs)} uploaded files used")
    parts.append(f"{result['drafts']} draft{'' if result['drafts'] == 1 else 's'}")
    parts.append(f"{result['seconds']} seconds")
    st.markdown(f'<div class="facts">Report ready. {", ".join(parts)}.</div>', unsafe_allow_html=True)

    tab_report, tab_sources, tab_trace = st.tabs(["Report", "Sources and files", "Agent trace"])

    with tab_report:
        with st.container(key="report_box"):
            st.markdown(clean(result["report"]))
        st.download_button(
            "Download report (.md)",
            result["report"],
            file_name="isat_research_report.md",
            key="download_report",
        )

    with tab_sources:
        if docs:
            st.markdown('<div class="sec">Uploaded files</div>', unsafe_allow_html=True)
            for i, d in enumerate(docs):
                preview = result["previews"][i] if i < len(result["previews"]) else {}
                c1, c2 = st.columns([1, 6])
                with c1:
                    if preview.get("thumb"):
                        st.image(preview["thumb"], width=88)
                    else:
                        label = "PDF" if d["kind"] == "pdf" else "IMG"
                        st.markdown(f'<div class="filebox">{label}</div>', unsafe_allow_html=True)
                with c2:
                    chip = '<span class="chip ok">Read</span>' if d["ok"] else '<span class="chip warn">Not used</span>'
                    st.markdown(
                        f'{chip}<span class="fname">[{d["label"]}] {html.escape(d["name"])}</span>'
                        f'<div class="fmeta">{html.escape(d["info"])}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander("What the Intake agent extracted"):
                        st.markdown(clean(d["notes"]))

        if result["sources"]:
            st.markdown('<div class="sec">Web sources</div>', unsafe_allow_html=True)
            cards = []
            for i, s in enumerate(result["sources"], 1):
                domain = urlparse(s["url"]).netloc.replace("www.", "")
                cards.append(
                    f'<a class="src" href="{html.escape(s["url"], quote=True)}" target="_blank" '
                    f'rel="noopener">[{i}] {html.escape(s["title"])}<span>{html.escape(domain)}</span></a>'
                )
            st.markdown("".join(cards), unsafe_allow_html=True)

        if not docs and not result["sources"]:
            st.info("No sources were used for this report.")

    with tab_trace:
        if result["queries"]:
            st.markdown('<div class="sec">Search queries from the Research agent</div>', unsafe_allow_html=True)
            st.markdown(
                "".join(f'<span class="chip plain">{html.escape(q)}</span>' for q in result["queries"]),
                unsafe_allow_html=True,
            )
        with st.expander("Findings passed to the Writer"):
            st.markdown(clean(result["summary"]))
        st.markdown('<div class="sec">Last reviewer note</div>', unsafe_allow_html=True)
        st.write(result["feedback"] or "No notes.")
        st.markdown('<div class="sec">Activity log</div>', unsafe_allow_html=True)
        st.markdown(log_html(result["log"]), unsafe_allow_html=True)

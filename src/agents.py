from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from .files import extract_pdf_text, chunk_text, image_to_data_url
from .llm import get_llm, get_vision_llm, text_of
from .state import ResearchState
from .tools import web_search

NO_FORMAT = "Do not use tables or HTML tags; use markdown headings and bullet lists."


def _structured(schema, system: str, human: str, max_tokens: int = 1500):
    """Ask the small model for a validated object. Tries two methods because
    models differ in which structured-output method they support."""
    last = None
    for method in ("json_schema", "function_calling"):
        try:
            llm = get_llm(small=True, max_tokens=max_tokens).with_structured_output(
                schema, method=method
            )
            return llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
        except Exception as e:  # try the next method
            last = e
    raise last


# ---------------------------------------------------------------------------
# Agent 0: Intake. Reads uploaded PDFs and images and turns them into notes.
# ---------------------------------------------------------------------------
def _summarize_pdf(name: str, text: str) -> str:
    llm = get_llm(small=True, max_tokens=1200)
    notes = []
    for chunk in chunk_text(text, 8000)[:3]:  # at most 3 chunks per document
        reply = llm.invoke([
            SystemMessage(content=(
                "You extract key points from a document excerpt. List the main "
                "claims, numbers, methods and conclusions in at most 150 words. "
                "Use only the excerpt. " + NO_FORMAT
            )),
            HumanMessage(content=f"File: {name}\n\n{chunk}"),
        ])
        notes.append(text_of(reply))
    return "\n".join(n for n in notes if n)


def _describe_image(data: bytes) -> str:
    reply = get_vision_llm().invoke([
        HumanMessage(content=[
            {"type": "text", "text": (
                "Describe this image for a researcher in at most 200 words. "
                "Transcribe any visible text exactly. For charts or tables, give "
                "the key values and trends. For photos or diagrams, explain what "
                "they show."
            )},
            {"type": "image_url", "image_url": {"url": image_to_data_url(data)}},
        ])
    ])
    return text_of(reply)


def intake(state: ResearchState) -> dict:
    documents = []
    for i, up in enumerate(state.get("uploads") or [], 1):
        doc = {"label": f"D{i}", "name": up["name"], "kind": up["kind"],
               "notes": "", "ok": False, "info": ""}
        try:
            if up["kind"] == "pdf":
                text, read, total = extract_pdf_text(up["data"])
                doc["info"] = f"{read} of {total} pages read"
                if len(text) < 200:
                    doc["notes"] = ("No readable text found. This is probably a "
                                    "scanned PDF; try uploading its pages as images.")
                else:
                    doc["notes"] = _summarize_pdf(up["name"], text)
                    doc["ok"] = bool(doc["notes"])
            else:
                doc["notes"] = _describe_image(up["data"])
                doc["ok"] = bool(doc["notes"])
        except Exception as e:
            doc["notes"] = f"Could not read this file: {e}"
        documents.append(doc)

    digest = "\n\n".join(
        f"[{d['label']}] {d['name']}\n{d['notes']}" for d in documents if d["ok"]
    )
    return {"documents": documents, "doc_notes": digest}


# ---------------------------------------------------------------------------
# Agent 1: Research. Plans searches and queries the web.
# ---------------------------------------------------------------------------
class QueryPlan(BaseModel):
    queries: list[str] = Field(description="3 diverse, specific web search queries")


def researcher(state: ResearchState) -> dict:
    context = state["topic"]
    if state.get("doc_notes"):
        context += "\n\nThe user also uploaded material. Digest:\n" + state["doc_notes"][:2500]

    plan = _structured(
        QueryPlan,
        "You are a research planner. Given a topic, produce 3 diverse search "
        "queries that together cover: background, recent developments, and "
        "criticisms or challenges. If uploaded material is described, also "
        "search for related work or claims worth verifying.",
        context,
    )

    sources, seen = [], set()
    for q in plan.queries:
        try:
            results = web_search(q)
        except Exception:
            continue  # one failed search should not stop the run
        for result in results:
            if result["url"] not in seen:
                seen.add(result["url"])
                sources.append(result)

    return {"queries": plan.queries, "sources": sources}


# ---------------------------------------------------------------------------
# Agent 2: Synthesis. Combines web sources and file notes into findings.
# ---------------------------------------------------------------------------
def summarizer(state: ResearchState) -> dict:
    sources = state.get("sources") or []
    doc_notes = (state.get("doc_notes") or "")[:6000]

    if not sources and not doc_notes:
        return {"summary": "No usable material was found for this topic."}

    numbered = "\n\n".join(
        f"[{i + 1}] {s['title']} ({s['url']})\n{s['content']}"
        for i, s in enumerate(sources)
    ) or "None"

    reply = get_llm(max_tokens=2000).invoke([
        SystemMessage(content=(
            "You are a research analyst. Combine the web sources (cited as [1], "
            "[2]...) and the uploaded-file notes (cited as [D1], [D2]...) into key "
            "findings grouped by theme. After each claim cite its source. Use ONLY "
            "the provided material. Note any conflicts, including between uploaded "
            "files and web sources. Do not invent facts. " + NO_FORMAT
        )),
        HumanMessage(content=(
            f"Topic: {state['topic']}\n\nWeb sources:\n{numbered}"
            f"\n\nUploaded files:\n{doc_notes or 'None'}"
        )),
    ])
    return {"summary": text_of(reply)}


# ---------------------------------------------------------------------------
# Agent 3: Writer. Produces (and revises) the final report.
# ---------------------------------------------------------------------------
def writer(state: ResearchState) -> dict:
    references = [
        f"[{i + 1}] {s['title']} - {s['url']}"
        for i, s in enumerate(state.get("sources") or [])
    ]
    references += [
        f"[{d['label']}] {d['name']} (uploaded file)"
        for d in state.get("documents") or [] if d["ok"]
    ]

    prompt = f"Topic: {state['topic']}\n\nFindings:\n{state['summary']}"
    if state.get("feedback") and state.get("report"):
        previous = state["report"].split("\n## References")[0]
        prompt += (
            f"\n\nYour previous draft:\n{previous}"
            f"\n\nReviewer feedback to address:\n{state['feedback']}"
        )

    reply = get_llm(temperature=0.3, max_tokens=2500).invoke([
        SystemMessage(content=(
            "You are a professional report writer. Write a well-structured markdown "
            "report with: a title, an executive summary, 3-4 sections with "
            "headings, and a conclusion. Keep the [n] and [Dn] citations. Do not "
            "add facts that are not in the findings. If reviewer feedback is "
            "given, revise the draft to fix it. Do not write a References section; "
            "it is added automatically. " + NO_FORMAT
        )),
        HumanMessage(content=prompt),
    ])

    report = text_of(reply) + "\n\n## References\n" + "\n".join(references)
    return {"report": report}


# ---------------------------------------------------------------------------
# Agent 4: Reviewer. Approves the report or sends it back with feedback.
# ---------------------------------------------------------------------------
class Review(BaseModel):
    approved: bool
    feedback: str = Field(description="What to fix, if not approved")


def reviewer(state: ResearchState) -> dict:
    rounds = state.get("revisions", 0) + 1
    try:
        r = _structured(
            Review,
            "Critique this report for unsupported claims, missing citations, and "
            "poor structure. Citations like [3] are web sources and [D1] are "
            "uploaded files; both are valid. Approve if the report is solid, and "
            "only request changes that matter.",
            state["report"],
            max_tokens=3000,
        )
        return {"report_ok": r.approved, "feedback": r.feedback, "revisions": rounds}
    except Exception as e:
        # A failed review must not throw away a finished report ("fail open").
        return {
            "report_ok": True,
            "feedback": f"Review skipped: the reviewer model failed ({type(e).__name__}).",
            "revisions": rounds,
        }

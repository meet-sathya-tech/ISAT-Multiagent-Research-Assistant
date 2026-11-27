from typing import TypedDict, List


class ResearchState(TypedDict, total=False):
    # inputs
    topic: str           # the question typed by the user
    use_web: bool        # should the Research agent search the web?
    uploads: List[dict]  # raw files: {"name", "kind": "pdf" | "image", "data": bytes}

    # written by the Intake agent
    documents: List[dict]  # per file: {"label", "name", "kind", "notes", "ok", "info"}
    doc_notes: str         # all file notes joined into one digest

    # written by the Research agent
    queries: List[str]
    sources: List[dict]

    # written by the later agents
    summary: str
    report: str
    report_ok: bool
    feedback: str
    revisions: int

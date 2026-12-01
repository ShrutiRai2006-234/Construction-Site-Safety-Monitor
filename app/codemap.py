"""Code map API: topic -> file:line, read-only source viewer, and "open in editor".
Line numbers are found by searching for each place's text on every request (configs/code_map.yaml), so they don't go stale.
Security: read-only; only project source files (SOURCE_DIRS / root-level docs) with SOURCE_EXT; data, weights, outputs and
.git are refused; files are never executed (an editor is launched with the path as an argument, never os.startfile)."""
import shutil, subprocess
from pathlib import Path
from urllib.parse import urlsplit
import yaml
from fastapi import APIRouter, Body, HTTPException, Request

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "configs/code_map.yaml"
SOURCE_DIRS = {"csm", "tools", "app", "tests", "configs"}
SOURCE_EXT = {".py", ".yaml", ".yml", ".bat", ".txt", ".md"}
REFUSED = {"data", "models", "experiments", "reports", ".git", "__pycache__", ".pytest_cache"}
LOCAL = {"127.0.0.1", "localhost"}
router = APIRouter()


def check_local(req: Request):
    """Host must be loopback (blocks DNS rebinding); a cross-site Origin is refused (blocks other websites)."""
    host = urlsplit("//" + req.headers.get("host", "")).hostname
    origin = req.headers.get("origin")
    if host not in LOCAL or (origin and urlsplit(origin).hostname not in LOCAL):
        raise HTTPException(403, "local requests only")


def safe_path(rel: str) -> Path:
    """Repository-relative path -> resolved source file, or 403/404."""
    rel = (rel or "").replace("\\", "/")
    if not rel or rel.startswith("/") or ":" in rel: raise HTTPException(403, "relative project paths only")
    p = (ROOT / rel).resolve()
    if not p.is_relative_to(ROOT): raise HTTPException(403, "outside the repository")
    parts = p.relative_to(ROOT).parts
    if any(x in REFUSED for x in parts) or p.suffix.lower() not in SOURCE_EXT or (len(parts) > 1 and parts[0] not in SOURCE_DIRS):
        raise HTTPException(403, "not a project source file")
    if not p.is_file(): raise HTTPException(404, "file not found")
    return p


def source_files():
    yield from (p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in SOURCE_EXT)
    for d in sorted(SOURCE_DIRS):
        yield from (p for p in sorted((ROOT / d).rglob("*")) if p.is_file() and p.suffix.lower() in SOURCE_EXT and not REFUSED & set(p.relative_to(ROOT).parts))


def find_line(lines, text, after=None):
    """1-based number of the first line containing text (searched after the first line containing `after`), or None."""
    start = 0
    if after:
        start = next((i + 1 for i, l in enumerate(lines) if after in l), None)
        if start is None: return None
    return next((i + 1 for i in range(start, len(lines)) if text in lines[i]), None)


def resolve(place):
    try: lines = safe_path(place["file"]).read_text(encoding="utf8", errors="replace").splitlines()
    except HTTPException: lines = []
    return {**place, "line": find_line(lines, place["text"], place.get("after"))}


def load_topics():
    return yaml.safe_load(MAP.read_text(encoding="utf8"))["topics"]


def matches(topic, q):
    hay = " ".join([topic["title"], topic["group"], topic["summary"], *topic["keywords"]]).lower()
    return q in hay or all(w in hay for w in q.split())


@router.get("/api/codemap")
def codemap(req: Request, q: str = ""):
    check_local(req); q = q.strip().lower()
    hits = [{**t, "places": [resolve(p) for p in t["places"]]} for t in load_topics() if not q or matches(t, q)]
    fallback = []
    if q and not hits:  # no topic: plain-text search of the source
        for p in source_files():
            for i, l in enumerate(p.read_text(encoding="utf8", errors="replace").splitlines(), 1):
                if q in l.lower():
                    fallback.append({"file": p.relative_to(ROOT).as_posix(), "line": i, "text": l.strip()[:160]})
                    if len(fallback) >= 100: break
            if len(fallback) >= 100: break
    return {"query": q, "topics": hits, "fallback": fallback}


@router.get("/api/codemap/file")
def view_file(req: Request, path: str):
    check_local(req); p = safe_path(path)
    return {"path": p.relative_to(ROOT).as_posix(), "lines": p.read_text(encoding="utf8", errors="replace").splitlines()}


@router.post("/api/codemap/open")
def open_in_editor(req: Request, body: dict = Body(...)):
    check_local(req); p = safe_path(body.get("path", ""))
    try: line = max(1, int(body.get("line") or 1))
    except (TypeError, ValueError): raise HTTPException(400, "line must be a number")
    code = shutil.which("code")
    if code: subprocess.Popen([code, "--goto", f"{p}:{line}"], cwd=ROOT); return {"editor": "code", "path": str(p), "line": line}
    note = shutil.which("notepad") or "notepad.exe"  # opens the file as text; never runs it
    subprocess.Popen([note, str(p)], cwd=ROOT); return {"editor": "notepad", "path": str(p), "line": line}

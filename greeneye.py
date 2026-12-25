"""
Green Eye — LLM-assisted static security analysis with citation and PoC verification.

Runs a multi-stage static analysis pipeline using a local Ollama model:
  1. Optional Semgrep pre-pass for rule-based candidate hints
  2. Structured per-file component and taint-flow extraction
  3. Cross-file context resolution and route-mount mapping
  4. Multi-run self-consistency synthesis with severity calibration
  5. Source citation verification and optional sandboxed PoC execution
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import html
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, unquote, urlsplit

import ollama

try:
    import chromadb
    from sentence_transformers import SentenceTransformer
    HAVE_SEMANTIC_SEARCH = True
except ImportError:
    HAVE_SEMANTIC_SEARCH = False

try:
    import requests
    HAVE_REQUESTS = True
except ImportError:
    HAVE_REQUESTS = False

try:
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language
    HAVE_TREE_SITTER = True
except ImportError:
    HAVE_TREE_SITTER = False

EXT_TO_TS_LANGUAGE = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".java": "java", ".go": "go",
    ".c": "c", ".cpp": "cpp", ".rb": "ruby", ".rs": "rust",
}


# --------------------------------------------------------------------------
# Progress feedback
# --------------------------------------------------------------------------

class Spinner:
    """Context manager displaying a terminal spinner and elapsed timer during
    blocking model or network calls."""

    _FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, label: str):
        self.label = label
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time = 0.0

    def _spin(self) -> None:
        for frame in itertools.cycle(self._FRAMES):
            if self._stop_event.is_set():
                break
            elapsed = time.time() - self._start_time
            sys.stdout.write(f"\r{frame} {self.label} ({elapsed:0.0f}s)  ")
            sys.stdout.flush()
            time.sleep(0.1)

    def __enter__(self) -> "Spinner":
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join()
        elapsed = time.time() - self._start_time
        status = "failed" if exc_type else "done"
        sys.stdout.write(f"\r✓ {self.label} — {status} ({elapsed:0.1f}s)      \n")
        sys.stdout.flush()


class _NullSpinner:
    """Same interface as Spinner, but prints a plain start/done line instead of an
    animated \\r-updating one. Several of these can safely run concurrently on
    different threads (as with --parallel-synthesis) without interleaving and
    garbling each other's terminal output the way concurrent Spinners would."""

    def __init__(self, label: str):
        self.label = label
        self._start_time = 0.0

    def __enter__(self) -> "_NullSpinner":
        self._start_time = time.time()
        print(f"  … {self.label}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed = time.time() - self._start_time
        status = "failed" if exc_type else "done"
        print(f"  ✓ {self.label} — {status} ({elapsed:0.1f}s)")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DEFAULT_MODEL = "qwen3-coder:30b"
SEED = 42

SCANNABLE_EXTENSIONS = {
    ".js", ".ts", ".jsx", ".tsx", ".py", ".rb", ".php",
    ".java", ".go", ".cs", ".c", ".cpp", ".h", ".hpp",
    ".rs", ".sh", ".sql", ".yaml", ".yml", ".tf", ".hcl",
}
SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", "venv", ".venv",
    "dist", "build", "vendor", "target",
}
NEIGHBOR_SKIP_DIRS = SKIP_DIRS | {"test", "tests", "__tests__", "spec", "e2e", "frontend"}
REPO_ROOT_MARKERS = {
    "package.json", "pyproject.toml", "setup.py", "go.mod",
    "Cargo.toml", "pom.xml", ".git",
}
ENTRYPOINT_STEMS = {"server", "app", "main", "index", "routes", "router", "urls"}
MAX_FILE_CHARS = 30_000  # Bounded to fit within num_ctx=16384 alongside prompt and output

# Targeted queries across distinct vulnerability classes to diversify semantic retrieval
RETRIEVAL_QUERIES = [
    "authentication and authorization logic",
    "database queries built from user input",
    "file system access, path handling, and file uploads",
    "deserialization, template rendering, and dynamic code execution",
    "session, token, and credential handling",
]

RETRIEVAL_ALL_THRESHOLD = 80  # below this, skip retrieval capping entirely (see query_many)
MAX_MISSING_CONTEXT_HOPS = 2
SYNTHESIS_RUNS = 3
CONSISTENCY_TEMPERATURE = 0.6
LINE_PROXIMITY_TOLERANCE = 3

# Output budget for a synthesis pass. Up to 25 findings (FINDING_CAP in
# SYNTHESIS_SYSTEM_PROMPT), each with several free-text fields (impact,
# vulnerable_code, exploit_path, poc), plus a free-text "reasoning" scratchpad
# before the findings array, can legitimately need more than the previous 16384
# limit — a dense run was observed hitting done_reason=length at ~16.5k tokens
# with real findings still left to write. SYNTHESIS_NUM_CTX_CEILING must stay
# comfortably above SYNTHESIS_NUM_PREDICT (it has to hold the prompt AND the
# output), or a bigger num_predict just gets starved of room by its own ceiling.
# Raising these costs more VRAM/time per synthesis call (see _estimate_num_ctx) —
# if that becomes a problem on your hardware, lower SYNTHESIS_NUM_PREDICT and/or
# tighten the finding cap in SYNTHESIS_SYSTEM_PROMPT before lowering the ceiling,
# since the ceiling existing to protect output room, not the other way around.
SYNTHESIS_NUM_PREDICT = 24576
SYNTHESIS_NUM_CTX_CEILING = 49152


# --------------------------------------------------------------------------
# Structured output schemas (enforced via Ollama's `format` parameter)
# --------------------------------------------------------------------------

FILE_ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        # Leading scratchpad field allowing chain-of-thought before structured extraction
        "reasoning": {"type": "string"},
        "functionality": {"type": "string"},
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "operational_insight": {"type": "string"},
                    "input_flow": {"type": "string"},
                    "missing_external_context": {"type": "string"},
                    "code_snippet": {"type": "string"},
                },
                "required": ["name", "type", "start_line", "end_line", "code_snippet"],
            },
        },
    },
    "required": ["reasoning", "functionality", "components"],
}

FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        # Leading scratchpad field for exploit-chain analysis before emitting findings
        "reasoning": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"],
                    },
                    "vuln_type": {"type": "string"},
                    "impact": {"type": "string"},
                    "file": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "vulnerable_code": {"type": "string"},
                    "exploit_path": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "poc": {"type": "string"},
                    "requires_local_access": {"type": "boolean"},
                    "requires_auth": {"type": "boolean"},
                },
                "required": [
                    "severity", "vuln_type", "impact", "file",
                    "start_line", "end_line", "vulnerable_code", "poc",
                ],
            },
        },
    },
    "required": ["reasoning", "findings"],
}


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------

@dataclass
class FileNote:
    rel_path: str
    functionality: str
    components: list[dict] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    defined_functions: list[str] = field(default_factory=list)
    reasoning: str = ""
    context_only: bool = False


@dataclass
class Finding:
    severity: str
    vuln_type: str
    impact: str
    file: str
    start_line: int
    end_line: int
    vulnerable_code: str
    exploit_path: list[str]
    poc: str
    requires_local_access: bool = False
    requires_auth: bool = False
    citation_verified: bool = False
    poc_result: Optional[str] = None
    poc_confirmed: Optional[bool] = None
    consistency: str = "1/1 runs"
    original_severity: Optional[str] = None
    label_variants: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Step 0: Semgrep candidate hints
# --------------------------------------------------------------------------

def find_semgrep_candidates(root: Path) -> dict[str, list[str]]:
    """Run `semgrep --config=auto` and return `{rel_path: [hint, ...]}`.
    Returns an empty dict if Semgrep is unavailable on PATH or fails."""
    try:
        result = subprocess.run(
            ["semgrep", "--config=auto", "--json", "--quiet", str(root)],
            capture_output=True, text=True, timeout=300,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {}

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}

    candidates: dict[str, list[str]] = {}
    for item in data.get("results", []):
        try:
            line = item["start"]["line"]
            raw_path = item["path"]
        except (KeyError, TypeError):
            # Malformed or unexpected result shape (e.g. a Semgrep schema change,
            # or a non-finding entry mixed into "results") — skip it rather than
            # taking down the whole scan over one bad item.
            continue
        try:
            rel_path = Path(raw_path).resolve().relative_to(root).as_posix()
        except ValueError:
            rel_path = Path(raw_path).as_posix()
        rule = item.get("check_id", "unknown-rule")
        message = item.get("extra", {}).get("message", "")
        candidates.setdefault(rel_path, []).append(
            f"line {line} (semgrep rule: {rule}): {message}".strip()
        )
    return candidates


# --------------------------------------------------------------------------
# Step 0b: Call-graph, AST symbol, and route-mount extraction
# --------------------------------------------------------------------------

IMPORT_LIKE_RE = re.compile(
    r"""(?:
        from\s+['"]?([./\w-]+)['"]?\s+import  |   # Python / JS: from X import
        import\s+.*?from\s+['"]([./\w-]+)['"]  |   # JS: import X from 'Y'
        require\(['"]([./\w-]+)['"]\)          |   # JS: require('Y')
        import\s+['"]([./\w-]+)['"]                # Go / bare import 'Y'
    )""",
    re.VERBOSE,
)

ROUTE_MOUNT_RE = re.compile(
    r"""(?:
        (?:app|router)\.(?:use|get|post|put|patch|delete|all)\s*\(\s*['"](/[^'"]*)['"] |
        @(?:app|router|bp)\.(?:route|get|post|put|patch|delete)\s*\(\s*['"](/[^'"]*)['"] |
        path\(\s*['"]([^'"]+)['"]
    )""",
    re.VERBOSE,
)


def extract_imports(content: str) -> list[str]:
    """Extract module and relative file references from import statements."""
    refs = []
    for match in IMPORT_LIKE_RE.finditer(content):
        ref = next((g for g in match.groups() if g), None)
        if ref:
            refs.append(ref)
    return refs


def extract_route_mounts(
    files: list[Path], neighbor_files: list[Path], root: Path, max_lines: int = 120
) -> str:
    """Extract URL mount prefixes from entrypoint files (e.g., `server.js`, `app.py`)
    so synthesis can construct full PoC URLs. Looks both at the primary scanned
    `files` (the common case: scanning a whole repo, where the entrypoint is
    scanned directly) and at `neighbor_files` (scanning just a subdirectory of a
    larger repo, where the entrypoint lives one level up and is never otherwise
    analyzed)."""
    entrypoint_files = [f for f in files if f.stem.lower() in ENTRYPOINT_STEMS] + [
        f for f in neighbor_files
        if f.stem.lower() in ENTRYPOINT_STEMS and len(f.relative_to(root.parent).parts) <= 2
    ]
    if not entrypoint_files:
        return ""

    extracted: list[str] = []
    for f in sorted(entrypoint_files):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        rel = _to_rel_posix(f, root)
        for idx, line in enumerate(lines, start=1):
            if ROUTE_MOUNT_RE.search(line):
                extracted.append(f"  {rel}:{idx}: {line.strip()}")
                if len(extracted) >= max_lines:
                    break
        if len(extracted) >= max_lines:
            break

    if not extracted:
        return ""
    return (
        "=== ROUTE MOUNT MAP (extracted from parent entrypoint files) ===\n"
        + "\n".join(extracted)
    )


def extract_function_names_tree_sitter(content: str, extension: str) -> list[str]:
    """Parse source code with Tree-sitter and return defined function/method names."""
    language = EXT_TO_TS_LANGUAGE.get(extension)
    if not HAVE_TREE_SITTER or language is None:
        return []
    try:
        parser = Parser(get_language(language))
    except Exception:
        return []

    source_bytes = content.encode("utf-8", errors="replace")
    tree = parser.parse(source_bytes)
    names = []

    def text_of(node) -> str:
        return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def walk(node):
        if node.type in ("function_declaration", "function_definition", "method_definition"):
            for child in node.children:
                if child.type in ("identifier", "property_identifier"):
                    names.append(text_of(child))
                    break
        elif node.type == "variable_declarator":
            name_node = node.child_by_field_name("name")
            value_node = node.child_by_field_name("value")
            if name_node and value_node and value_node.type in ("arrow_function", "function_expression"):
                names.append(text_of(name_node))
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return names


def resolve_reference(reference: str, known_files: list[Path]) -> Optional[Path]:
    """Resolve a `missing_external_context` reference to a path in `known_files`."""
    candidate = reference.strip().strip("'\"").split()[0] if reference.strip() else ""
    stripped = re.sub(r"^(?:\.\.?/)+", "", candidate).replace("\\", "/")

    if stripped:
        for f in known_files:
            path = f"/{f.as_posix()}"
            if path.endswith((f"/{stripped}", f"/{stripped}{f.suffix}")):
                return f
        for f in known_files:
            if f.stem == Path(stripped).stem:
                return f

    for token in re.findall(r"[\w./-]+\.\w+", reference):
        for f in known_files:
            if f.name == Path(token).name:
                return f
    return None


# --------------------------------------------------------------------------
# Step 1: File discovery
# --------------------------------------------------------------------------

def discover_files(root: Path, skip_dirs: set[str] = SKIP_DIRS) -> list[Path]:
    """Recursively collect scannable source files under `root`."""
    return [
        f for f in root.rglob("*")
        if f.is_file()
        and f.suffix.lower() in SCANNABLE_EXTENSIONS
        and not any(p in f.relative_to(root).parts[:-1] for p in skip_dirs)
    ]


def discover_neighbor_files(root: Path) -> list[Path]:
    """Index sibling files in `root.parent` when `root` is a subdirectory of a
    repository, enabling cross-directory missing-context resolution."""
    parent = root.parent
    if parent == root or not any((parent / m).exists() for m in REPO_ROOT_MARKERS):
        return []
    return [
        f for f in discover_files(parent, skip_dirs=NEIGHBOR_SKIP_DIRS)
        if not f.is_relative_to(root)
    ]


def _to_rel_posix(path: Path, root: Path) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def _estimate_num_ctx(prompt_chars: int, output_budget: int, floor: int, ceiling: int) -> int:
    """Size num_ctx (the model's reserved KV-cache window) to what this specific
    call actually needs, instead of a flat worst-case value. A fixed oversized
    num_ctx forces llama.cpp/Ollama to spill the KV cache out of VRAM into system
    RAM on every call, even tiny ones, which is dramatically slower than keeping
    it resident. ~3 chars/token (conservative) plus the output budget and a
    safety margin for the system prompt and schema overhead, clamped to
    [floor, ceiling] so this never exceeds what was previously a known-safe value."""
    estimated_tokens = (prompt_chars // 3) + output_budget + 2000
    return min(ceiling, max(floor, estimated_tokens))


def with_line_numbers(content: str) -> str:
    """Prefix each line with its 1-indexed line number."""
    lines = content.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines, start=1))


# --------------------------------------------------------------------------
# Step 2: Per-file structured analysis and caching
# --------------------------------------------------------------------------

FILE_SYSTEM_PROMPT = """You analyze source code to extract architecturally significant
components: core logic, state handlers, and user-input entry points.
Skip boilerplate and trivial code entirely (return an empty components list for such files).
For any component that touches user-controlled input, describe its flow from entry to sink.
Also report a component as architecturally significant when it has NO tainted input at all but
still: queries or returns data across multiple users/records without scoping to the requesting
user, returns a list or enumeration of accounts, or returns fields that look sensitive (tokens,
secrets, password/TOTP hashes) even if nominally masked. These are broken-access-control /
bulk-data-exposure bugs — the vulnerability is the ABSENCE of an authorization check, not a
flow from input to sink, so do not skip a handler just because nothing in it is attacker-
controlled. If the handler itself gives no sign of an auth/role check (e.g. no middleware
visible in this file), say so in missing_external_context (e.g. "need to confirm whether this
route is mounted behind an auth/admin-only check in the application entrypoint") rather than assuming one
exists elsewhere.
If understanding a component requires code defined elsewhere, say so explicitly — name the
file, module, or function you'd need, not just "external dependency".
Always include the exact start_line and end_line (1-indexed, matching the numbered
source you were given). code_snippet must be copied character-for-character from those
exact lines in the source you were given — never paraphrased, reformatted, or reconstructed
from memory of similar code, and never lines from the "[... TRUNCATED ...]" marker or beyond it.

Report at most 8 components for this file. If more than 8 are architecturally significant,
keep the 8 most security-relevant ones (user input handling, auth, data access) and drop the rest.

You may be given a list of SEMGREP HINTS: lines a rule-based scanner flagged as
suspicious. Treat these as leads to look at closely, not as confirmed findings —
a hint can be a false positive once you see the surrounding logic, and real
issues can exist at lines no hint points to. Always reason from the code itself.

Fill `reasoning` first, before `functionality` and `components`: briefly work through what
the file does, which parts (if any) touch user input or sensitive operations, and why you
included or excluded specific components — the field after it must follow from this reasoning,
not be decided independently of it.

Respond only with JSON matching the provided schema. Example, for a short file:

INPUT:
FILE: handlers/auth.py
 1 | from app.db import db
 2 | def login(request):
 3 |     q = f"SELECT * FROM accounts WHERE email='{request.form['email']}'"
 4 |     user = db.execute(q)
 5 |     return jsonify(user)

OUTPUT:
{
  "reasoning": "login() reads the email form field directly from the client and splices it into a SQL string with an f-string rather than a parameterized query. That is a user-input entry point with no sanitization before the db.execute sink, so it is architecturally significant. The import on line 1 is trivial.",
  "functionality": "Defines a login handler that queries an account by email.",
  "components": [
    {
      "name": "login",
      "type": "User Input Entrypoint",
      "start_line": 2,
      "end_line": 5,
      "operational_insight": "Handles the login request and queries the accounts table by email.",
      "input_flow": "request.form['email'] enters at line 3, is interpolated into a SQL string, and reaches db.execute() at line 4 with no parameterization.",
      "missing_external_context": "db.execute's implementation (app/db.py) — need to confirm it doesn't sanitize internally.",
      "code_snippet": "def login(request):\\n    q = f\\"SELECT * FROM accounts WHERE email='{request.form['email']}'\\"\\n    user = db.execute(q)\\n    return jsonify(user)"
    }
  ]
}

A second example — a handler with NO tainted input, where the bug is a missing authorization
check rather than a taint flow. Do not treat the absence of req.* usage as a reason to skip it:

INPUT:
FILE: controllers/customers.js
 1 | export async function listCustomers (req, res) {
 2 |   const customers = await Customer.findAll()
 3 |   res.json({ data: customers.map(c => ({ ...c, apiToken: c.apiToken })) })
 4 | }

OUTPUT:
{
  "reasoning": "listCustomers() takes no request parameters and has no tainted input, so a pure taint-flow reading would call it boilerplate. But it queries every customer row with no filter scoping to the requesting user, and returns each customer's full record including the raw API token, over what (from this file alone) appears to be an unauthenticated route. The vulnerability here is the missing authorization/ownership check, not an injection — that's still architecturally significant and must be reported.",
  "functionality": "Defines a handler that returns every customer's full record, including API tokens.",
  "components": [
    {
      "name": "listCustomers",
      "type": "Broken Access Control / Bulk Data Exposure",
      "start_line": 1,
      "end_line": 4,
      "operational_insight": "Returns every row of the customers table, unscoped to the caller, including the raw API token.",
      "input_flow": "None — there is no tainted input here. The issue is the absence of any per-customer scoping or role check before querying and returning all records.",
      "missing_external_context": "Need to confirm whether this route is mounted behind an auth/admin-only check in the application entrypoint or a router-level guard — this file alone shows no such check.",
      "code_snippet": "export async function listCustomers (req, res) {\\n  const customers = await Customer.findAll()\\n  res.json({ data: customers.map(c => ({ ...c, apiToken: c.apiToken })) })\\n}"
    }
  ]
}"""

ANALYSIS_CACHE_VERSION = "v2.4"  # bump whenever FILE_SYSTEM_PROMPT changes

def cache_path_for(root: Path) -> Path:
    """Return a cache file path outside the target repository."""
    digest = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    return Path.home() / ".cache" / "greeneye" / f"{digest}.json"


class AnalysisCache:
    """Content-addressed disk cache for per-file LLM analysis results."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self._data: dict[str, dict] = {}
        self._dirty = False
        if cache_path.exists():
            try:
                self._data = json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def _key(content: str, semgrep_hints: Optional[list[str]], model: str) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"{ANALYSIS_CACHE_VERSION}\0{model}\0".encode())
        hasher.update(content.encode("utf-8", errors="replace"))
        hasher.update("\n".join(semgrep_hints or []).encode())
        return hasher.hexdigest()

    def get(self, content: str, semgrep_hints: Optional[list[str]], model: str) -> Optional[dict]:
        return self._data.get(self._key(content, semgrep_hints, model))

    def set(self, content: str, semgrep_hints: Optional[list[str]], model: str, note_dict: dict) -> None:
        self._data[self._key(content, semgrep_hints, model)] = note_dict
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._data), encoding="utf-8")
        except OSError:
            pass


def analyze_file(
    path: Path,
    rel_path: str,
    model: str,
    progress: str = "",
    semgrep_hints: Optional[list[str]] = None,
    cache: Optional[AnalysisCache] = None,
) -> Optional[FileNote]:
    """Extract security-relevant components and input flows from a single file."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    if cache is not None:
        cached = cache.get(content, semgrep_hints, model)
        if cached is not None:
            cached["rel_path"] = rel_path
            print(f"{progress} {rel_path} -> cache hit".strip())
            return FileNote(**cached)

    analysis_content = content
    if len(analysis_content) > MAX_FILE_CHARS:
        print(f"    WARNING: {rel_path} truncated to {MAX_FILE_CHARS} chars for analysis")
        analysis_content = analysis_content[:MAX_FILE_CHARS] + "\n[... TRUNCATED ...]"

    numbered = with_line_numbers(analysis_content)
    hints_block = ""
    if semgrep_hints:
        hints_block = "\n\nSEMGREP HINTS:\n" + "\n".join(f"- {h}" for h in semgrep_hints)
    prompt = f"FILE: {rel_path}\n\n{numbered}{hints_block}"

    # Floor/ceiling of 4096/16384 preserve the prior behavior as bounds: 16384 was
    # already verified safe for the worst case (a file truncated to MAX_FILE_CHARS),
    # this just stops every smaller file from paying for that worst case too.
    num_ctx = _estimate_num_ctx(
        prompt_chars=len(prompt) + len(FILE_SYSTEM_PROMPT),
        output_budget=4096, floor=4096, ceiling=16384,
    )

    label = f"{progress} analyzing {rel_path}".strip()
    with Spinner(label):
        response = ollama.generate(
            model=model,
            prompt=prompt,
            system=FILE_SYSTEM_PROMPT,
            format=FILE_ANALYSIS_SCHEMA,
            options={"temperature": 0, "seed": SEED, "num_ctx": num_ctx, "num_predict": 4096},
        )

    try:
        data = json.loads(response["response"])
    except (json.JSONDecodeError, KeyError):
        print(f"    WARNING: invalid model output for {rel_path}; file NOT analyzed")
        return None

    if not data.get("components"):
        return None

    note = FileNote(
        rel_path=rel_path,
        functionality=data.get("functionality", ""),
        components=data["components"],
        imports=extract_imports(content),
        defined_functions=extract_function_names_tree_sitter(content, path.suffix.lower()),
        reasoning=data.get("reasoning", ""),
    )
    if cache is not None:
        cache.set(content, semgrep_hints, model, asdict(note))
    return note


def verify_citation(root: Path, note: FileNote, component: dict) -> bool:
    """Verify that `code_snippet` appears at the claimed line range on disk."""
    file_path = (root / note.rel_path).resolve()
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False

    start, end = component.get("start_line", 0), component.get("end_line", 0)
    if start < 1 or end < start or end > len(lines):
        return False

    actual = "\n".join(lines[start - 1:end])
    claimed = component.get("code_snippet", "")

    normalize = lambda s: re.sub(r"\s+", " ", s).strip()
    quoted = normalize(claimed)
    return len(quoted) >= 8 and quoted in normalize(actual)


# --------------------------------------------------------------------------
# Step 3: Semantic context store
# --------------------------------------------------------------------------

class ContextStore:
    """In-memory ChromaDB vector store for indexing and retrieving FileNotes."""

    def __init__(self):
        self.notes: list[FileNote] = []
        self._embedder = None
        self._collection = None
        if HAVE_SEMANTIC_SEARCH:
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self._collection = chromadb.Client().get_or_create_collection(
                name="greeneye", metadata={"hnsw:space": "cosine"}
            )

    def add(self, note: FileNote) -> None:
        self.notes.append(note)
        if self._collection is None:
            return
        text = note.functionality + "\n" + "\n".join(
            c.get("operational_insight", "") for c in note.components
        )
        embedding = self._embedder.encode(text).tolist()
        self._collection.upsert(
            documents=[text],
            ids=[note.rel_path],
            embeddings=[embedding],
            metadatas=[{"rel_path": note.rel_path}],
        )

    def query(self, question: str, k: int = 15) -> list[FileNote]:
        """Return the top-k notes matching `question` by cosine similarity,
        or every note if semantic search isn't available."""
        if self._collection is None:
            return self.notes
        if not self.notes:
            return []
        q_embedding = self._embedder.encode(question).tolist()
        result = self._collection.query(
            query_embeddings=[q_embedding],
            n_results=min(k, len(self.notes)),
        )
        relevant_ids = set(result["ids"][0])
        return [n for n in self.notes if n.rel_path in relevant_ids]

    def query_many(self, questions: list[str], k_each: int = 20) -> list[FileNote]:
        """Run multiple targeted queries and return the deduplicated union.

        For small/medium repos (<= RETRIEVAL_ALL_THRESHOLD files), skip retrieval
        and just hand every analyzed file to synthesis: retrieval exists to keep
        the prompt small for large repos, and capping a routes/ dir that only has
        60 files to 5*10=50 silently drops real files from the scan.
        """
        if self._collection is None or len(self.notes) <= RETRIEVAL_ALL_THRESHOLD:
            return self.notes
        seen: dict[str, FileNote] = {}
        for q in questions:
            for note in self.query(q, k=k_each):
                seen[note.rel_path] = note
        return list(seen.values())

    def render(self, notes: list[FileNote]) -> str:
        """Format selected FileNotes into a structured prompt context block."""
        blocks = []
        for n in notes:
            comp_lines = "\n".join(
                f"  - {c['name']} ({c['type']}) @ {n.rel_path}:{c.get('start_line')}-{c.get('end_line')}: "
                f"{c.get('operational_insight', '')} | input_flow: {c.get('input_flow', 'None')} "
                f"| missing_context: {c.get('missing_external_context', 'None')}\n"
                f"    code: {c.get('code_snippet', '')}"
                for c in n.components
            )
            meta_lines = []
            if n.imports:
                meta_lines.append(f"  imports: {', '.join(n.imports)}")
            if n.defined_functions:
                meta_lines.append(f"  defines: {', '.join(n.defined_functions)}")
            meta_block = ("\n" + "\n".join(meta_lines)) if meta_lines else ""
            header = (
                f"=== {n.rel_path} (DEPENDENCY CONTEXT ONLY — do not report standalone findings "
                f"here unless tainted input from a scanned route reaches an unsafe sink here) ==="
                if n.context_only
                else f"=== {n.rel_path} ==="
            )

            blocks.append(f"{header}{meta_block}\n{n.functionality}\n{comp_lines}")
        return "\n\n".join(blocks)


# --------------------------------------------------------------------------
# Step 4: Multi-run vulnerability synthesis and self-consistency aggregation
# --------------------------------------------------------------------------

SYNTHESIS_SYSTEM_PROMPT = """You audit source code context extracted from a repository
to find real, exploitable vulnerabilities: injection, auth/authz flaws, logic bugs,
XSS/CSRF, race conditions, crypto weaknesses, and info leaks.

Each file block may list `imports` and `defines`, and the context may start with a
ROUTE MOUNT MAP showing how route handlers are mounted on URL prefixes (such as `/api/...`
or `/v1/...`). Use both to:
  1. Reason about cross-file chains explicitly: if file A imports a name that file B defines,
     and A's input_flow sends tainted data toward that name, treat it as one candidate chain.
  2. Use the exact mounted URL path in every PoC (e.g. `GET /api/items/1` rather than
     guessing `GET /items/1`).

Severity calibration (impact AND exploitability, not impact alone):
  - CRITICAL/HIGH: remotely exploitable, no/low authentication required, high reliability.
  - MEDIUM/LOW at most: requires local access, admin privileges, or control over server files.
Set requires_local_access and requires_auth accurately — they gate the severity cap.

False-positive filtering rules:
  - Do not report path traversal when the code effectively confines the path (rejects
    separators, or resolves it and checks it stays inside the base directory), unless the
    given code shows a way around that check.
  - Do not report public client configuration endpoints as information disclosure unless
    they expose secrets, credentials, or internal filesystem paths.
  - Report the function that contains the unsafe sink, not the generic middleware or
    dispatcher that leads to it.

Only report findings you can tie to a specific file and line range from the given context.
Provide a concrete PoC (payload, request, or script) grounded in the actual code shown.
A PoC here is a hypothesis to be tested, not proof — do not claim it is verified.
For SQL injection PoCs specifically, get the exact syntax right or the PoC will fail for
reasons unrelated to whether the vulnerability is real: prefer a boolean payload shaped like
' OR '1'='1'-- (quoting the comparison operands to match the surrounding query's own quoting,
and a trailing space after -- since many SQL engines require one for the comment to parse
correctly) over a bare ' OR 1=1-- — the exact quoting must match the column's type and the
query's existing quote style, which you can see in the vulnerable_code you're citing.

Every PoC MUST be a complete, directly sendable HTTP request — NOT a bare payload, SQL fragment,
or code snippet — in this exact shape, whatever the vulnerability class (including GET requests
with query parameters!):
    METHOD /mounted/path?optional=query
    Header-Name: value
    (blank line)
    <optional body>
For example, a GET search SQLi PoC MUST start with `GET /api/items/search?q=...`, never
just `' OR '1'='1'-- `. Even when the payload itself is XML, YAML, or binary-ish file content,
wrap it in a full HTTP request. For file upload vulnerabilities (e.g. XXE via XML upload or
unsafe YAML deserialization), use multipart/form-data explicitly with a boundary:
    POST /api/upload
    Content-Type: multipart/form-data; boundary=poc123

    --poc123
    Content-Disposition: form-data; name="file"; filename="payload.xml"
    Content-Type: application/xml

    <?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><foo>&xxe;</foo>
    --poc123--
A PoC that omits the `METHOD /path` line cannot be executed by the verifier.

Report at most 25 findings. If more than 25 are plausible, keep the 25 most severe and
most confidently grounded in the given context, and drop the rest rather than padding
the list with marginal or speculative ones.

Each finding's impact and vulnerable_code must be specific to that file's actual code and
input_flow, not a generic description that could apply to any endpoint. If you find yourself
writing nearly the same impact sentence (e.g. "does not validate or sanitize input") for
several different files, that is a signal you are pattern-completing rather than reading
each file's context — stop and either point to the specific unsafe operation in each file's
code_snippet, or drop the weaker ones from that group entirely rather than reporting all of
them with interchangeable wording.

Fill `reasoning` first, before `findings`: work through which files/components look
suspicious and why, which ones you considered but ruled out and on what basis, and how
you arrived at each severity — the findings list must follow from this reasoning, not be
decided independently of it.

Respond only with JSON matching the provided schema. Example, given context containing a
single file block much like the auth.py example from file analysis:

INPUT (context, abbreviated):
=== handlers/auth.py ===
imports: app.db
  - login (User Input Entrypoint) @ handlers/auth.py:2-5: Handles the login request...
    | input_flow: request.form['email'] enters at line 3, interpolated into SQL, reaches db.execute()...
    code: def login(request): ...

OUTPUT:
{
  "reasoning": "login() interpolates the email form field into a SQL string with no parameterization before calling db.execute(). The login endpoint is remotely reachable without authentication, so this qualifies for CRITICAL. db.execute's source is not in the context, but no sanitization is visible, so I treat it as a candidate. The route mount map in this example places login at /api/login.",
  "findings": [
    {
      "severity": "CRITICAL",
      "vuln_type": "SQL Injection",
      "impact": "An unauthenticated attacker can inject SQL through the login email field, potentially bypassing authentication or reading the accounts table.",
      "file": "handlers/auth.py",
      "start_line": 3,
      "end_line": 4,
      "vulnerable_code": "q = f\\"SELECT * FROM accounts WHERE email='{request.form['email']}'\\"\\n    user = db.execute(q)",
      "exploit_path": ["handlers/auth.py:3 — user-controlled email is interpolated into SQL", "handlers/auth.py:4 — the string is executed via db.execute"],
      "poc": "POST /api/login\\nContent-Type: application/x-www-form-urlencoded\\n\\nemail=%27+OR+%271%27%3D%271%27--+&password=x",
      "requires_local_access": false,
      "requires_auth": false
    }
  ]
}"""


def _salvage_truncated_findings(raw_content: str) -> Optional[list[dict]]:
    """When a synthesis response was cut off mid-stream (done_reason=length), the
    model may have already written out several complete, well-formed finding
    objects before running out of budget on the last one. Recover those instead
    of discarding the entire run: walk the "findings" array by brace depth
    (string- and escape-aware, so braces inside quoted text don't miscount) and
    keep every object that closed cleanly before the cutoff; drop only the one
    that was still open when the text ran out.

    Deliberately conservative: only ever returns objects that parse cleanly on
    their own via json.loads, one at a time, so a truncated run can only ever
    contribute a subset of what a complete run would — never fabricated or
    merged content. Returns None if nothing could be salvaged."""
    match = re.search(r'"findings"\s*:\s*\[', raw_content)
    if not match:
        return None

    pos = match.end()
    depth = 0
    in_string = False
    escape = False
    obj_start: Optional[int] = None
    salvaged: list[dict] = []

    for i in range(pos, len(raw_content)):
        ch = raw_content[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                try:
                    salvaged.append(json.loads(raw_content[obj_start:i + 1]))
                except json.JSONDecodeError:
                    pass  # shouldn't happen given balanced braces, but never let one bad object abort the rest
                obj_start = None
        elif ch == "]" and depth == 0:
            break  # array closed cleanly — nothing left to salvage past this point

    return salvaged or None


def _synthesize_once(
    context: str,
    model: str,
    seed: int,
    run_label: str,
    temperature: float = 0.0,
    show_spinner: bool = True,
) -> Optional[list[Finding]]:
    """Execute a single synthesis pass and apply deterministic severity caps."""
    num_ctx = _estimate_num_ctx(
        prompt_chars=len(context) + len(SYNTHESIS_SYSTEM_PROMPT),
        output_budget=SYNTHESIS_NUM_PREDICT,
        floor=SYNTHESIS_NUM_PREDICT,
        ceiling=SYNTHESIS_NUM_CTX_CEILING,
    )

    label = f"synthesizing findings ({run_label}, seed={seed}, temp={temperature})"
    spin = Spinner(label) if show_spinner else _NullSpinner(label)
    with spin:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": f"REPOSITORY CONTEXT:\n\n{context}"},
            ],
            format=FINDING_SCHEMA,
            options={"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": SYNTHESIS_NUM_PREDICT},
        )
    raw_content = response.get("message", {}).get("content", "")
    try:
        data = json.loads(raw_content)
    except json.JSONDecodeError:
        reason = response.get("done_reason", "unknown")
        if reason == "length":
            salvaged = _salvage_truncated_findings(raw_content)
            if salvaged:
                print(
                    f"    WARNING: {run_label} was truncated (done_reason=length, "
                    f"chars={len(raw_content)}); salvaged {len(salvaged)} complete "
                    f"finding(s) before the cutoff, discarding only the incomplete tail"
                )
                data = {"reasoning": "", "findings": salvaged}
            else:
                print(
                    f"    WARNING: {run_label} was truncated (done_reason=length, "
                    f"chars={len(raw_content)}) before any finding completed; run ignored"
                )
                return None
        else:
            print(
                f"    WARNING: {run_label} returned invalid JSON "
                f"(done_reason={reason}, chars={len(raw_content)}); run ignored"
            )
            return None

    reasoning = data.get("reasoning", "")
    if reasoning:
        preview = reasoning[:300] + ("..." if len(reasoning) > 300 else "")
        print(f"    reasoning ({run_label}): {preview}")

    findings = []
    for f in data.get("findings", []):
        if (f.get("requires_local_access") or f.get("requires_auth")) and f["severity"] in ("CRITICAL", "HIGH"):
            f["severity"] = "MEDIUM"
        normalized_file = f["file"].replace("\\", "/")
        while normalized_file.startswith("./"):
            normalized_file = normalized_file[2:]
        findings.append(Finding(
            severity=f["severity"],
            vuln_type=f["vuln_type"],
            impact=f["impact"],
            file=normalized_file,
            start_line=f["start_line"],
            end_line=f["end_line"],
            vulnerable_code=f["vulnerable_code"],
            exploit_path=f.get("exploit_path", []),
            poc=f["poc"],
            requires_local_access=f.get("requires_local_access", False),
            requires_auth=f.get("requires_auth", False),
        ))
    return findings


def _vuln_family(vuln_type: str) -> str:
    """Normalize vulnerability labels into canonical families for cross-run clustering."""
    vt = vuln_type.lower()
    if "xpath" in vt:
        return "xpath_injection"
    if "nosql" in vt:
        return "nosqli"
    if "sql" in vt:
        return "sqli"
    if "traversal" in vt or re.search(r"\bpath\b", vt):
        return "path_traversal"
    if "xss" in vt or "script" in vt:
        return "xss"
    if re.search(r"\beval|\bcommand|\bcode (execution|injection)|\brce\b", vt):
        return "code_exec"
    if "idor" in vt or "object reference" in vt or "access control" in vt:
        return "idor"
    return vt


def _same_location(a: Finding, b: Finding, tolerance: int = LINE_PROXIMITY_TOLERANCE) -> bool:
    """Return True if two findings refer to the same file and either share an exact
    line span or fall within `tolerance` lines under the same vulnerability family."""
    if a.file != b.file:
        return False
    lines_close = (a.start_line <= b.end_line + tolerance) and (b.start_line <= a.end_line + tolerance)
    if not lines_close:
        return False
    exact_overlap = (a.start_line == b.start_line and a.end_line == b.end_line)
    return exact_overlap or (_vuln_family(a.vuln_type) == _vuln_family(b.vuln_type))


CROSS_RUN_FAMILY_MERGE_DISTANCE = 50  # lines; wider than LINE_PROXIMITY_TOLERANCE because
# different runs sometimes flag the same underlying bug at different lines of the
# same handler (e.g. different middleware in the chain). Still capped, and only
# applied across findings that never co-occurred in the same run, so two distinct
# bugs of the same family reported together by one run are never merged.


def _merge_cross_run_family_clusters(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                ra, rb = a["representative"], b["representative"]
                if ra.file != rb.file or _vuln_family(ra.vuln_type) != _vuln_family(rb.vuln_type):
                    continue
                if a["runs_seen"] & b["runs_seen"]:
                    continue  # same run reported both -> genuinely distinct findings
                if abs(ra.start_line - rb.start_line) > CROSS_RUN_FAMILY_MERGE_DISTANCE:
                    continue
                a["runs_seen"] |= b["runs_seen"]
                a["labels"] += b["labels"]
                clusters.pop(j)
                merged = True
                break
            if merged:
                break
    return clusters


def resolve_finding_file(name: str, notes: list[FileNote]) -> str:
    """Map the file name a model reported onto an analyzed file. The model sometimes
    names a function instead of the file that defines it, so fall back to the
    functions recorded by tree-sitter."""
    if any(n.rel_path == name for n in notes):
        return name
    resolved = resolve_reference(name, [Path(n.rel_path) for n in notes])
    if resolved is not None:
        return resolved.as_posix()
    stem = Path(name).stem
    return next((n.rel_path for n in notes if stem in n.defined_functions), name)


def synthesize_findings(
    context: str, model: str, runs: int = SYNTHESIS_RUNS,
    notes: Optional[list[FileNote]] = None,
    parallel: bool = False,
) -> list[Finding]:
    """Run synthesis `runs` times and cluster findings by file, line proximity,
    and vulnerability family across runs.

    The `runs` passes are fully independent (different seeds/temperatures over
    the same fixed context), so with `parallel=True` they're submitted to Ollama
    concurrently instead of one after another. This only helps if the Ollama
    server actually has the VRAM/`OLLAMA_NUM_PARALLEL` headroom to serve more than
    one request on this model at once — if not, Ollama just serializes them
    anyway (or worse, two concurrent contexts fight over the same VRAM and both
    slow down), so this defaults to off."""
    requested_runs = max(runs, 1)
    run_specs = [(SEED, "run 1/primary", 0.0)] + [
        (SEED + i, f"run {i + 1}/{requested_runs} (consistency)", CONSISTENCY_TEMPERATURE)
        for i in range(1, requested_runs)
    ]

    if parallel and requested_runs > 1:
        print(f"    running {requested_runs} synthesis passes in parallel")
        with concurrent.futures.ThreadPoolExecutor(max_workers=requested_runs) as pool:
            futures = [
                pool.submit(_synthesize_once, context, model, seed, label, temp, show_spinner=False)
                for seed, label, temp in run_specs
            ]
            attempts = [f.result() for f in futures]
    else:
        attempts = [
            _synthesize_once(context, model, seed, label, temperature=temp)
            for seed, label, temp in run_specs
        ]
    all_runs = [r for r in attempts if r is not None]
    if not all_runs:
        raise RuntimeError("All synthesis runs failed; this is NOT a clean scan result.")
    if len(all_runs) < requested_runs:
        print(
            f"    WARNING: only {len(all_runs)}/{requested_runs} synthesis runs produced "
            f"valid output; self-consistency filtering is running on a reduced sample"
        )
    # Keep `requested_runs` (not the surviving count) as the majority denominator:
    # otherwise a lone surviving run trivially satisfies a self-redefined "majority of
    # one" and every one of its findings escapes the below-majority downgrade below,
    # even though it never got any real cross-run corroboration.
    runs = requested_runs

    for f in itertools.chain.from_iterable(all_runs):
        f.file = resolve_finding_file(f.file, notes or [])

    clusters: list[dict[str, Any]] = []
    for run_idx, run_findings in enumerate(all_runs):
        for f in run_findings:
            # Restrict matching to clusters not yet claimed by `run_idx`
            cluster_idx = next(
                (
                    idx for idx, c in enumerate(clusters)
                    if run_idx not in c["runs_seen"] and _same_location(c["representative"], f)
                ),
                None,
            )
            if cluster_idx is None:
                clusters.append({
                    "representative": f,
                    "runs_seen": {run_idx},
                    "labels": [f.vuln_type],
                })
            else:
                clusters[cluster_idx]["runs_seen"].add(run_idx)
                clusters[cluster_idx]["labels"].append(f.vuln_type)

    clusters = _merge_cross_run_family_clusters(clusters)

    majority = (runs // 2) + 1
    results = []
    for cluster in clusters:
        finding: Finding = cluster["representative"]
        count = len(cluster["runs_seen"])
        finding.original_severity = finding.severity
        finding.consistency = f"{count}/{runs} runs"
        distinct_labels = list(dict.fromkeys(cluster["labels"]))
        if len(distinct_labels) > 1:
            finding.label_variants = distinct_labels
        if count < majority:
            finding.consistency += " (below majority — reported as low-confidence lead)"
            finding.severity = "INFORMATIONAL"
        results.append(finding)
    return results


# --------------------------------------------------------------------------
# Step 5: Sandboxed PoC execution and response evaluation
# --------------------------------------------------------------------------

HTTP_LINE_RE = re.compile(
    r"^[ \t]*(GET|POST|PUT|PATCH|DELETE)[ \t]+(?:https?://[^/\s]+)?"
    r"(/[^\r\n]*?)(?:[ \t]+HTTP/\d(?:\.\d)?)?[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)
# Looks like a request line, even if HTTP_LINE_RE cannot parse it
HTTP_LIKE_RE = re.compile(
    r"^[ \t]*(?:GET|POST|PUT|PATCH|DELETE)[ \t]+(?:/|https?://)", re.MULTILINE
)


HEADER_LINE_RE = re.compile(r"^\s*[\w!#$%&'*+.^`|~-]+\s*:")


def parse_http_poc(poc_text: str) -> Optional[dict]:
    """Parse a raw HTTP request string into method, path, headers, and body."""
    match = HTTP_LINE_RE.search(poc_text)
    if not match:
        return None

    method, path = match.group(1).upper(), match.group(2)
    # A request line has no fragment, so "#" belongs to the payload
    path = path.replace(" ", "%20").replace("#", "%23")
    rest = poc_text[match.end():].lstrip("\r\n")

    headers: dict[str, str] = {}
    lines = rest.splitlines()
    body_start = len(lines)
    for i, line in enumerate(lines):
        if HEADER_LINE_RE.match(line):
            key, _, value = line.partition(":")
            headers[key.strip()] = value.strip()
        elif line.strip() == "":
            body_start = i + 1
            break
        else:
            body_start = i
            break
    body = "\n".join(lines[body_start:]).strip()

    # Multipart boundaries require CRLF (\r\n) line endings per RFC 2046
    is_multipart = any(
        k.lower() == "content-type" and "multipart/form-data" in v.lower()
        for k, v in headers.items()
    )
    if is_multipart and body:
        body = body.replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n"

    return {"method": method, "path": path, "headers": headers, "body": body}


CURL_TOKEN_RE = re.compile(r"curl\b")


def parse_curl_poc(poc_text: str) -> Optional[dict]:
    """Parse a `curl` command PoC into structured HTTP request parameters."""
    if not CURL_TOKEN_RE.search(poc_text):
        return None

    try:
        tokens = shlex.split(poc_text, posix=True)
    except ValueError:
        return None

    method = None  # set only by -X; otherwise inferred from the other options
    use_get = False
    url = None
    headers: dict[str, str] = {}
    data = None
    form_fields: dict[str, str] = {}
    files: dict[str, tuple] = {}

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-X", "--request") and i + 1 < len(tokens):
            method = tokens[i + 1].upper()
            i += 2
        elif tok in ("-H", "--header") and i + 1 < len(tokens):
            key, _, value = tokens[i + 1].partition(":")
            headers[key.strip()] = value.strip()
            i += 2
        elif tok in ("-d", "--data", "--data-raw", "--data-binary", "--data-urlencode") and i + 1 < len(tokens):
            value = tokens[i + 1]
            if tok == "--data-urlencode":
                name, sep, content = value.partition("=")
                if not sep:
                    name, content = "", value
                value = (f"{name}=" if name else "") + quote(content, safe="")
            data = value if data is None else f"{data}&{value}"
            i += 2
        elif tok == "--json" and i + 1 < len(tokens):
            data = (data or "") + tokens[i + 1]
            headers.setdefault("Content-Type", "application/json")
            headers.setdefault("Accept", "application/json")
            i += 2
        elif tok in ("-u", "--user") and i + 1 < len(tokens):
            encoded = base64.b64encode(tokens[i + 1].encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"
            i += 2
        elif tok in ("-b", "--cookie") and i + 1 < len(tokens):
            if "=" in tokens[i + 1]:  # otherwise it names a cookie file
                headers["Cookie"] = tokens[i + 1]
            i += 2
        elif tok in ("-G", "--get"):
            use_get = True
            i += 1
        elif tok in ("-F", "--form") and i + 1 < len(tokens):
            field_arg = tokens[i + 1]
            name, _, value = field_arg.partition("=")
            if value.startswith("@"):
                content = value[1:]
                files[name] = (f"{name}.dat", content)
            else:
                form_fields[name] = value
            i += 2
        elif tok.startswith("http://") or tok.startswith("https://") or tok.startswith("/"):
            url = tok
            i += 1
        else:
            i += 1

    if url is None:
        return None

    if use_get and data is not None:
        url += ("&" if "?" in url else "?") + data.replace("#", "%23")
        data = None
        method = method or "GET"
    if method is None:
        method = "POST" if data is not None or form_fields or files else "GET"

    return {
        "method": method,
        "url": url,
        "headers": headers,
        "data": data,
        "form_fields": form_fields,
        "files": files,
    }


def classify_raw_payload(poc_text: str) -> Optional[str]:
    """Identify raw payload formats lacking an HTTP request envelope."""
    stripped = poc_text.strip()
    if stripped.startswith("<?xml") or (stripped.startswith("<") and "<!DOCTYPE" in stripped):
        return "XML"
    if stripped.startswith("<") and stripped.endswith(">"):
        return "XML-like"
    if re.match(r"^[\w.-]+:\s", stripped) and ("\n  " in stripped or "\n- " in stripped) and "{" not in stripped[:1]:
        return "YAML"
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
            return "JSON (body only, no endpoint given)"
        except json.JSONDecodeError:
            return None
    return None


def run_poc_in_sandbox(
    finding: Finding,
    target_container: Optional[str],
    target_url: Optional[str] = None,
    allow_shell: bool = False,
    baseline_sig: Optional[str] = None,
) -> str:
    """Execute a finding's PoC against a configured target URL or Docker container."""
    if not target_container and not target_url:
        return "NOT_RUN: no sandbox target configured"

    http_poc = parse_http_poc(finding.poc)
    if http_poc is not None:
        if not target_url:
            return "NOT_RUN: PoC looks like an HTTP request but no --target-url was given"
        if not HAVE_REQUESTS:
            return "NOT_RUN: PoC looks like an HTTP request but 'requests' isn't installed"
        return _run_http_poc(finding, http_poc, target_url, baseline_sig)

    curl_poc = parse_curl_poc(finding.poc)
    if curl_poc is not None:
        if not target_url:
            return "NOT_RUN: PoC is a curl command but no --target-url was given"
        if not HAVE_REQUESTS:
            return "NOT_RUN: PoC looks like a curl command but 'requests' isn't installed"
        return _run_curl_poc(finding, curl_poc, target_url, baseline_sig)

    if HTTP_LIKE_RE.search(finding.poc):
        return "NOT_RUN: PoC looks like an HTTP request but could not be parsed"

    raw_kind = classify_raw_payload(finding.poc)
    if raw_kind is not None:
        return (
            f"NOT_RUN: PoC is a raw {raw_kind} payload with no HTTP envelope "
            f"(method + path) around it — cannot determine which endpoint to send it to."
        )

    if not target_container:
        return (
            "NOT_RUN: PoC doesn't match any known format (HTTP request, curl command, "
            "or a recognizable raw XML/YAML/JSON payload) and no --sandbox-container "
            "was given to try it as a shell command"
        )
    if not allow_shell:
        return "NOT_RUN: shell PoC needs --allow-shell-poc (review it first)"
    return _run_shell_poc(finding, target_container)


def _html_signature(body: str) -> str:
    """Fingerprint of an HTML page, used to recognize a catch-all page (e.g. an SPA
    shell) served for a wrong URL. Compares the whole page, because many sites give
    different pages the same <title>."""
    return re.sub(r"\s+", " ", body).strip().lower()


# An opening tag plus, when present, everything up to its matching closing tag
XSS_PAYLOAD_RE = re.compile(
    r"<([a-zA-Z][\w-]*)\b[^<>]*>(?:.*?</\1\s*>)?", re.DOTALL
)
BARE_TAG_RE = re.compile(r"<[\w-]+\s*/?>")

# Content that indicates a sensitive file was actually returned
TRAVERSAL_MARKERS_RE = re.compile(
    r"root:[^:\s]*:0:0:"               # /etc/passwd
    r"|\[boot loader\]"                # boot.ini
    r"|(?:^|\\n)[ \t]*[A-Z0-9_]*(?:PASSWORD|SECRET|TOKEN|API_KEY|DATABASE_URL)[A-Z0-9_]*=\S",  # .env
    re.MULTILINE,
)


def _extract_xss_payload(poc_text: str) -> Optional[str]:
    """Pull the injected element out of a PoC (decoding any URL-encoding first), so
    a response can be checked for that exact string. A bare tag such as <script> is
    ignored because ordinary pages contain it anyway."""
    for match in XSS_PAYLOAD_RE.finditer(unquote(poc_text)):
        if not BARE_TAG_RE.fullmatch(match.group(0)):
            return match.group(0)
    return None


def _evaluate_http_response(
    finding: Finding, status_code: int, body: str, baseline_sig: Optional[str] = None,
) -> tuple[Optional[bool], str]:
    """Heuristically evaluate an HTTP response for indicators of exploit success."""
    vt = finding.vuln_type.lower()
    lowered = body.lower()
    family = _vuln_family(vt)

    # Matched via the vuln_family helper (not a raw "xss" substring check) so labels like
    # "Cross-Site Scripting" or "Reflected XSS" — which don't contain the literal "xss" —
    # still get excused from the default-page check below instead of being misread as it.
    is_html_doc = lowered.lstrip().startswith(("<!doctype html", "<html"))
    if is_html_doc and family != "xss" and not any(k in vt for k in ("ssti", "template injection")):
        if baseline_sig is not None:
            if _html_signature(body) == baseline_sig:
                return False, "likely NOT exploitable (same page as the site root — likely wrong endpoint)"
            # A real app-level HTML page (e.g. an Express error page) that
            # differs from the baseline SPA shell — not a fallback, but also
            # not proof of exploitation on its own.
            return None, "inconclusive — distinct HTML error page from the app, needs manual review"
        return None, "inconclusive — HTML page, and no baseline response to compare against"

    if family == "xss":
        payload = _extract_xss_payload(finding.poc)
        if not payload:
            return None, "inconclusive — needs manual review (no clear payload found in PoC)"
        if payload in body:
            return True, "likely confirmed (injected payload reflected unescaped)"
        if html.escape(payload) in body:
            return False, "likely NOT exploitable (payload reflected but HTML-escaped)"
        return None, "inconclusive — needs manual review"

    if family == "nosqli":
        if status_code == 200 and ('"token":' in lowered or '"_id"' in lowered):
            return True, "likely confirmed"
        if status_code in (400, 401):
            return False, "likely NOT exploitable"
        return None, "inconclusive — needs manual review"

    if family == "sqli" or ("auth" in vt and "bypass" in vt):
        if status_code in (401, 403):
            return False, "likely NOT exploitable"
        if 200 <= status_code < 300 and any(
            marker in lowered for marker in ('"token":', "isadmin", "authentication successful")
        ):
            return True, "likely confirmed"
        return None, "inconclusive — needs manual review"

    if family == "path_traversal":
        if status_code == 200 and TRAVERSAL_MARKERS_RE.search(body):
            return True, "likely confirmed"
        if status_code in (403, 404):
            return False, "likely NOT exploitable"
        return None, "inconclusive — needs manual review"

    if "ssti" in vt or "template injection" in vt:
        if (status_code == 200 and "7*7" in unquote(finding.poc)
                and re.search(r"(?<![\w.])49(?![\w.])", body)):
            return True, "likely confirmed"
        return None, "inconclusive — needs manual review"

    return None, "inconclusive — needs manual review"


def _run_http_poc(finding: Finding, http_poc: dict, target_url: str,
                  baseline_sig: Optional[str] = None) -> str:
    url = target_url.rstrip("/") + http_poc["path"]
    payload = http_poc["body"].encode("utf-8") if http_poc["body"] else None
    try:
        with Spinner(f"sending {http_poc['method']} {http_poc['path']} for {finding.vuln_type}"):
            response = requests.request(
                method=http_poc["method"],
                url=url,
                headers={k: v for k, v in http_poc["headers"].items() if k.lower() != "host"},
                data=payload,
                timeout=15,
                allow_redirects=False,
            )
        finding.poc_confirmed, confirmed_note = _evaluate_http_response(
            finding, response.status_code, response.text, baseline_sig
        )
        return (
            f"EXECUTED (http): status {response.status_code} — {confirmed_note}\n"
            f"{response.text[:500]}"
        )
    except requests.RequestException as e:
        return f"EXECUTED (http): request failed — {e}"


def _run_curl_poc(finding: Finding, curl_poc: dict, target_url: str,
                  baseline_sig: Optional[str] = None) -> str:
    url = curl_poc["url"]
    parts, base = urlsplit(url), urlsplit(target_url)
    if parts.netloc and (parts.scheme, parts.netloc) != (base.scheme, base.netloc):
        return f"NOT_RUN: PoC points outside --target-url ({parts.netloc})"

    path = "/" + parts.path.lstrip("/") + (f"?{parts.query}" if parts.query else "")
    url = target_url.rstrip("/") + path

    headers = {k: v for k, v in curl_poc["headers"].items() if k.lower() != "host"}
    kwargs: dict[str, Any] = {"headers": headers, "timeout": 15, "allow_redirects": False}
    if curl_poc["files"]:
        kwargs["files"] = dict(curl_poc["files"])
        if curl_poc["form_fields"]:
            kwargs["data"] = curl_poc["form_fields"]
    elif curl_poc["data"] is not None:
        kwargs["data"] = curl_poc["data"]
        if not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/x-www-form-urlencoded"

    try:
        with Spinner(f"sending curl-derived {curl_poc['method']} {curl_poc['url']} for {finding.vuln_type}"):
            response = requests.request(method=curl_poc["method"], url=url, **kwargs)
        finding.poc_confirmed, confirmed_note = _evaluate_http_response(
            finding, response.status_code, response.text, baseline_sig
        )
        return (
            f"EXECUTED (curl-derived): status {response.status_code} — {confirmed_note}\n"
            f"{response.text[:500]}"
        )
    except requests.RequestException as e:
        return f"EXECUTED (curl-derived): request failed — {e}"


def _run_shell_poc(finding: Finding, target_container: str) -> str:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".poc", delete=False) as f:
        f.write(finding.poc)
        poc_path = f.name

    try:
        with Spinner(f"running shell PoC for {finding.vuln_type} in {target_container}"):
            result = subprocess.run(
                ["docker", "exec", "-i", target_container, "sh", "-c", "cat > /tmp/poc && sh /tmp/poc"],
                input=Path(poc_path).read_text(),
                capture_output=True,
                text=True,
                timeout=30,
            )
        if result.returncode == 0:
            return f"EXECUTED (shell): exit 0\n{result.stdout[:500]}"
        return f"EXECUTED (shell): exit {result.returncode}\n{result.stderr[:500]}"
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except FileNotFoundError:
        return "NOT_RUN: docker not available"
    finally:
        try:
            os.unlink(poc_path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# Pipeline orchestration and reporting
# --------------------------------------------------------------------------

def _fetch_baseline_signature(target_url: str) -> Optional[str]:
    """Fetch the app's default page once, so PoC responses can be compared
    against it instead of guessed to be "probably the SPA" from HTML alone."""
    if not HAVE_REQUESTS:
        return None
    try:
        resp = requests.get(target_url.rstrip("/") + "/", timeout=10)
        return _html_signature(resp.text)
    except requests.RequestException:
        return None


def run_scan(
    target: str,
    model: str,
    sandbox_container: Optional[str] = None,
    target_url: Optional[str] = None,
    use_semgrep: bool = True,
    synthesis_runs: int = SYNTHESIS_RUNS,
    allow_shell: bool = False,
    parallel_synthesis: bool = False,
) -> list[Finding]:
    """Execute the full static analysis, synthesis, and verification pipeline."""
    root = Path(target).resolve()
    files = discover_files(root)
    if not files:
        print("No compatible files found.")
        return []

    print(
        f"Scanning {len(files)} files "
        f"({dict(Counter(f.suffix.lower() for f in files))})"
    )

    baseline_sig = _fetch_baseline_signature(target_url) if target_url else None

    semgrep_hints: dict[str, list[str]] = {}
    if use_semgrep:
        with Spinner("running semgrep for candidate hints"):
            semgrep_hints = find_semgrep_candidates(root)
        if semgrep_hints:
            print(
                f"    -> semgrep flagged {sum(len(v) for v in semgrep_hints.values())} "
                f"candidate lines across {len(semgrep_hints)} file(s)"
            )
        else:
            print("    -> no semgrep hints (not installed, or nothing flagged)")

    cache = AnalysisCache(cache_path_for(root))
    store = ContextStore()
    analyzed: dict[str, Path] = {}

    def analyze_and_store(
        fpath: Path, progress: str, context_only: bool = False
    ) -> Optional[FileNote]:
        rel = _to_rel_posix(fpath, root)
        if rel in analyzed:
            return None
        analyzed[rel] = fpath
        note = analyze_file(
            fpath, rel, model, progress=progress,
            semgrep_hints=semgrep_hints.get(rel), cache=cache,
        )
        if note is None:
            print("    -> skipped (no components / parse failure)")
            return None
        note.context_only = context_only
        print(f"    -> {len(note.components)} component(s)")
        store.add(note)
        return note

    for i, fpath in enumerate(files, 1):
        analyze_and_store(fpath, progress=f"[{i}/{len(files)}]")

    # Iteratively resolve external files referenced by analyzed components
    neighbor_files = discover_neighbor_files(root)
    candidate_rel_paths = [Path(_to_rel_posix(f, root)) for f in (files + neighbor_files)]
    checked_refs: set[str] = set()

    for hop in range(MAX_MISSING_CONTEXT_HOPS):
        to_resolve = []
        for note in list(store.notes):
            for comp in note.components:
                missing = comp.get("missing_external_context")
                if missing and missing.strip().lower() not in ("none", "") and missing not in checked_refs:
                    to_resolve.append(missing)
        if not to_resolve:
            break

        resolved_any = False
        for reference in to_resolve:
            checked_refs.add(reference)
            target_rel = resolve_reference(reference, candidate_rel_paths)
            if target_rel is None:
                continue
            abs_path = (root / target_rel).resolve()
            rel = _to_rel_posix(abs_path, root)
            if rel in analyzed:
                continue
            print(f"  [hop {hop + 1}] resolving missing context '{reference}' -> {rel}")
            analyze_and_store(abs_path, progress=f"  [hop {hop + 1}]", context_only=True)
            resolved_any = True
        if not resolved_any:
            break

    cache.save()

    if not store.notes:
        print("No notable components found.")
        return []

    relevant = store.query_many(RETRIEVAL_QUERIES, k_each=10)
    context = store.render(relevant)

    route_mount_map = extract_route_mounts(files, neighbor_files, root)
    if route_mount_map:
        context = route_mount_map + "\n\n" + context

    findings = synthesize_findings(
        context, model, runs=synthesis_runs, notes=store.notes, parallel=parallel_synthesis
    )

    for finding in findings:
        matching_note = next((n for n in store.notes if n.rel_path == finding.file), None)
        if matching_note:
            finding.citation_verified = verify_citation(
                root,
                matching_note,
                {
                    "start_line": finding.start_line,
                    "end_line": finding.end_line,
                    "code_snippet": finding.vulnerable_code,
                },
            )
        if not finding.citation_verified:
            if finding.original_severity is None:
                finding.original_severity = finding.severity
            finding.severity = "INFORMATIONAL"
        finding.poc_result = run_poc_in_sandbox(
            finding, sandbox_container, target_url, allow_shell, baseline_sig
        )

    return findings


def print_report(findings: list[Finding]) -> None:
    """Print a human-readable summary of verified and candidate findings."""
    if not findings:
        print("No findings.")
        return

    majority_count = sum(1 for f in findings if "below majority" not in f.consistency)
    verified_count = sum(1 for f in findings if f.citation_verified)
    confirmed_pocs = sum(1 for f in findings if f.poc_confirmed is True)
    print(
        f"\n=== SCAN SUMMARY: {len(findings)} finding(s) | "
        f"{majority_count} majority-agreed | {verified_count} citation-verified | "
        f"{confirmed_pocs} PoC-confirmed ==="
    )

    for f in findings:
        print(f"\n[{f.severity}] {f.vuln_type} — {f.file}:{f.start_line}-{f.end_line}")
        if f.original_severity and f.original_severity != f.severity:
            print(f"  (model's original severity before downgrade: {f.original_severity})")
        if f.label_variants:
            print(f"  (runs agreed on location, disagreed on label: {', '.join(f.label_variants)})")
        print(f"  impact: {f.impact}")
        print(f"  consistency: {f.consistency}")
        print(f"  citation_verified: {f.citation_verified}")
        print(f"  poc_result: {f.poc_result}")
        if f.poc_confirmed is not None:
            print(f"  poc_confirmed: {f.poc_confirmed}")
        if not f.citation_verified:
            print("  ⚠ unverified citation — demoted to INFORMATIONAL lead")
        if "below majority" in f.consistency:
            print("  ⚠ did not reach majority across synthesis runs — low-confidence lead")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Green Eye — LLM-assisted static security analyzer with verification."
    )
    parser.add_argument("target", help="Directory path of the repository or source tree to scan")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--sandbox-container", default=None,
        help="Name of a running container to execute shell-style PoCs against",
    )
    parser.add_argument(
        "--target-url", default=None,
        help="Base URL (e.g. http://localhost:3000) to send HTTP-style PoCs to",
    )
    parser.add_argument(
        "--no-semgrep", action="store_true",
        help="Skip the Semgrep candidate pre-pass even if Semgrep is installed",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Ignore and overwrite any existing cache for this target",
    )
    parser.add_argument(
        "--synthesis-runs", type=int, default=SYNTHESIS_RUNS,
        help=f"Number of self-consistency synthesis passes (default: {SYNTHESIS_RUNS})",
    )
    parser.add_argument(
        "--json-out", default=None,
        help="Optional path to write structured JSON findings report",
    )
    parser.add_argument(
        "--allow-shell-poc", action="store_true",
        help="Execute model-generated shell PoCs in --sandbox-container",
    )
    parser.add_argument(
        "--parallel-synthesis", action="store_true",
        help=(
            "Run the self-consistency synthesis passes concurrently instead of "
            "sequentially. Only speeds things up if your Ollama server has the "
            "VRAM/OLLAMA_NUM_PARALLEL headroom to serve more than one request on "
            "this model at once; otherwise Ollama just serializes them anyway."
        ),
    )
    args = parser.parse_args()

    if args.no_cache:
        cache_file = cache_path_for(Path(args.target).resolve())
        cache_file.unlink(missing_ok=True)

    results = run_scan(
        args.target,
        args.model,
        args.sandbox_container,
        args.target_url,
        use_semgrep=not args.no_semgrep,
        synthesis_runs=args.synthesis_runs,
        allow_shell=args.allow_shell_poc,
        parallel_synthesis=args.parallel_synthesis,
    )
    print_report(results)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([asdict(f) for f in results], indent=2),
            encoding="utf-8",
        )
        print(f"\nJSON report saved to {args.json_out}")
# Green Eye

LLM-assisted static security analysis with a citation and PoC verification stage, running on a local model through [Ollama](https://ollama.com).

> **Warning: do not use this tool for malicious purposes.** It is intended only for defensive security, learning and authorized testing. Only scan code, and only test systems, that you own or have explicit permission to test. Unauthorized testing may be illegal, and you are responsible for how you use this tool.
>
> PoCs are sent for real and may change data. Use a disposable environment.

## How it works

1. **Semgrep** (optional) flags candidate lines, passed to the model as hints.
2. **Per-file analysis** extracts security-relevant components as structured JSON.
3. **Context resolution** pulls in referenced files and route mount prefixes.
4. **Synthesis** runs several times; findings without a majority are downgraded to INFORMATIONAL.
5. **Verification** checks each quoted snippet against the file, and optionally runs the PoC.

Findings are leads for manual review. A verified citation means the quoted code exists, not that it is vulnerable. PoC confirmation is heuristic.

## How findings are rated

**Severity** is proposed by the model, based on both impact and exploitability.

| Severity | Meaning |
|---|---|
| CRITICAL / HIGH | Remotely exploitable, little or no authentication, reliable |
| MEDIUM / LOW | Lower impact or harder to exploit |
| INFORMATIONAL | Minor observation, or a low-confidence lead |

Two rules are then enforced in code:

- A CRITICAL or HIGH finding that requires authentication or local access is lowered to MEDIUM.
- A finding reported by less than a majority of synthesis runs is lowered to INFORMATIONAL. The report also shows its original severity (after the first rule).

**Consistency** shows how many successful runs reported the finding (for example `2/3 runs`). Findings in the same file within 3 lines are merged if they share a vulnerability family, as are findings with identical line ranges. Agreement does not prove a finding is correct.

**Citation verified** is `True` when the quoted code (at least 8 characters) appears at the stated lines, ignoring whitespace differences.

**PoC confirmed** is set only when an HTTP or curl PoC gets a response:

- `True`: the response matches signs of success.
- `False`: the response suggests the attempt failed or was blocked.
- Not shown (`null` in JSON): inconclusive or not tested.

Success checks exist only for SQL injection, NoSQL injection, authentication bypass, path traversal and template injection. PoC results do not change severity.

## Installation

Requirements: Python 3.9+ and Ollama.

```bash
# from the project folder
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install ollama

# optional, each adds a feature
pip install requests                                  # HTTP PoC execution
pip install chromadb sentence-transformers            # semantic retrieval
pip install tree-sitter tree-sitter-language-pack     # AST function names
pip install semgrep                                   # rule-based hints

ollama pull qwen3-coder:30b        # default model
```

The first run may need internet access to download the embedding model and Semgrep rules. Docker is needed only for shell PoCs.

## Usage

```bash
# static scan only
python greeneye.py path/to/project

# with a JSON report
python greeneye.py path/to/project --json-out report.json

# test HTTP PoCs against a local app
python greeneye.py path/to/project --target-url http://localhost:3000
```

The target must be a directory, not a single file.

| Option | Description |
|---|---|
| `--model`, `-m` | Ollama model (default `qwen3-coder:30b`) |
| `--target-url` | Base URL for HTTP and curl PoCs |
| `--sandbox-container` | Running Docker container for shell PoCs |
| `--allow-shell-poc` | Required to actually run shell PoCs |
| `--synthesis-runs` | Number of synthesis passes (default 3) |
| `--parallel-synthesis` | Run synthesis passes concurrently (needs enough VRAM) |
| `--no-semgrep` | Skip the Semgrep pass |
| `--no-cache` | Discard cached analysis for this target |
| `--json-out` | Write findings to a JSON file |

Analysis results are cached in `~/.cache/greeneye/`.

## Tests

```bash
pip install pytest
pytest greeneye_test.py
```

## Limitations

- Files are truncated after 30,000 characters.
- With `--target-url`, the tool fetches the site root once. An HTML PoC response identical to it
  (ignoring case and whitespace) is treated as a catch-all page, meaning a likely wrong endpoint.
  Pages with per-request content, such as tokens, will not match and stay inconclusive.
- A finding reported at different line numbers across synthesis runs is merged with other reports
  of the same vulnerability class in the same file, as long as the lines are within about 50 of
  each other and no single run reported both. This can occasionally merge two distinct bugs that
  happen to share a class and sit close together — check `label_variants` on merged findings.
- When a reported file name turns out to be a function name rather than a path, the tool falls
  back to matching it against functions tree-sitter found in each analyzed file; this needs the
  optional `tree-sitter` / `tree-sitter-language-pack` packages.
- curl file uploads (`-F file=@...`) do not attach real files.
from pathlib import Path
import greeneye as cs


def finding(kind, poc=""):
    return cs.Finding("HIGH", kind, "", "a", 1, 1, "", [], poc)


def test_citation(tmp_path):
    (tmp_path / "v.py").write_text("value = 1\n\nother = 2\n")
    note = cs.FileNote("v.py", "")
    check = lambda line, code: cs.verify_citation(
        tmp_path, note, {"start_line": line, "end_line": line, "code_snippet": code})
    assert check(1, "value = 1")
    assert not check(1, "")
    assert not check(2, "os.system(input())")
    assert not check(1, "value = 1; os.system(input())")


def test_skip_dirs_are_relative(tmp_path):
    root = tmp_path / "build" / "proj"
    root.mkdir(parents=True)
    (root / "a.py").touch()
    assert cs.discover_files(root) == [root / "a.py"]


def test_response_evaluation():
    assert cs._evaluate_http_response(finding("NoSQL Injection"), 200, '{"_id":"1"}')[0] is True
    assert cs._evaluate_http_response(finding("SQL Injection"), 500, "invalid token")[0] is None


# (vuln_type, status_code, body, poc, expected poc_confirmed) — one row per real signal
# the heuristic in _evaluate_http_response looks for, plus the "it saw nothing meaningful"
# and "it got actively blocked" cases that apply across vuln types.
RESPONSE_EVAL_CASES = [
    # --- NoSQL injection ---
    ("NoSQL Injection", 200, '{"token":"abc"}', "", True),
    ("NoSQL Injection", 200, '{"_id":"1"}', "", True),
    ("NoSQL Injection", 401, "unauthorized", "", False),
    ("NoSQL Injection", 400, "bad request", "", False),
    ("NoSQL Injection", 200, '{"items":[]}', "", None),  # 200 but no success marker

    # --- SQL injection ---
    ("SQL Injection", 401, "unauthorized", "", False),
    ("SQL Injection", 403, "forbidden", "", False),
    ("SQL Injection", 200, '{"token":"abc"}', "", True),
    ("SQL Injection", 200, '{"id":"1"}', "", None),  # ordinary results carry ids too
    ("SQL Injection", 200, "isAdmin: true", "", True),
    ("SQL Injection", 200, "Authentication successful", "", True),
    ("SQL Injection", 500, "invalid token", "", None),  # wrong status even with a marker-ish word

    # --- authentication bypass (matched by "auth" + "bypass" in the label, not just "sql") ---
    ("Authentication Bypass", 200, '{"token":"abc"}', "", True),
    ("Authentication Bypass", 401, "unauthorized", "", False),

    # --- path / directory traversal ---
    ("Path Traversal", 200, "root:x:0:0:root:/root:/bin/bash", "", True),
    ("Path Traversal", 200, "[boot loader]\ntimeout=30", "", True),
    ("Path Traversal", 200, "DB_PASSWORD=hunter2  # from .env", "", True),
    ("Directory Traversal", 200, "root:x:0:0:root:/root:/bin/bash", "", True),  # label variant, same family
    ("Path Traversal", 403, "forbidden", "", False),
    ("Path Traversal", 404, "not found", "", False),
    ("Path Traversal", 200, "{}", "", None),

    # --- SSTI / template injection: needs the PoC itself to be the 7*7 probe ---
    ("SSTI", 200, "result: 49", "GET /profile?name={{7*7}}", True),
    ("Server-Side Template Injection", 200, "result: 49", "GET /profile?name={{7*7}}", True),
    ("SSTI", 200, "result: 49", "GET /profile?name=plain", None),  # 49 in body, but PoC wasn't the probe
    ("SSTI", 200, "result: 14", "GET /profile?name={{7*7}}", None),  # math didn't evaluate

    # --- vuln types with no dedicated heuristic: always inconclusive, never a false "confirmed" ---
    ("SSRF", 200, "internal metadata leaked", "", None),
    ("Open Redirect", 302, "", "", None),
    ("Insecure Direct Object Reference", 200, '{"id":"1","owner":"other-user"}', "", None),

    # --- app-level blocking applies regardless of vuln type ---
    ("SQL Injection", 200, "Blocked illegal activity by 1.2.3.4", "", False),
    ("Path Traversal", 200, "Unexpected path requested", "", False),
]


def test_response_evaluation_matrix():
    for vuln_type, status, body, poc, expected in RESPONSE_EVAL_CASES:
        got = cs._evaluate_http_response(finding(vuln_type, poc), status, body)[0]
        assert got is expected, (
            f"{vuln_type} / status={status} / body={body!r} / poc={poc!r}: "
            f"expected poc_confirmed={expected}, got {got}")


def test_xss_confirmed_when_payload_reflected_unescaped():
    f = finding("Reflected XSS", poc="GET /search?q=<script>alert(1)</script>")
    confirmed, note = cs._evaluate_http_response(
        f, 200, "<html>results for <script>alert(1)</script></html>")
    assert confirmed is True
    assert "unescaped" in note


def test_xss_not_confirmed_when_payload_is_html_escaped():
    f = finding("Reflected XSS", poc="GET /search?q=<script>alert(1)</script>")
    confirmed, note = cs._evaluate_http_response(
        f, 200, "<html>results for &lt;script&gt;alert(1)&lt;/script&gt;</html>")
    assert confirmed is False
    assert "escaped" in note


def test_xss_inconclusive_when_poc_has_no_findable_payload():
    f = finding("XSS", poc="GET /search?q=hello")
    confirmed, note = cs._evaluate_http_response(f, 200, "<html>results for hello</html>")
    assert confirmed is None


def test_xss_payload_matched_even_url_encoded_in_the_poc():
    f = finding("XSS", poc="GET /search?q=%3Cscript%3Ealert(1)%3C/script%3E")
    confirmed, _ = cs._evaluate_http_response(
        f, 200, "<html>results for <script>alert(1)</script></html>")
    assert confirmed is True


def test_label_variants_without_the_word_xss_still_get_the_xss_path():
    # Regression check: this used to fall through to the SPA-fallback branch and get
    # reported as "likely NOT exploitable" even when genuinely reflected, because the
    # SPA-fallback exclusion only checked for the literal substring "xss".
    f = finding("Cross-Site Scripting", poc="GET /search?q=<script>x</script>")
    baseline = cs._html_signature("<!doctype html><title>OWASP Juice Shop</title></html>")
    confirmed, note = cs._evaluate_http_response(
        f, 200, "<html>results for <script>x</script></html>", baseline)
    assert confirmed is True
    assert "SPA" not in note


VULN_FAMILY_CASES = [
    ("SQL Injection", "sqli"),
    ("Blind SQL Injection", "sqli"),
    ("NoSQL Injection", "nosqli"),  # must NOT fall into "sqli" just because "sql" is a substring
    ("Path Traversal", "path_traversal"),
    ("Directory Traversal", "path_traversal"),
    ("Reflected XSS", "xss"),
    ("Cross-Site Scripting", "xss"),
    ("Remote Code Execution", "code_exec"),
    ("Command Injection", "code_exec"),
    ("Code Injection", "code_exec"),
    ("RCE", "code_exec"),
    ("Insecure Direct Object Reference (IDOR)", "idor"),
    ("Broken Access Control", "idor"),
    ("Hardcoded Credentials", "hardcoded credentials"),  # unchanged: must not collide with code_exec
    ("SSRF", "ssrf"),                                     # unrecognized -> stays its own bucket
    ("Open Redirect", "open redirect"),
]


def test_vuln_family_matrix():
    for vuln_type, expected_family in VULN_FAMILY_CASES:
        got = cs._vuln_family(vuln_type)
        assert got == expected_family, f"{vuln_type}: expected family {expected_family!r}, got {got!r}"


def test_same_location_merges_label_variants_of_one_family():
    # Mirrors the real Juice Shop run where userProfile.ts:65 came back labeled
    # "XSS", "Code Execution via eval()" and "SSTI" across three synthesis runs.
    a = finding("XSS"); a.file, a.start_line, a.end_line = "userProfile.ts", 65, 65
    b = finding("Code Execution via eval()"); b.file, b.start_line, b.end_line = "userProfile.ts", 65, 65
    c = finding("SSTI"); c.file, c.start_line, c.end_line = "userProfile.ts", 66, 66
    assert cs._vuln_family(a.vuln_type) != cs._vuln_family(b.vuln_type) != cs._vuln_family(c.vuln_type)
    # Exact line overlap merges regardless of family (a vs b); close-but-not-identical
    # lines only merge when the family actually matches, which it doesn't here (c is SSTI).
    assert cs._same_location(a, b) is True
    assert cs._same_location(a, c) is False


def test_curl_cannot_leave_target():
    poc = cs.parse_curl_poc("curl http://evil.example/x")
    assert cs._run_curl_poc(finding("x"), poc, "http://localhost:3000").startswith("NOT_RUN")


def test_shell_is_opt_in():
    assert "--allow-shell-poc" in cs.run_poc_in_sandbox(finding("x", "id"), "box")


def test_small_fixes():
    assert cs.resolve_reference("db", [Path("lib/mongodb.ts"), Path("lib/db.ts")]) == Path("lib/db.ts")
    assert cs._vuln_family("Hardcoded Credentials") != "code_exec"


def test_spa_fallback_needs_a_baseline_to_tell_html_pages_apart():
    f = finding("Path Traversal")
    baseline = "<!doctype html><title>OWASP Juice Shop</title></html>"
    sig = cs._html_signature(baseline)
    # Same page as the baseline SPA shell -> genuinely the wrong endpoint.
    assert cs._evaluate_http_response(f, 200, baseline, sig) == (
        False, "likely NOT exploitable (SPA HTML fallback — likely wrong API endpoint)")
    # A distinct app error page -> not a fallback, but not proof either.
    error_page = "<!doctype html><title>UnauthorizedError: no token</title></html>"
    assert cs._evaluate_http_response(f, 401, error_page, sig)[0] is None


def test_cross_run_clusters_merge_within_a_file_and_family():
    def mk(start):
        return finding("IDOR", "").__class__(
            "MEDIUM", "IDOR", "", "basketItems.ts", start, start, "", [], "")
    clusters = [
        {"representative": mk(21), "runs_seen": {0}, "labels": ["IDOR"]},
        {"representative": mk(27), "runs_seen": {1}, "labels": ["IDOR"]},
        {"representative": mk(21), "runs_seen": {0}, "labels": ["SQLi"]},
    ]
    merged = cs._merge_cross_run_family_clusters(clusters)
    # The two IDOR reports at nearby lines in different runs merge into one 2/N finding...
    assert len(merged) == 2
    # ...but a different family at the very same line, from the same run, stays separate.
    assert {len(c["runs_seen"]) for c in merged} == {2, 1}


def test_xss_page_with_its_own_script_tag_is_not_confirmation():
    f = finding("XSS", "GET /s?q=<script>alert(1)</script>")
    body = "<html><script>boot()</script>&lt;script&gt;alert(1)&lt;/script&gt;</html>"
    assert cs._evaluate_http_response(f, 200, body)[0] is False
    assert cs._extract_xss_payload("GET /s?q=<script>") is None
    assert cs._extract_xss_payload("GET /s?q=<div><img src=x onerror=a()>") == "<img src=x onerror=a()>"


def test_request_line_with_spaces_in_query():
    poc = cs.parse_http_poc("GET /search?q=' OR '1'='1'-- HTTP/1.1\nHost: x")
    assert poc["path"] == "/search?q='%20OR%20'1'='1'--"
    assert poc["headers"] == {"Host": "x"}


def test_unparsed_request_never_reaches_the_shell():
    result = cs.run_poc_in_sandbox(finding("x", "GET /a b/c"), "box", allow_shell=True)
    assert result.startswith("NOT_RUN")


def test_lookalike_responses_are_not_confirmed():
    for kind, body, poc in [
        ("Path Traversal", '{"error":"process.env.KEY missing"}', ""),
        ("SSTI", '{"price":149}', "GET /?n={{7*7}}"),
        ("SSTI", '{"price":49.99}', "GET /?n={{7*7}}"),
    ]:
        assert cs._evaluate_http_response(finding(kind, poc), 200, body)[0] is None, body


def test_file_names_are_resolved_before_clustering(monkeypatch):
    def mk(name):
        f = finding("IDOR")
        f.file = name
        return f
    runs = iter([[mk("routes/a.ts")], [mk("a.ts")], []])
    monkeypatch.setattr(cs, "_synthesize_once", lambda *a, **k: next(runs))
    result = cs.synthesize_findings("", "m", notes=[cs.FileNote("routes/a.ts", "")])
    assert [(f.file, f.consistency) for f in result] == [("routes/a.ts", "2/3 runs")]


def test_full_path_beats_same_stem():
    files = [Path("lib/db.ts"), Path("routes/db.ts")]
    assert cs.resolve_reference("routes/db.ts", files) == files[1]
    assert cs.resolve_reference("routes/db", files) == files[1]


def test_xml_body_without_headers():
    body = '<a xmlns="http://e">1</a>'
    poc = cs.parse_http_poc("POST /x\n\n" + body)
    assert poc["headers"] == {} and poc["body"] == body


def test_curl_options():
    p = cs.parse_curl_poc("curl -G http://h/s --data-urlencode 'q=a b&c' -d n=1")
    assert (p["method"], p["url"], p["data"]) == ("GET", "http://h/s?q=a%20b%26c&n=1", None)
    p = cs.parse_curl_poc("curl http://h/s -u a:b -b s=1 --json '{}'")
    assert p["method"] == "POST" and p["data"] == "{}"
    assert p["headers"]["Authorization"] == "Basic YTpi"
    assert p["headers"]["Cookie"] == "s=1"
    assert cs.parse_curl_poc("curl -X PUT http://h/s -d a=1 -d b=2")["data"] == "a=1&b=2"


def test_labels_and_missing_baseline():
    assert cs._vuln_family("XPath Injection") == "xpath_injection"
    assert cs._evaluate_http_response(finding("SQLi"), 200, '{"token":"a"}')[0] is True
    assert cs._evaluate_http_response(finding("SQL Injection"), 200, "<!doctype html>")[0] is None
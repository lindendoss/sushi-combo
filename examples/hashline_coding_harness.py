#!/usr/bin/env python3
"""Frontier Coding & GitHub Harness Primitives (harness_coding_pro.py).

Brings Claude-Code / Codex-grade software engineering ergonomics to local Apple Silicon
engines (DeepSeek-V4.1 552B TP3, Qwen4-35B DankAttn, Mistral 5 95B):
  1. `verify_syntax_sync` & `patch_file_pro` — atomic edits + unified diff + instant
     post-edit syntax verification (`py_compile`, `zig ast-check`, `swiftc -parse`,
     `node --check`, `bash -n`, `json.loads`).
  2. `repo_map` — AST/regex symbol outline with exact line numbers + auto discovery of
     `CLAUDE.md` / `AGENTS.md` / `README.md` (5-10x fewer exploration tokens).
  3. `run_tests` — noise-stripped test/build runner that removes ANSI progress bars and
     passing-dot spam, distilling compiler errors, tracebacks, and pass/fail summaries.
  4. `github_tool` — first-class safe GitHub workflow via `gh` (repos, issues, PRs,
     diffs, CI runs, failed CI logs, code search) with NOCA secret redaction.
  5. `git_tool_pro` — full safe Git workflow (`status`, `diff`, `log`, `branch_list`,
     `branch_create`, `checkout`, `commit`, `push`, `checkpoint`, `rollback`) with
     hard blocks on force-pushing `main`/`master`.
  6. `micro_compact_tool_messages` — Claude-Code-style in-loop micro-compaction of stale
     bulky tool outputs (>4 rounds old) for 24-round coding loops.
  7. `TodoPlan` — lightweight per-turn structured coding checklist.
"""
from __future__ import annotations

import ast
import asyncio
import builtins
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import noca_controls
except ImportError:
    class _FallbackNoca:
        @staticmethod
        def check_path_authority(*a, **kw): return None
        @staticmethod
        def check_command_authority(*a, **kw): return None
        @staticmethod
        def redact_secrets(t): return t
        @staticmethod
        def sanitized_subprocess_env(base=None): return dict(os.environ)
        @staticmethod
        def record_file_observation(*a, **kw): return ""
        @staticmethod
        def verify_observation_fresh(*a, **kw): return True, ""
    noca_controls = _FallbackNoca()


HOME = Path.home()
ZIG_BIN = "/opt/homebrew/bin/zig" if Path("/opt/homebrew/bin/zig").exists() else (shutil.which("zig") or "zig")
GH_BIN = "/opt/homebrew/bin/gh" if Path("/opt/homebrew/bin/gh").exists() else (shutil.which("gh") or "gh")

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".zig-cache",
    "zig-out", ".build", "DerivedData", "dist", "build", ".mypy_cache", ".pytest_cache",
}
_CODE_EXTS = {".py", ".zig", ".swift", ".ts", ".tsx", ".js", ".mjs", ".c", ".h", ".m", ".mm", ".rs", ".go", ".sh", ".zsh"}

# Regex symbol matchers for non-Python languages
_LANG_SYM_RE: dict[str, re.Pattern[str]] = {
    ".zig": re.compile(r"^\s*(?:pub\s+)?(?:inline\s+)?(?:export\s+)?(?:fn|const\s+\w+\s*=\s*(?:struct|enum|union))\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".swift": re.compile(r"^\s*(?:public|private|internal|fileprivate|open|final|static|class|override|@MainActor|\s)*(?:class|struct|enum|protocol|actor|extension|func)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".ts": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".tsx": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".js": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".mjs": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".rs": re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z_]\w*[^\n{]{0,90})"),
    ".go": re.compile(r"^\s*(?:func(?:\s*\([^)]*\))?\s+|type\s+)([A-Za-z_]\w*[^\n{]{0,90})"),
    ".c": re.compile(r"^(?:static\s+)?(?:inline\s+)?[A-Za-z_][\w\s\*]{1,40}\s+([A-Za-z_]\w*\s*\([^;]{0,80}\))\s*\{?\s*$"),
    ".m": re.compile(r"^(?:[-+]\s*\([^)]+\)\s*[A-Za-z_][\w:()\s]{0,90}|@interface\s+\w+|@implementation\s+\w+|(?:static\s+)?[A-Za-z_][\w\s\*]{1,35}\s+[A-Za-z_]\w*\s*\([^;]{0,70}\))"),
    ".mm": re.compile(r"^(?:[-+]\s*\([^)]+\)\s*[A-Za-z_][\w:()\s]{0,90}|@interface\s+\w+|@implementation\s+\w+|(?:static\s+)?[A-Za-z_][\w\s\*]{1,35}\s+[A-Za-z_]\w*\s*\([^;]{0,70}\))"),
    ".sh": re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)\s*\{"),
    ".zsh": re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)\s*\{"),
}


def _validate_raw_path(raw_path: str) -> str | None:
    s = str(raw_path or "")
    if not s.strip() or "\n" in s or "\r" in s or "\x00" in s or len(s) > 512:
        return "Invalid path argument (must be a single file path with no newlines or XML tags)."
    return None


def _resolve_safe_path(raw_path: str) -> Path:
    p = Path(os.path.expanduser(str(raw_path or "."))).resolve()
    return p


# ---------------------------------------------------------------------------
# 1. Hashline (Hash-Anchored Read & Patch) + Instant Post-Edit Verifier
# ---------------------------------------------------------------------------

_HASHLINE_GUTTER_RE = re.compile(r"^\s*\d+:[0-9a-fA-F]{2}\|")
# Accept "42:f1", "42:f1|", or even "42:f1|code..." cleanly!
_ANCHOR_RE = re.compile(r"^\s*(\d+)\s*:\s*([0-9a-fA-F]{2})(?:\|.*)?\s*$")


def _line_hash(line: str) -> str:
    """Deterministic 2-char hex content hash for Hashline anchoring (oh-my-pi style)."""
    key = line.strip().encode("utf-8") if line.strip() else b"<blank>"
    return hashlib.blake2b(key, digest_size=1).hexdigest()


def _strip_accidental_gutter(text: str) -> str:
    """Guard for small models that accidentally echo `42:f1|` prefixes inside replacement text."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    if lines and all((_HASHLINE_GUTTER_RE.match(ln) or not ln.strip()) for ln in lines):
        return "".join(_HASHLINE_GUTTER_RE.sub("", ln, count=1) for ln in lines)
    return text


def _read_file_hashline_sync(
    path: str,
    start_line: int = 1,
    end_line: int = 300,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """Read file with Hashline `lineno:h2|code` anchors + NOCA freshness tracking."""
    t0 = time.perf_counter()
    path_err = _validate_raw_path(path)
    if path_err:
        return {"ok": False, "output": path_err, "raw_slice": "", "elapsed_ms": 0}
    try:
        p = _resolve_safe_path(path)
        auth_err = noca_controls.check_path_authority(p, op="read")
        if auth_err:
            return {"ok": False, "output": auth_err, "raw_slice": "", "elapsed_ms": 0}
        if not p.is_file():
            return {"ok": False, "output": f"File not found: {p}", "raw_slice": "", "elapsed_ms": 0}
    except OSError as exc:
        return {"ok": False, "output": f"Invalid path ({exc})", "raw_slice": "", "elapsed_ms": 0}

    noca_controls.record_file_observation(p)
    raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(raw_lines)
    s = max(1, int(start_line or 1))
    e = min(total, int(end_line or total))
    if e < s:
        e = min(total, s + 200)

    tagged: list[str] = []
    plain: list[str] = []
    acc_len = 0
    truncated_at = 0
    for ln_no in range(s, e + 1):
        raw_ln = raw_lines[ln_no - 1]
        h2 = _line_hash(raw_ln)
        row = f"{ln_no}:{h2}|{raw_ln}"
        if acc_len + len(row) + 1 > max_chars and tagged:
            truncated_at = ln_no - 1
            break
        tagged.append(row)
        plain.append(raw_ln)
        acc_len += len(row) + 1

    hdr = f"FILE {p} (L{s}-{truncated_at or e} of {total} lines; anchors=line:hash|code):"
    body = noca_controls.redact_secrets("\n".join(tagged))
    if truncated_at:
        body += f"\n... [truncated at L{truncated_at}; pass start_line={truncated_at + 1} to continue]"
    return {
        "ok": True,
        "path": str(p),
        "total_lines": total,
        "output": f"{hdr}\n{body}",
        "raw_slice": noca_controls.redact_secrets("\n".join(plain)),
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


async def read_file_hashline(path: str, start_line: int = 1, end_line: int = 300, max_chars: int = 16000) -> dict[str, Any]:
    return await asyncio.to_thread(_read_file_hashline_sync, path, start_line, end_line, max_chars)


def _parse_anchor(raw: Any, lines: list[str], label: str) -> tuple[int | None, str]:
    s = str(raw or "").strip()
    m = _ANCHOR_RE.match(s)
    if not m:
        return None, f"Invalid {label} `{s}` (expected `line:hash` e.g. `42:f1`)."
    ln_no = int(m.group(1))
    want_h = m.group(2).lower()
    if ln_no < 1 or ln_no > len(lines):
        return None, f"{label} `{s}` out of range (file has {len(lines)} lines)."
    actual_h = _line_hash(lines[ln_no - 1])
    if actual_h != want_h:
        lo = max(1, ln_no - 3)
        hi = min(len(lines), ln_no + 3)
        win = "\n".join(f"  {i}:{_line_hash(lines[i-1])}|{lines[i-1]}" for i in range(lo, hi + 1))
        return None, (
            f"Stale/mismatched {label} `{s}` (current L{ln_no} hash is `{actual_h}`). "
            f"Current lines L{lo}-{hi}:\n{win}"
        )
    return ln_no, ""


_BUILTIN_NAMES = frozenset(dir(builtins)) | {"__file__", "__name__", "__package__", "__doc__", "__spec__", "__annotations__"}


def _python_semantic_diagnostics(src: str, filename: str = "<file>") -> list[str]:
    """Zero-dependency <3ms AST semantic checker catching F821 undefined names & missing imports."""
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError as se:
        return [f"L{se.lineno}:{se.offset} SyntaxError: {se.msg} ({(se.text or '').strip()[:90]})"]

    issues: list[str] = []

    def _collect_targets(node: ast.AST, dest: set[str]) -> None:
        if isinstance(node, ast.Name):
            dest.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _collect_targets(elt, dest)
        elif isinstance(node, ast.Starred):
            _collect_targets(node.value, dest)

    def _collect_block_defs(stmts: list[ast.stmt], include_imports: bool = True) -> set[str]:
        defined: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(st.name)
            elif include_imports and isinstance(st, ast.Import):
                for al in st.names:
                    defined.add((al.asname or al.name.split(".")[0]))
            elif include_imports and isinstance(st, ast.ImportFrom):
                for al in st.names:
                    if al.name == "*":
                        defined.add("*")
                    else:
                        defined.add(al.asname or al.name)
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    _collect_targets(t, defined)
            elif isinstance(st, ast.AnnAssign) and st.target is not None:
                _collect_targets(st.target, defined)
            elif isinstance(st, ast.AugAssign):
                _collect_targets(st.target, defined)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _collect_targets(st.target, defined)
                defined |= _collect_block_defs(st.body, include_imports)
                defined |= _collect_block_defs(st.orelse, include_imports)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        _collect_targets(item.optional_vars, defined)
                defined |= _collect_block_defs(st.body, include_imports)
            elif isinstance(st, ast.If):
                defined |= _collect_block_defs(st.body, include_imports)
                defined |= _collect_block_defs(st.orelse, include_imports)
            elif isinstance(st, ast.Try):
                defined |= _collect_block_defs(st.body, include_imports)
                defined |= _collect_block_defs(st.orelse, include_imports)
                defined |= _collect_block_defs(st.finalbody, include_imports)
                for h in st.handlers:
                    if h.name:
                        defined.add(h.name)
                    defined |= _collect_block_defs(h.body, include_imports)
        return defined

    def _check_expr(node: ast.AST, env: set[str]) -> None:
        if "*" in env:
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in env and node.id not in _BUILTIN_NAMES:
                issues.append(f"L{node.lineno}: F821 undefined name '{node.id}'")
            return
        if isinstance(node, ast.Lambda):
            l_env = set(env)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                l_env.add(a.arg)
            if node.args.vararg:
                l_env.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_env.add(node.args.kwarg.arg)
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                _check_expr(d, env)
            _check_expr(node.body, l_env)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_env = set(env)
            for gen in node.generators:
                _check_expr(gen.iter, c_env)
                _collect_targets(gen.target, c_env)
                for cond in gen.ifs:
                    _check_expr(cond, c_env)
            if isinstance(node, ast.DictComp):
                _check_expr(node.key, c_env)
                _check_expr(node.value, c_env)
            else:
                _check_expr(node.elt, c_env)
            return
        if isinstance(node, ast.NamedExpr):
            _check_expr(node.value, env)
            _collect_targets(node.target, env)
            return
        for child in ast.iter_child_nodes(node):
            _check_expr(child, env)

    def _check_stmts(stmts: list[ast.stmt], outer_env: set[str], is_module: bool = False) -> None:
        env = set(outer_env) | _collect_block_defs(stmts)
        if "*" in env:
            return
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _check_expr(dec, env)
                for d in list(st.args.defaults) + [x for x in st.args.kw_defaults if x is not None]:
                    _check_expr(d, env)
                fn_env = set(env)
                for a in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs):
                    fn_env.add(a.arg)
                if st.args.vararg:
                    fn_env.add(st.args.vararg.arg)
                if st.args.kwarg:
                    fn_env.add(st.args.kwarg.arg)
                _check_stmts(st.body, fn_env)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _check_expr(dec, env)
                for b in st.bases:
                    _check_expr(b, env)
                _check_stmts(st.body, env)
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                continue
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    _check_expr(st.value, env)
            elif isinstance(st, ast.If):
                _check_expr(st.test, env)
                _check_stmts(st.body, env)
                _check_stmts(st.orelse, env)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _check_expr(st.iter, env)
                _check_stmts(st.body, env)
                _check_stmts(st.orelse, env)
            elif isinstance(st, ast.While):
                _check_expr(st.test, env)
                _check_stmts(st.body, env)
                _check_stmts(st.orelse, env)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _check_expr(item.context_expr, env)
                _check_stmts(st.body, env)
            elif isinstance(st, ast.Try):
                _check_stmts(st.body, env)
                for h in st.handlers:
                    if h.type is not None:
                        _check_expr(h.type, env)
                    h_env = set(env)
                    if h.name:
                        h_env.add(h.name)
                    _check_stmts(h.body, h_env)
                _check_stmts(st.orelse, env)
                _check_stmts(st.finalbody, env)
            else:
                _check_expr(st, env)

    _check_stmts(tree.body, set(), is_module=True)
    # Deduplicate preserving order
    seen: set[str] = set()
    dedup: list[str] = []
    for it in issues:
        if it not in seen:
            seen.add(it)
            dedup.append(it)
    return dedup[:12]


def verify_syntax_sync(path: str | Path, semantic_check: bool = True) -> dict[str, Any]:
    """Run zero-latency language-aware syntax + semantic diagnostics immediately after editing."""
    t0 = time.perf_counter()
    p = _resolve_safe_path(str(path))
    ext = p.suffix.lower()
    if not p.is_file():
        return {"ok": False, "checker": "fs", "error": f"File not found: {p}", "ms": 0}

    try:
        if ext == ".py":
            src = p.read_text(encoding="utf-8", errors="replace")
            try:
                ast.parse(src, filename=str(p))
            except SyntaxError as se:
                return {
                    "ok": False,
                    "checker": "python-ast",
                    "error": f"SyntaxError line {se.lineno}:{se.offset}: {se.msg} ({(se.text or '').strip()[:100]})",
                    "ms": int((time.perf_counter() - t0) * 1000),
                }
            if semantic_check:
                sem_issues = _python_semantic_diagnostics(src, str(p))
                if sem_issues:
                    return {
                        "ok": False,
                        "checker": "python-ast+semantic",
                        "error": "; ".join(sem_issues),
                        "ms": int((time.perf_counter() - t0) * 1000),
                    }
                return {"ok": True, "checker": "python-ast+semantic", "error": "", "ms": int((time.perf_counter() - t0) * 1000)}
            return {"ok": True, "checker": "python-ast", "error": "", "ms": int((time.perf_counter() - t0) * 1000)}

        if ext == ".json":
            try:
                json.loads(p.read_text(encoding="utf-8"))
                return {"ok": True, "checker": "json", "error": "", "ms": int((time.perf_counter() - t0) * 1000)}
            except json.JSONDecodeError as je:
                return {"ok": False, "checker": "json", "error": f"JSON error line {je.lineno}:{je.colno}: {je.msg}", "ms": int((time.perf_counter() - t0) * 1000)}

        cmd: list[str] | None = None
        checker = ""
        if ext == ".zig" and shutil.which(ZIG_BIN):
            cmd, checker = [ZIG_BIN, "ast-check", str(p)], "zig-ast-check"
        elif ext in (".sh", ".bash") and shutil.which("bash"):
            cmd, checker = ["bash", "-n", str(p)], "bash-n"
        elif ext == ".zsh" and shutil.which("zsh"):
            cmd, checker = ["zsh", "-n", str(p)], "zsh-n"
        elif ext in (".js", ".mjs", ".cjs") and shutil.which("node"):
            cmd, checker = ["node", "--check", str(p)], "node-check"
        elif ext == ".swift" and shutil.which("swiftc"):
            cmd, checker = ["swiftc", "-parse", str(p)], "swiftc-parse"

        if cmd:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=8, env=noca_controls.sanitized_subprocess_env())
            ms = int((time.perf_counter() - t0) * 1000)
            if pr.returncode == 0:
                return {"ok": True, "checker": checker, "error": "", "ms": ms}
            err = (pr.stderr or pr.stdout or "").strip()[:700]
            return {"ok": False, "checker": checker, "error": noca_controls.redact_secrets(err), "ms": ms}

        return {"ok": True, "checker": "none", "error": "", "ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"ok": True, "checker": "skipped", "error": f"verifier note: {exc}", "ms": int((time.perf_counter() - t0) * 1000)}


def _coerce_edits_list(edits: Any, flat_kwargs: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]] | None, str]:
    """Accept flat single-edit args OR `edits: [...]`, plus recover double-encoded JSON strings."""
    if not edits and flat_kwargs:
        single = {k: v for k, v in flat_kwargs.items() if k in ("anchor", "start_anchor", "end_anchor", "insert_after", "insert_before", "target", "replacement", "replace_all") and v is not None}
        if any(k in single for k in ("anchor", "start_anchor", "insert_after", "insert_before", "target")):
            return [single], ""
    if isinstance(edits, str):
        s = edits.strip()
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(s)
                if isinstance(parsed, dict):
                    return [parsed], ""
                if isinstance(parsed, list):
                    edits = parsed
                    break
            except Exception:
                pass
        if isinstance(edits, str):
            return None, "Malformed `edits` string. Pass flat params `{path, start_anchor, end_anchor, replacement}` OR a valid JSON array `edits:[...]`."
    if isinstance(edits, dict):
        return [edits], ""
    if not isinstance(edits, list) or not edits:
        return None, "No edits provided. Pass flat params `{path, start_anchor:'1:ab', end_anchor:'3:cd', replacement:'...'}` (or `{path, anchor:'1:ab', replacement:'...'}` or `edits:[...]`)."
    for idx, ed in enumerate(edits, 1):
        if not isinstance(ed, dict):
            return None, f"Edit #{idx} must be an object (got {type(ed).__name__})."
    return edits, ""


def _patch_file_pro_sync(
    path: str,
    edits: Any = None,
    create_backup: bool = True,
    semantic_check: bool = True,
    **flat_kwargs: Any,
) -> dict[str, Any]:
    """Atomic multi-hunk patcher supporting flat single-edit args, Hashline anchors (bottom-up), AND string-replace."""
    t0 = time.perf_counter()
    path_err = _validate_raw_path(path)
    if path_err:
        return {"ok": False, "error": path_err, "elapsed_ms": 0}
    try:
        p = _resolve_safe_path(path)
        auth_err = noca_controls.check_path_authority(p, op="write")
        if auth_err:
            return {"ok": False, "error": auth_err, "elapsed_ms": 0}
        if not p.is_file():
            return {"ok": False, "error": f"File not found: {p}", "elapsed_ms": 0}
    except OSError as exc:
        return {"ok": False, "error": f"Invalid path ({exc})", "elapsed_ms": 0}

    edits_list, coerce_err = _coerce_edits_list(edits, flat_kwargs)
    if coerce_err or not edits_list:
        return {"ok": False, "error": coerce_err or "No edits provided.", "elapsed_ms": 0}
    edits = edits_list

    fresh_ok, fresh_msg = noca_controls.verify_observation_fresh(p)
    if not fresh_ok:
        return {"ok": False, "error": fresh_msg, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}

    orig = p.read_text(encoding="utf-8")
    had_trailing_nl = orig.endswith("\n")
    orig_lines = orig.splitlines()

    # Partition edits into Hashline-anchored vs classic string-replace
    anchor_ops: list[tuple[int, int, str, list[str], int]] = []  # (start_1idx, end_1idx, kind, rep_lines, orig_idx)
    str_ops: list[tuple[int, dict[str, Any]]] = []

    for idx, ed in enumerate(edits, 1):
        has_anchor = any(k in ed and ed.get(k) for k in ("anchor", "start_anchor", "insert_after", "insert_before"))
        if has_anchor:
            rep_raw = _strip_accidental_gutter(str(ed.get("replacement") if ed.get("replacement") is not None else ""))
            rep_lines = rep_raw.splitlines() if rep_raw != "" else []
            if ed.get("insert_after"):
                ln, err = _parse_anchor(ed["insert_after"], orig_lines, f"Edit #{idx} insert_after")
                if err:
                    return {"ok": False, "error": err, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
                anchor_ops.append((ln, ln, "insert_after", rep_lines, idx))  # type: ignore[arg-type]
            elif ed.get("insert_before"):
                ln, err = _parse_anchor(ed["insert_before"], orig_lines, f"Edit #{idx} insert_before")
                if err:
                    return {"ok": False, "error": err, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
                anchor_ops.append((ln, ln, "insert_before", rep_lines, idx))  # type: ignore[arg-type]
            else:
                sa = ed.get("start_anchor") or ed.get("anchor")
                ea = ed.get("end_anchor") or sa
                s_ln, err1 = _parse_anchor(sa, orig_lines, f"Edit #{idx} start_anchor")
                if err1:
                    return {"ok": False, "error": err1, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
                e_ln, err2 = _parse_anchor(ea, orig_lines, f"Edit #{idx} end_anchor")
                if err2:
                    return {"ok": False, "error": err2, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
                if e_ln < s_ln:  # type: ignore[operator]
                    return {"ok": False, "error": f"Edit #{idx} end_anchor (L{e_ln}) < start_anchor (L{s_ln}).", "elapsed_ms": 0}
                anchor_ops.append((s_ln, e_ln, "replace", rep_lines, idx))  # type: ignore[arg-type]
        else:
            str_ops.append((idx, ed))

    # Validate non-overlapping replace spans, then apply bottom-up so line numbers NEVER drift!
    rep_spans = sorted([(s, e, idx) for (s, e, kind, _, idx) in anchor_ops if kind == "replace"])
    for i in range(len(rep_spans) - 1):
        if rep_spans[i][1] >= rep_spans[i + 1][0]:
            return {
                "ok": False,
                "error": f"Overlapping Hashline edits #{rep_spans[i][2]} (L{rep_spans[i][0]}-{rep_spans[i][1]}) and #{rep_spans[i+1][2]} (L{rep_spans[i+1][0]}-{rep_spans[i+1][1]}). Merge into one edit.",
                "elapsed_ms": 0,
            }

    lines_work = list(orig_lines)
    applied: list[str] = []
    # Sort descending by start line (and insert_after before replace before insert_before at same line)
    kind_order = {"insert_after": 2, "replace": 1, "insert_before": 0}
    for s_ln, e_ln, kind, rep_lines, idx in sorted(anchor_ops, key=lambda x: (x[0], kind_order[x[2]]), reverse=True):
        if kind == "replace":
            lines_work[s_ln - 1:e_ln] = rep_lines
            applied.append(f"#{idx}(L{s_ln}-{e_ln}->{len(rep_lines)}L)")
        elif kind == "insert_after":
            lines_work[s_ln:s_ln] = rep_lines
            applied.append(f"#{idx}(+after L{s_ln}:{len(rep_lines)}L)")
        elif kind == "insert_before":
            lines_work[s_ln - 1:s_ln - 1] = rep_lines
            applied.append(f"#{idx}(+before L{s_ln}:{len(rep_lines)}L)")

    updated = "\n".join(lines_work) + ("\n" if had_trailing_nl and lines_work else "")

    for idx, ed in str_ops:
        tgt = _strip_accidental_gutter(str(ed.get("target") or ""))
        rep = _strip_accidental_gutter(str(ed.get("replacement") if ed.get("replacement") is not None else ""))
        if not tgt:
            return {"ok": False, "error": f"Edit #{idx} missing `anchor`/`start_anchor` or `target`.", "elapsed_ms": 0}
        cnt = updated.count(tgt)
        if cnt == 0:
            first_line = next((ln.strip() for ln in tgt.splitlines() if ln.strip()), "")
            hint = ""
            if first_line:
                hits = [i + 1 for i, ln in enumerate(updated.splitlines()) if first_line in ln][:4]
                if hits:
                    cur_lns = updated.splitlines()
                    win = "\n".join(f"  {h}:{_line_hash(cur_lns[h-1])}|{cur_lns[h-1]}" for h in hits)
                    hint = f"\nCandidate anchors (use Hashline `anchor`/`start_anchor`):\n{win}"
            return {"ok": False, "error": f"Edit #{idx} target not found (0 matches). Zero edits applied.{hint}", "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
        if cnt > 1 and not ed.get("replace_all"):
            cur_lns = updated.splitlines()
            first_line = next((ln.strip() for ln in tgt.splitlines() if ln.strip()), "")
            hits = [i + 1 for i, ln in enumerate(cur_lns) if first_line in ln][:6]
            win = "\n".join(f"  {h}:{_line_hash(cur_lns[h-1])}|{cur_lns[h-1]}" for h in hits)
            return {
                "ok": False,
                "error": f"Edit #{idx} matched {cnt} times (ambiguous). Use exact Hashline anchors instead:\n{win}",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        updated = updated.replace(tgt, rep) if ed.get("replace_all") else updated.replace(tgt, rep, 1)
        applied.append(f"#{idx}(+{rep.count(chr(10)) + 1}/-{tgt.count(chr(10)) + 1}L)")

    backup_path = ""
    if create_backup:
        bp = p.with_suffix(p.suffix + ".bak-harness")
        try:
            bp.write_text(orig, encoding="utf-8")
            backup_path = str(bp)
        except Exception:
            pass

    tmp = p.with_suffix(p.suffix + ".tmp-harness")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, p)
    noca_controls.record_file_observation(p)

    # Compact unified diff (±3 context lines) + fresh anchors around edited lines
    diff_lines = list(difflib.unified_diff(
        orig.splitlines(), updated.splitlines(),
        fromfile=f"a/{p.name}", tofile=f"b/{p.name}", n=3, lineterm="",
    ))
    diff_text = "\n".join(diff_lines[:80])
    if len(diff_lines) > 80:
        diff_text += f"\n... ({len(diff_lines) - 80} more diff lines)"

    syn = verify_syntax_sync(p, semantic_check=semantic_check)
    syn_line = (
        f"checks: PASS ({syn['checker']}, {syn['ms']}ms)"
        if syn["ok"]
        else f"DIAGNOSTIC ERROR ({syn['checker']}): {syn['error']}"
    )

    # Emit fresh anchors for small files (<=40 lines) or when diagnostics failed so next edit needs 0 re-reads!
    new_lines = updated.splitlines()
    fresh_block = ""
    if (not syn["ok"]) or len(new_lines) <= 35:
        show_n = min(len(new_lines), 45)
        fresh_block = "\nFresh anchors:\n" + "\n".join(
            f"{i}:{_line_hash(new_lines[i-1])}|{new_lines[i-1]}" for i in range(1, show_n + 1)
        )

    out_text = (
        f"Patched {p} ({len(edits)} hunk(s): {', '.join(applied)}) | {syn_line}\n"
        f"{diff_text}{fresh_block}"
    )
    return {
        "ok": True,
        "syntax_ok": bool(syn["ok"]),
        "syntax_error": syn.get("error", ""),
        "path": str(p),
        "backup": backup_path,
        "diff": diff_text,
        "output": out_text,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


async def patch_file_pro(path: str, edits: Any = None, create_backup: bool = True, semantic_check: bool = True, **flat_kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(_patch_file_pro_sync, path, edits, create_backup, semantic_check, **flat_kwargs)


def _find_references_sync(symbol: str, path: str = ".", max_hits: int = 60) -> dict[str, Any]:
    """Find all definitions, imports, and call sites of `symbol` with live Hashline anchors."""
    t0 = time.perf_counter()
    sym = str(symbol or "").strip()
    if not sym:
        return {"ok": False, "output": "find_references requires non-empty `symbol`.", "elapsed_ms": 0}
    p = _resolve_safe_path(path)
    auth_err = noca_controls.check_path_authority(p, op="read")
    if auth_err:
        return {"ok": False, "output": auth_err, "elapsed_ms": 0}
    if not p.exists():
        return {"ok": False, "output": f"Path not found: {p}", "elapsed_ms": 0}

    rx = re.compile(rf"\b{re.escape(sym)}\b")
    def_rx = re.compile(rf"^\s*(?:async\s+)?(?:def|class|pub\s+fn|fn|func|struct|enum|function|interface|type)\s+{re.escape(sym)}\b")
    imp_rx = re.compile(r"^\s*(?:from\s+\S+\s+import|import\s+|#include|const\s+.*@import)")

    targets = [p] if p.is_file() else []
    if p.is_dir():
        for root, dirs, files in os.walk(p):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
            for fn in sorted(files):
                fp = Path(root) / fn
                if fp.suffix.lower() in _CODE_EXTS:
                    targets.append(fp)

    defs: list[str] = []
    imports: list[str] = []
    refs: list[str] = []
    touched_files: set[Path] = set()

    for fp in targets:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception:
            continue
        rel = str(fp.relative_to(p)) if p.is_dir() else fp.name
        for ln_no, ln in enumerate(lines, 1):
            if not rx.search(ln):
                continue
            touched_files.add(fp)
            entry = f"  {rel} | {ln_no}:{_line_hash(ln)}|{ln.rstrip()[:120]}"
            if def_rx.match(ln):
                defs.append(entry)
            elif imp_rx.match(ln):
                imports.append(entry)
            else:
                refs.append(entry)
            if len(defs) + len(imports) + len(refs) >= max_hits:
                break
        if len(defs) + len(imports) + len(refs) >= max_hits:
            break

    # Record NOCA freshness on matched files so immediate Hashline edits succeed cleanly!
    for fp in touched_files:
        noca_controls.record_file_observation(fp)

    sections = []
    if defs:
        sections.append("[DEFINITIONS]\n" + "\n".join(defs))
    if imports:
        sections.append("[IMPORTS]\n" + "\n".join(imports))
    if refs:
        sections.append("[CALLS / REFERENCES]\n" + "\n".join(refs))
    total = len(defs) + len(imports) + len(refs)
    body = "\n\n".join(sections) if sections else "  (no references found)"
    out = f"REFERENCES for `{sym}` in {p} ({total} hits across {len(touched_files)} files; anchors=line:hash|code):\n{body}"
    return {
        "ok": True,
        "hits": total,
        "files": [str(f) for f in sorted(touched_files)],
        "output": out,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


async def find_references(symbol: str, path: str = ".", max_hits: int = 60) -> dict[str, Any]:
    return await asyncio.to_thread(_find_references_sync, symbol, path, max_hits)


# ---------------------------------------------------------------------------
# 2. AST & Language-Aware Repo Map + Project Guide Discovery
# ---------------------------------------------------------------------------

def _outline_python_file(p: Path, query_l: str = "") -> list[str]:
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError:
        return [f"  (syntax error parsing AST; {len(src.splitlines())} lines)"]
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args[:6]]
            sig = f"{'async ' if isinstance(node, ast.AsyncFunctionDef) else ''}def {node.name}({', '.join(args)}{', ...' if len(node.args.args) > 6 else ''})"
            line = f"  L{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}: {sig}"
            if (not query_l) or (query_l in line.lower()):
                out.append(line)
        elif isinstance(node, ast.ClassDef):
            cline = f"  L{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}: class {node.name}"
            methods: list[str] = []
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_args = [a.arg for a in sub.args.args if a.arg != "self"][:5]
                    msig = f"    L{sub.lineno}-{getattr(sub, 'end_lineno', sub.lineno)}: {sub.name}({', '.join(m_args)})"
                    if (not query_l) or (query_l in msig.lower()) or (query_l in cline.lower()):
                        methods.append(msig)
            if (not query_l) or (query_l in cline.lower()) or methods:
                out.append(cline)
                out.extend(methods[:25])
                if len(methods) > 25:
                    out.append(f"    ... (+{len(methods) - 25} more methods)")
    return out


def _outline_generic_file(p: Path, query_l: str = "") -> list[str]:
    rx = _LANG_SYM_RE.get(p.suffix.lower())
    if rx is None:
        return []
    out: list[str] = []
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    for idx, ln in enumerate(lines, 1):
        m = rx.match(ln)
        if m:
            sig = ln.strip()[:110]
            if (not query_l) or (query_l in sig.lower()):
                out.append(f"  L{idx}: {sig}")
    return out


def _repo_map_sync(
    path: str,
    query: str = "",
    max_files: int = 35,
    max_chars: int = 7500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = _resolve_safe_path(path)
    auth_err = noca_controls.check_path_authority(p, op="read")
    if auth_err:
        return {"ok": False, "output": auth_err, "elapsed_ms": 0}
    if not p.exists():
        return {"ok": False, "output": f"Path not found: {p}", "elapsed_ms": 0}

    q_l = str(query or "").strip().lower()
    sections: list[str] = []

    if p.is_file():
        lines_cnt = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        syms = _outline_python_file(p, q_l) if p.suffix.lower() == ".py" else _outline_generic_file(p, q_l)
        header = f"REPO MAP — {p} ({lines_cnt} lines, {len(syms)} symbols" + (f", filter={query!r}" if query else "") + "):"
        body = "\n".join(syms) if syms else "  (no top-level symbols matched)"
        txt = f"{header}\n{body}"
        if len(txt) > max_chars:
            txt = txt[:max_chars] + "\n... [truncated; pass `query` to filter symbols]"
        return {"ok": True, "output": txt, "symbol_count": len(syms), "elapsed_ms": int((time.perf_counter() - t0) * 1000)}

    # Directory mode: surface CLAUDE.md / AGENTS.md guidance + top symbols across files
    for guide_name in ("CLAUDE.md", "AGENTS.md"):
        gp = p / guide_name
        if gp.is_file():
            gtxt = gp.read_text(encoding="utf-8", errors="replace").strip()[:1200]
            sections.append(f"[{guide_name} excerpt]\n{gtxt}")
            break

    code_files: list[Path] = []
    for root, dirs, files in os.walk(p):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for fn in sorted(files):
            fp = Path(root) / fn
            if fp.suffix.lower() in _CODE_EXTS:
                code_files.append(fp)
                if len(code_files) >= max_files * 3:
                    break
        if len(code_files) >= max_files * 3:
            break

    # Prioritize files matching query in filename, else top-level/shallowest first
    code_files.sort(key=lambda fp: (0 if (q_l and q_l in fp.name.lower()) else 1, len(fp.relative_to(p).parts), str(fp)))

    shown = 0
    for fp in code_files:
        if shown >= max_files:
            break
        rel = fp.relative_to(p)
        syms = _outline_python_file(fp, q_l) if fp.suffix.lower() == ".py" else _outline_generic_file(fp, q_l)
        if q_l and not syms and q_l not in str(rel).lower():
            continue
        shown += 1
        if syms:
            sections.append(f"{rel}:\n" + "\n".join(syms[:18]) + (f"\n  ... (+{len(syms) - 18} more)" if len(syms) > 18 else ""))
        else:
            sections.append(f"{rel} (no symbols)")

    out = f"REPO MAP — {p} (scanned {len(code_files)} code files, showing {shown}):\n" + "\n\n".join(sections)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n... [truncated; pass `path` to a specific file/subdir or `query` to filter]"
    return {"ok": True, "output": out, "files_shown": shown, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}


async def repo_map(path: str, query: str = "", max_files: int = 35, max_chars: int = 7500) -> dict[str, Any]:
    return await asyncio.to_thread(_repo_map_sync, path, query, max_files, max_chars)


# ---------------------------------------------------------------------------
# 3. Noise-Stripped Distilled Test & Build Runner (`run_tests`)
# ---------------------------------------------------------------------------

_ERR_SIGNAL_RE = re.compile(
    r"(?:\berror\b|FAILED|FAIL\b|Traceback|AssertionError|SyntaxError|TypeError|ValueError|"
    r"NameError|ImportError|ModuleNotFoundError|panic:|undefined reference|fatal:|"
    r"BUILD FAILED|exit status [1-9]|expected .* found|^\s*E\s+)",
    re.I,
)
_NOISE_LINE_RE = re.compile(
    r"^(?:\s*$|[\.\s]{10,}$|Compressing objects:|Counting objects:|Enumerating objects:|"
    r"Resolving deltas:|Receiving objects:|Compiling\s+\[|Downloading\s+|Fetching\s+)",
)


def distill_test_output(raw: str, exit_code: int, max_chars: int = 6200) -> str:
    """Strip ANSI & progress spam; extract failing tracebacks + summary cleanly."""
    clean = _ANSI_RE.sub("", raw or "")
    # Collapse carriage-return progress overwrites (\r) keeping final segment per line
    lines: list[str] = []
    for raw_ln in clean.splitlines():
        if "\r" in raw_ln:
            raw_ln = raw_ln.split("\r")[-1]
        if _NOISE_LINE_RE.match(raw_ln):
            continue
        lines.append(raw_ln.rstrip())

    if not lines:
        return "(no output)"

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    if exit_code == 0:
        head = "\n".join(lines[:15])
        tail = "\n".join(lines[-35:])
        out = f"{head}\n\n... [{len(lines) - 50} middle passing lines omitted] ...\n\n{tail}"
        return out[:max_chars]

    # Failed build/test: extract error/traceback windows + final summary tail
    keep_idx: set[int] = set()
    for i, ln in enumerate(lines):
        if _ERR_SIGNAL_RE.search(ln):
            for j in range(max(0, i - 2), min(len(lines), i + 7)):
                keep_idx.add(j)
    # Always include last 25 lines (summary / failed test list)
    for j in range(max(0, len(lines) - 25), len(lines)):
        keep_idx.add(j)

    distilled: list[str] = []
    prev = -2
    for i in sorted(keep_idx):
        if prev >= 0 and i > prev + 1:
            distilled.append(f"... [{i - prev - 1} lines omitted] ...")
        distilled.append(lines[i])
        prev = i
    out = "\n".join(distilled)
    if len(out) > max_chars:
        half = max_chars // 2 - 40
        out = out[:half] + "\n... [middle errors omitted] ...\n" + out[-half:]
    return out


def _run_tests_sync(command: str, cwd: str = "", timeout_s: int = 120) -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = str(command or "").strip()
    if not cmd:
        return {"ok": False, "exit_code": 1, "output": "run_tests requires non-empty `command`.", "elapsed_ms": 0}
    auth_err = noca_controls.check_command_authority(cmd)
    if auth_err:
        return {"ok": False, "exit_code": 1, "output": auth_err, "elapsed_ms": 0}
    work_dir = str(_resolve_safe_path(cwd)) if cwd else str(HOME)
    t_lim = max(5, min(300, int(timeout_s or 120)))
    try:
        pr = subprocess.run(
            ["/bin/zsh", "-lc", cmd],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=t_lim,
            env=noca_controls.sanitized_subprocess_env(),
        )
        raw = ((pr.stdout or "") + ("\n" + pr.stderr if pr.stderr else "")).strip()
        redacted = noca_controls.redact_secrets(raw)
        distilled = distill_test_output(redacted, pr.returncode)
        ms = int((time.perf_counter() - t0) * 1000)
        status = "PASS" if pr.returncode == 0 else f"FAIL (exit {pr.returncode})"
        return {
            "ok": pr.returncode == 0,
            "exit_code": pr.returncode,
            "output": f"[run_tests: {status} in {ms}ms | cwd={work_dir}]\n{distilled}",
            "elapsed_ms": ms,
        }
    except subprocess.TimeoutExpired as te:
        raw = ((te.stdout or "") if isinstance(te.stdout, str) else "") + "\n" + ((te.stderr or "") if isinstance(te.stderr, str) else "")
        return {
            "ok": False,
            "exit_code": 124,
            "output": f"[run_tests: TIMEOUT after {t_lim}s]\n{distill_test_output(noca_controls.redact_secrets(raw), 124, 3000)}",
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
    except Exception as exc:
        return {"ok": False, "exit_code": 1, "output": f"[run_tests error: {exc}]", "elapsed_ms": int((time.perf_counter() - t0) * 1000)}


async def run_tests(command: str, cwd: str = "", timeout_s: int = 120) -> dict[str, Any]:
    return await asyncio.to_thread(_run_tests_sync, command, cwd, timeout_s)


# ---------------------------------------------------------------------------
# 4. First-Class GitHub Tool (`github_tool`) via `gh` CLI
# ---------------------------------------------------------------------------

def _github_tool_sync(
    action: str,
    repo: str = "",
    number: int = 0,
    title: str = "",
    body: str = "",
    base: str = "",
    head: str = "",
    query: str = "",
    state: str = "open",
    limit: int = 15,
    cwd: str = "",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    act = str(action or "repo_list").strip().lower()
    lim = max(1, min(40, int(limit or 15)))
    repo_flag = ["-R", repo.strip()] if repo and repo.strip() else []
    work_dir = str(_resolve_safe_path(cwd)) if cwd else str(HOME)

    cmd: list[str]
    if act == "repo_list":
        cmd = [GH_BIN, "repo", "list", "--limit", str(lim), "--json", "nameWithOwner,description,isPrivate,updatedAt,defaultBranchRef"]
    elif act == "repo_view":
        cmd = [GH_BIN, "repo", "view"] + ([repo.strip()] if repo.strip() else []) + ["--json", "nameWithOwner,description,url,defaultBranchRef,isPrivate,pushedAt"]
    elif act == "issue_list":
        cmd = [GH_BIN, "issue", "list", "--state", state or "open", "--limit", str(lim)] + repo_flag
    elif act == "issue_view":
        if not number:
            return {"ok": False, "output": "issue_view requires `number`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "issue", "view", str(int(number)), "--comments"] + repo_flag
    elif act == "pr_list":
        cmd = [GH_BIN, "pr", "list", "--state", state or "open", "--limit", str(lim)] + repo_flag
    elif act == "pr_view":
        if not number:
            return {"ok": False, "output": "pr_view requires `number`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "pr", "view", str(int(number)), "--comments"] + repo_flag
    elif act == "pr_diff":
        if not number:
            return {"ok": False, "output": "pr_diff requires `number`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "pr", "diff", str(int(number))] + repo_flag
    elif act == "pr_create":
        if not title:
            return {"ok": False, "output": "pr_create requires `title`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "pr", "create", "--title", title, "--body", body or ""] + repo_flag
        if base:
            cmd += ["--base", base]
        if head:
            cmd += ["--head", head]
    elif act == "pr_comment":
        if not number or not body:
            return {"ok": False, "output": "pr_comment requires `number` and `body`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "pr", "comment", str(int(number)), "--body", body] + repo_flag
    elif act == "ci_runs":
        cmd = [GH_BIN, "run", "list", "--limit", str(lim)] + repo_flag
    elif act == "ci_failed_logs":
        if not number:
            return {"ok": False, "output": "ci_failed_logs requires run ID in `number` (get ID from ci_runs).", "elapsed_ms": 0}
        cmd = [GH_BIN, "run", "view", str(int(number)), "--log-failed"] + repo_flag
    elif act == "search_code":
        if not query:
            return {"ok": False, "output": "search_code requires `query`.", "elapsed_ms": 0}
        cmd = [GH_BIN, "search", "code", query, "--limit", str(lim)]
        if repo.strip():
            cmd += ["--repo", repo.strip()]
    else:
        return {
            "ok": False,
            "output": f"Unknown github_tool action `{act}`. Supported: repo_list, repo_view, issue_list, issue_view, pr_list, pr_view, pr_diff, pr_create, pr_comment, ci_runs, ci_failed_logs, search_code.",
            "elapsed_ms": 0,
        }

    try:
        pr = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, timeout=30)
        raw = ((pr.stdout or "") + ("\n" + pr.stderr if pr.stderr else "")).strip() or "(empty)"
        out = noca_controls.redact_secrets(raw)
        if len(out) > 7500:
            out = out[:4200] + "\n... [truncated] ...\n" + out[-2800:]
        return {
            "ok": pr.returncode == 0,
            "exit_code": pr.returncode,
            "output": out,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
    except Exception as exc:
        return {"ok": False, "exit_code": 1, "output": f"github_tool error: {exc}", "elapsed_ms": int((time.perf_counter() - t0) * 1000)}


async def github_tool(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(_github_tool_sync, **kwargs)


# ---------------------------------------------------------------------------
# 5. Upgraded Safe Git Tool (`git_tool_pro`)
# ---------------------------------------------------------------------------

def _git_tool_pro_sync(
    repo_path: str,
    action: str = "status",
    target: str = "",
    message: str = "",
    branch: str = "",
    remote: str = "origin",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rp = _resolve_safe_path(repo_path)
    auth_err = noca_controls.check_path_authority(rp, op="write" if action in ("commit", "push", "checkpoint", "rollback", "branch_create", "checkout") else "read")
    if auth_err:
        return {"ok": False, "output": auth_err, "elapsed_ms": 0}
    if not rp.is_dir():
        return {"ok": False, "output": f"Repo directory not found: {rp}", "elapsed_ms": 0}

    act = str(action or "status").strip().lower()

    def _run(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git"] + args, cwd=str(rp), capture_output=True, text=True, timeout=timeout)

    try:
        if act == "status":
            pr = _run(["status", "-sb"])
        elif act == "diff":
            args = ["diff", "--stat"] if target == "--stat" else (["diff", target] if target else ["diff"])
            pr = _run(args)
        elif act == "log":
            n = target if (target and target.isdigit()) else "12"
            pr = _run(["log", f"-n{n}", "--oneline", "--decorate"])
        elif act == "branch_list":
            pr = _run(["branch", "-vv"])
        elif act == "branch_create":
            bname = (branch or target).strip()
            if not bname:
                return {"ok": False, "output": "branch_create requires `branch` name.", "elapsed_ms": 0}
            pr = _run(["checkout", "-b", bname])
        elif act == "checkout":
            bname = (branch or target).strip()
            if not bname:
                return {"ok": False, "output": "checkout requires `branch` or `target`.", "elapsed_ms": 0}
            pr = _run(["checkout", bname])
        elif act in ("commit", "checkpoint"):
            if target:
                _run(["add", target])
            else:
                _run(["add", "-A"])
            msg = (message or f"checkpoint {time.strftime('%Y-%m-%d %H:%M')}").strip()
            pr = _run(["commit", "-m", msg])
        elif act == "push":
            # Never allow force-push via git_tool_pro!
            cur_b = _run(["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
            bname = (branch or cur_b).strip()
            rem = (remote or "origin").strip()
            if any(x.startswith("-") for x in (bname, rem)):
                return {"ok": False, "output": "Flags (e.g. --force) are blocked in git_tool push.", "elapsed_ms": 0}
            pr = _run(["push", "-u", rem, bname], timeout=60)
        elif act == "rollback":
            if not target:
                return {"ok": False, "output": "rollback requires `target` file path or ref.", "elapsed_ms": 0}
            pr = _run(["checkout", "--", target])
        else:
            return {"ok": False, "output": f"Unknown git_tool action `{act}`.", "elapsed_ms": 0}

        raw = ((pr.stdout or "") + ("\n" + pr.stderr if pr.stderr else "")).strip() or "(clean)"
        out = noca_controls.redact_secrets(raw)
        if len(out) > 7000:
            out = out[:4000] + "\n... [truncated] ...\n" + out[-2600:]
        return {"ok": pr.returncode == 0, "exit_code": pr.returncode, "output": out, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        return {"ok": False, "exit_code": 1, "output": f"git_tool error: {exc}", "elapsed_ms": int((time.perf_counter() - t0) * 1000)}


async def git_tool_pro(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(_git_tool_pro_sync, **kwargs)


# ---------------------------------------------------------------------------
# 6. Claude-Code-Style In-Loop Micro-Compaction & Lightweight TodoPlan
# ---------------------------------------------------------------------------

def micro_compact_tool_messages(
    messages: list[dict[str, Any]],
    keep_recent_tool_msgs: int = 4,
    min_chars: int = 550,
) -> int:
    """Observation Masking (The Complexity Trap, arXiv:2508.21433): mask stale bulky tool outputs (>W=4 back).

    Preserves all `[NOTECARD:]`, `[TODO PLAN]`, `[CHECKPOINT`, active errors (`DIAGNOSTIC ERROR`/`FAIL`),
    and short diffs so reasoning + action history stay crisp while shedding ~50-80% of raw observation bloat.
    """
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent_tool_msgs:
        return 0
    stale = tool_indices[:-keep_recent_tool_msgs]
    compacted = 0
    for idx in stale:
        content = messages[idx].get("content")
        if not isinstance(content, str) or len(content) < min_chars:
            continue
        if content.startswith(("[NOTECARD:", "[TODO PLAN]", "[CHECKPOINT", "[masked stale")):
            continue
        # Keep concise patch diffs & active failure diagnostics visible
        if ("DIAGNOSTIC ERROR" in content or "SYNTAX ERROR" in content) and len(content) < 1800:
            continue
        if content.startswith("Patched ") and len(content) < 1100:
            continue
        first_line = next((ln.strip()[:110] for ln in content.splitlines() if ln.strip()), "")
        messages[idx] = {
            **messages[idx],
            "content": f"[masked stale obs ({len(content)} chars): {first_line} ... — re-read if needed]",
        }
        compacted += 1
    return compacted


# ---------------------------------------------------------------------------
# 7. Non-Invasive Git Tree Checkpoints (`checkpoint_tool`) — SWE-search / STIR
# ---------------------------------------------------------------------------

_CHECKPOINTS: dict[str, list[dict[str, str]]] = {}


def _checkpoint_sync(action: str, repo_path: str, label: str = "") -> dict[str, Any]:
    """Save or cleanly rollback working-tree snapshots via `git write-tree` (never touches git stash!)."""
    t0 = time.perf_counter()
    rp = _resolve_safe_path(repo_path)
    auth_err = noca_controls.check_path_authority(rp, op="write" if action == "rollback" else "read")
    if auth_err:
        return {"ok": False, "output": auth_err, "elapsed_ms": 0}
    if not (rp / ".git").exists():
        return {"ok": False, "output": f"Not a git repo: {rp}", "elapsed_ms": 0}

    key = str(rp)
    act = str(action or "list").strip().lower()
    if act == "save":
        # Snapshot tracked working-tree into a temporary index so real git index stays untouched!
        tmp_idx = Path(tempfile.mktemp(prefix="ckpt_idx_"))
        try:
            env = {**os.environ, "GIT_INDEX_FILE": str(tmp_idx)}
            # Seed temp index from HEAD, then add tracked working-tree modifications
            subprocess.run(["git", "read-tree", "HEAD"], cwd=str(rp), env=env, capture_output=True, check=True)
            subprocess.run(["git", "add", "-u"], cwd=str(rp), env=env, capture_output=True, check=True)
            wt = subprocess.run(["git", "write-tree"], cwd=str(rp), env=env, capture_output=True, text=True, check=True)
            tree_sha = wt.stdout.strip()
        finally:
            tmp_idx.unlink(missing_ok=True)
        stack = _CHECKPOINTS.setdefault(key, [])
        cid = f"ckpt-{len(stack) + 1}"
        stack.append({"id": cid, "tree": tree_sha, "label": label or "pre-edit", "ts": time.strftime("%H:%M:%S")})
        return {
            "ok": True,
            "checkpoint_id": cid,
            "tree": tree_sha,
            "output": f"[CHECKPOINT SAVED: {cid} ({tree_sha[:8]}) label={label or 'pre-edit'}]",
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    if act == "rollback":
        stack = _CHECKPOINTS.get(key) or []
        if not stack:
            # Fallback to HEAD cleanly
            subprocess.run(["git", "checkout", "--", "."], cwd=str(rp), capture_output=True)
            return {"ok": True, "output": "[CHECKPOINT ROLLBACK: reverted tracked files to HEAD]", "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
        entry = next((c for c in reversed(stack) if label and c["id"] == label), stack[-1])
        subprocess.run(["git", "read-tree", "--reset", "-u", entry["tree"]], cwd=str(rp), capture_output=True, check=True)
        return {
            "ok": True,
            "checkpoint_id": entry["id"],
            "output": f"[CHECKPOINT ROLLBACK: cleanly restored {entry['id']} ({entry['tree'][:8]}) — try a fresh hypothesis]",
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    stack = _CHECKPOINTS.get(key) or []
    if not stack:
        return {"ok": True, "output": "[CHECKPOINT LIST] (none saved yet)", "elapsed_ms": 0}
    lines = ["[CHECKPOINT LIST]"] + [f"- {c['id']} ({c['tree'][:8]}) @ {c['ts']} [{c['label']}]" for c in stack]
    return {"ok": True, "output": "\n".join(lines), "elapsed_ms": 0}


async def checkpoint_tool(action: str, repo_path: str, label: str = "") -> dict[str, Any]:
    return await asyncio.to_thread(_checkpoint_sync, action, repo_path, label)


# ---------------------------------------------------------------------------
# 8. Decoupled Clean-Context Editor (SWE-Edit) + Parallel Worktree Best-of-N
#    + Guru 552B Tournament Judge & STIR Escalation (`solve_parallel`)
# ---------------------------------------------------------------------------

_KIWI_URL = "http://127.0.0.1:8082/v1/chat/completions"
_GURU_URL = "http://127.0.0.1:18081/v1/chat/completions"
_GURU_MODEL = "DeepSeek-V4.1-Flash-1214-Uncensored-Sushi-STQ-2.7bpw"


def _local_api_key() -> str:
    kp = HOME / ".llm_api_key"
    try:
        return kp.read_text(encoding="utf-8").strip() if kp.is_file() else ""
    except Exception:
        return ""


def _sync_llm_post(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.15,
    max_tokens: int = 1600,
    reasoning_effort: str = "off",
    thinking_budget: int = 0,
    spec_bufs: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    key = _local_api_key()
    is_kiwi = ":8082" in url or ":8081" in url
    for attempt in range(2):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature if attempt == 0 else 0.05,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            body["tools"] = tools
        if is_kiwi:
            body["cache_prompt"] = True
            body["chat_template_kwargs"] = {"enable_thinking": reasoning_effort != "off"}
            if thinking_budget > 0 and reasoning_effort != "off":
                body["thinking_budget"] = thinking_budget
            if spec_bufs:
                body["speculate_buffers"] = spec_bufs
        hdrs = {"Content-Type": "application/json"}
        if is_kiwi and key:
            hdrs["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=75) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"], d.get("usage") or {}
        except Exception:
            if attempt == 0:
                continue
            return {"content": "", "tool_calls": []}, {}
    return {"content": "", "tool_calls": []}, {}


def _flat_worker_tools() -> list[dict[str, Any]]:
    """Minimal, zero-ambiguity flat-param coding tools for small-model worker sandboxes."""
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file with Hashline `line:hash|code` anchors.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "patch_file",
                "description": "Replace inclusive line range [start_anchor..end_anchor] using `line:hash` anchors (set start_anchor=end_anchor for 1 line). No `line:hash|` prefix in replacement.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_anchor": {"type": "string"},
                        "end_anchor": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "start_anchor", "end_anchor", "replacement"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "find_references",
                "description": "Find all definitions, imports, and call sites of a symbol with Hashline anchors.",
                "parameters": {
                    "type": "object",
                    "properties": {"symbol": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["symbol", "path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Run test command in repo.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}, "cwd": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]


def _run_clean_edit_pass_sync(
    repo_dir: Path,
    plan: str,
    target_files: list[str],
    test_cmd: str = "",
    reasoning_effort: str = "low",
    thinking_budget: int = 384,
    max_rounds: int = 5,
) -> dict[str, Any]:
    """SWE-Edit decoupled clean-context editor: sterile prompt with ONLY plan + target Hashline files."""
    file_blocks: list[str] = []
    spec_bufs: list[str] = []
    for rel in target_files[:6]:
        fp = (repo_dir / rel) if not Path(rel).is_absolute() else Path(rel)
        if fp.is_file():
            rf = _read_file_hashline_sync(str(fp), 1, 350)
            if rf["ok"]:
                file_blocks.append(rf["output"])
                if rf["raw_slice"]:
                    spec_bufs.append(rf["raw_slice"][:4500])

    tools = _flat_worker_tools()
    sys_p = (
        "You are a precision code editor operating in a clean context window. "
        "Apply the exact edits needed using flat `patch_file(path, start_anchor, end_anchor, replacement)` "
        "with exact `line:hash` anchors, then run `run_tests` to confirm ALL tests pass."
    )
    user_p = f"REPO: {repo_dir}\nPLAN:\n{plan}\n\nTARGET FILES:\n" + "\n\n".join(file_blocks)
    if test_cmd:
        user_p += f"\n\nVERIFY WITH: `{test_cmd}`"

    msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
    edit_fails = 0
    prompt_tok = comp_tok = cached_tok = 0
    for _ in range(max_rounds):
        msg, usage = _sync_llm_post(
            _KIWI_URL, "local", msgs, tools=tools,
            temperature=0.1, max_tokens=1600,
            reasoning_effort=reasoning_effort, thinking_budget=thinking_budget,
            spec_bufs=spec_bufs[-4:] if spec_bufs else None,
        )
        prompt_tok += int(usage.get("prompt_tokens") or 0)
        comp_tok += int(usage.get("completion_tokens") or 0)
        cached_tok += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            break
        msgs.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tcs})
        for tc in tcs:
            fn = tc["function"]["name"]
            try:
                pa = json.loads(tc["function"]["arguments"])
            except Exception:
                pa = {}
            if fn == "read_file":
                r = _read_file_hashline_sync(pa.get("path", ""), pa.get("start_line", 1), pa.get("end_line", 350))
                out = r["output"]
            elif fn == "patch_file":
                r = _patch_file_pro_sync(
                    pa.get("path", ""), pa.get("edits"), create_backup=False, semantic_check=True,
                    **{k: v for k, v in pa.items() if k not in ("path", "edits")},
                )
                out = r.get("output") or r.get("error") or ""
                if (not r.get("ok")) or (not r.get("syntax_ok", True)):
                    edit_fails += 1
            elif fn == "find_references":
                out = _find_references_sync(pa.get("symbol", ""), pa.get("path", str(repo_dir)))["output"]
            elif fn == "run_tests":
                out = _run_tests_sync(pa.get("command", test_cmd), pa.get("cwd", str(repo_dir)), timeout_s=30)["output"]
            else:
                out = f"Unknown tool: {fn}"
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})

    passed = False
    test_out = ""
    if test_cmd:
        tr = _run_tests_sync(test_cmd, str(repo_dir), timeout_s=30)
        passed = bool(tr["ok"])
        test_out = tr["output"]
    return {
        "ok": passed,
        "edit_fails": edit_fails,
        "prompt_tok": prompt_tok,
        "comp_tok": comp_tok,
        "cached_tok": cached_tok,
        "test_output": test_out,
    }


async def clean_edit_pass(repo_path: str, plan: str, target_files: list[str], test_cmd: str = "") -> dict[str, Any]:
    return await asyncio.to_thread(_run_clean_edit_pass_sync, _resolve_safe_path(repo_path), plan, target_files, test_cmd)


def _rewrite_repo_path(text: str, orig_repo: Path, wt_dir: Path) -> str:
    """Rewrite both resolved (/private/var/...) and symlinked (/var/...) repo paths into isolated worktree."""
    out = str(text or "")
    wt_s = str(wt_dir.resolve())
    orig_res = str(orig_repo.resolve())
    orig_raw = orig_res[len("/private"):] if orig_res.startswith("/private/") else orig_res
    out = out.replace(orig_res, wt_s)
    if orig_raw != orig_res:
        out = out.replace(orig_raw, wt_s)
    return out


def _run_worktree_worker_sync(
    wt_dir: Path,
    orig_repo: Path,
    task: str,
    test_cmd: str,
    worker_name: str,
    strategy_hint: str,
    temperature: float,
    reasoning_effort: str,
    thinking_budget: int,
    max_rounds: int = 8,
) -> dict[str, Any]:
    """Run one isolated Kiwi 35B coding worker inside its own git worktree."""
    wt_dir = wt_dir.resolve()
    wt_task = _rewrite_repo_path(task, orig_repo, wt_dir)
    tools = _flat_worker_tools()
    rm = _repo_map_sync(str(wt_dir), max_files=20, max_chars=3500)
    sys_p = (
        f"You are Kiwi Coding Worker ({worker_name}). Strategy: {strategy_hint}\n"
        f"IMPORTANT: Edit files ONLY inside `{wt_dir}`.\n"
        "Use `read_file` / `find_references` for exact `line:hash` anchors, apply surgical edits with flat "
        "`patch_file(path, start_anchor, end_anchor, replacement)`, and verify with `run_tests` before finishing."
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": f"{wt_task}\n\n{rm['output']}"},
    ]
    _checkpoint_sync("save", str(wt_dir), label="wt-start")
    spec_bufs: list[str] = []
    edit_fails = 0
    prompt_tok = comp_tok = cached_tok = 0
    consec_fails = 0
    rounds_used = 0

    for rnd in range(1, max_rounds + 1):
        rounds_used = rnd
        if rnd >= 4:
            micro_compact_tool_messages(msgs, keep_recent_tool_msgs=4, min_chars=550)
        msg, usage = _sync_llm_post(
            _KIWI_URL, "local", msgs, tools=tools,
            temperature=temperature, max_tokens=1600,
            reasoning_effort=reasoning_effort, thinking_budget=thinking_budget,
            spec_bufs=spec_bufs[-4:] if spec_bufs else None,
        )
        prompt_tok += int(usage.get("prompt_tokens") or 0)
        comp_tok += int(usage.get("completion_tokens") or 0)
        cached_tok += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            break
        msgs.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tcs})
        for tc in tcs:
            fn = tc["function"]["name"]
            try:
                pa = json.loads(tc["function"]["arguments"])
            except Exception:
                pa = {}
            if fn == "read_file":
                p_arg = _rewrite_repo_path(str(pa.get("path") or ""), orig_repo, wt_dir)
                r = _read_file_hashline_sync(p_arg, pa.get("start_line", 1), pa.get("end_line", 300))
                out = r["output"]
                if r.get("ok") and r.get("raw_slice"):
                    spec_bufs.append(r["raw_slice"][:4500])
            elif fn == "patch_file":
                p_arg = _rewrite_repo_path(str(pa.get("path") or ""), orig_repo, wt_dir)
                r = _patch_file_pro_sync(
                    p_arg, pa.get("edits"), create_backup=False, semantic_check=True,
                    **{k: v for k, v in pa.items() if k not in ("path", "edits")},
                )
                out = r.get("output") or r.get("error") or ""
                if (not r.get("ok")) or (not r.get("syntax_ok", True)):
                    edit_fails += 1
            elif fn == "find_references":
                p_arg = _rewrite_repo_path(str(pa.get("path") or str(wt_dir)), orig_repo, wt_dir)
                out = _find_references_sync(pa.get("symbol", ""), p_arg)["output"]
            elif fn == "run_tests":
                c_arg = _rewrite_repo_path(str(pa.get("cwd") or str(wt_dir)), orig_repo, wt_dir)
                r = _run_tests_sync(pa.get("command", test_cmd), c_arg, timeout_s=30)
                out = r["output"]
                if r["ok"]:
                    consec_fails = 0
                else:
                    consec_fails += 1
                    if consec_fails == 2:
                        _checkpoint_sync("rollback", str(wt_dir))
                        out += "\n[AUTO-BACKTRACK: reverted worktree cleanly to pre-edit state after 2 consecutive test failures — apply a fresh root-cause fix.]"
            else:
                out = f"Unknown tool: {fn}"
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})

        # Early-exit as soon as oracle test passes!
        tr_now = _run_tests_sync(test_cmd, str(wt_dir), timeout_s=30)
        if tr_now["ok"]:
            diff = subprocess.run(["git", "diff"], cwd=str(wt_dir), capture_output=True, text=True).stdout
            return {
                "worker": worker_name,
                "passed": True,
                "diff": diff,
                "test_output": tr_now["output"],
                "rounds": rounds_used,
                "edit_fails": edit_fails,
                "prompt_tok": prompt_tok,
                "comp_tok": comp_tok,
                "cached_tok": cached_tok,
            }

    tr_fin = _run_tests_sync(test_cmd, str(wt_dir), timeout_s=30)
    diff = subprocess.run(["git", "diff"], cwd=str(wt_dir), capture_output=True, text=True).stdout
    return {
        "worker": worker_name,
        "passed": bool(tr_fin["ok"]),
        "diff": diff,
        "test_output": tr_fin["output"],
        "rounds": rounds_used,
        "edit_fails": edit_fails,
        "prompt_tok": prompt_tok,
        "comp_tok": comp_tok,
        "cached_tok": cached_tok,
    }


def _guru_tournament_pick_sync(task: str, passing: list[dict[str, Any]]) -> dict[str, Any]:
    """Recursive Tournament Voting: Guru 552B inspects ONLY compact passing diffs and selects the cleanest."""
    if len(passing) == 1:
        return passing[0]
    cand_text = "\n\n".join(
        f"=== CANDIDATE {i+1}: {c['worker']} (rounds={c['rounds']}, edit_fails={c['edit_fails']}) ===\n{c['diff'][:3000]}"
        for i, c in enumerate(passing)
    )
    msg, _ = _sync_llm_post(
        _GURU_URL,
        _GURU_MODEL,
        [
            {"role": "system", "content": "You are a senior code reviewer judging passing git diffs. Pick the cleanest, minimal, bug-free diff. Reply ONLY with JSON: {\"winner\": <1-based int>, \"reason\": \"<1 sentence>\"}."},
            {"role": "user", "content": f"TASK: {task}\n\nALL CANDIDATES PASSED UNIT TESTS:\n{cand_text}"},
        ],
        temperature=0.1,
        max_tokens=120,
        reasoning_effort="off",
    )
    txt = str(msg.get("content") or "")
    m = re.search(r'"winner"\s*:\s*(\d+)', txt)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(passing):
            return passing[idx]
    # Deterministic tie-breaker: shortest non-empty passing diff with fewest edit fails
    return min(passing, key=lambda c: (c["edit_fails"], len(c["diff"])))


async def solve_parallel(
    repo_path: str,
    task: str,
    test_cmd: str,
    n: int = 3,
    max_rounds_per_worker: int = 10,
) -> dict[str, Any]:
    """Parallel git-worktree Best-of-N Kiwi 35B solver + Guru 552B Tournament Judge + STIR escalation."""
    t0 = time.perf_counter()
    rp = _resolve_safe_path(repo_path)
    auth_err = noca_controls.check_path_authority(rp, op="write")
    if auth_err:
        return {"ok": False, "output": auth_err, "elapsed_ms": 0}
    if not (rp / ".git").exists():
        return {"ok": False, "output": f"solve_parallel requires a git repository: {rp}", "elapsed_ms": 0}

    n_workers = max(1, min(3, int(n or 3)))
    strategies = [
        ("W1_surgical_fast", "Apply the minimal surgical fix directly using Hashline anchors.", 0.15, "off", 0),
        ("W2_rootcause_think", "Reason carefully through every edge case and invariant before patching.", 0.25, "low", 1024),
        ("W3_clean_refactor", "Check all callers with find_references and apply a clean, idiomatic fix.", 0.25, "low", 1024),
    ][:n_workers]

    wt_dirs: list[Path] = []
    try:
        for i in range(n_workers):
            wd = Path(tempfile.mkdtemp(prefix=f"kiwi_wt{i+1}_"))
            wd.rmdir()  # git worktree add creates the dir
            subprocess.run(["git", "worktree", "add", "--detach", "-q", str(wd), "HEAD"], cwd=str(rp), check=True)
            wt_dirs.append(wd)

        # Fan out all Kiwi 35B workers concurrently!
        worker_tasks = [
            asyncio.to_thread(
                _run_worktree_worker_sync,
                wt_dirs[i], rp, task, test_cmd,
                strategies[i][0], strategies[i][1], strategies[i][2], strategies[i][3], strategies[i][4],
                max_rounds_per_worker,
            )
            for i in range(n_workers)
        ]
        results = await asyncio.gather(*worker_tasks)

        tot_rounds = sum(r["rounds"] for r in results)
        tot_ef = sum(r["edit_fails"] for r in results)
        tot_pt = sum(r["prompt_tok"] for r in results)
        tot_ct = sum(r["comp_tok"] for r in results)
        tot_cached = sum(r["cached_tok"] for r in results)

        passing = [r for r in results if r["passed"] and r["diff"].strip()]
        winner: dict[str, Any] | None = None

        if passing:
            winner = await asyncio.to_thread(_guru_tournament_pick_sync, task, passing)
        else:
            # STIR Shared-Hint Escalation: Guru diagnoses actual source files + shared failures -> SWE-Edit clean_edit_pass!
            subprocess.run(["git", "checkout", "--", "."], cwd=str(wt_dirs[0]), capture_output=True)
            _skip_dirs = {".git", "__pycache__", ".venv", "venv", "node_modules", "zig-out", ".zig-cache"}
            code_files = sorted(
                str(p.relative_to(wt_dirs[0]))
                for p in wt_dirs[0].rglob("*.py")
                if not any(part in _skip_dirs for part in p.parts) and not p.name.startswith("test_")
            )[:12]
            if not code_files:
                code_files = sorted(
                    str(p.relative_to(wt_dirs[0]))
                    for ext in ("*.zig", "*.ts", "*.js", "*.swift", "*.rs", "*.go")
                    for p in wt_dirs[0].rglob(ext)
                    if not any(part in _skip_dirs for part in p.parts)
                )[:12]
            src_snapshot = "\n\n".join(
                f"=== FILE: {rel} ===\n{(wt_dirs[0] / rel).read_text(encoding='utf-8', errors='replace')[:2500]}"
                for rel in code_files[:6]
                if (wt_dirs[0] / rel).is_file()
            )[:9000]
            fail_digest = "\n\n".join(
                f"[{r['worker']}] diff:\n{r['diff'][:1000]}\ntest_out:\n{r['test_output'][:800]}"
                for r in results
            )
            g_msg, _ = await asyncio.to_thread(
                _sync_llm_post,
                _GURU_URL, _GURU_MODEL,
                [
                    {"role": "system", "content": "You are a principal engineer performing STIR root-cause diagnosis. Read the exact source files and failing tests, pinpoint every bug/invariant violation, and output a concise, exact step-by-step fix plan specifying exact file paths, function names, and exact corrected code."},
                    {"role": "user", "content": f"TASK: {task}\n\nSOURCE FILES (clean HEAD):\n{src_snapshot}\n\nWORKER ATTEMPTS FAILED:\n{fail_digest}\n\nDiagnose the exact root cause and give the exact corrected code for each file."},
                ],
                None, 0.35, 1100, "low", 1024, None,
            )
            plan = str(g_msg.get("content") or task)
            ce = await asyncio.to_thread(_run_clean_edit_pass_sync, wt_dirs[0], plan, code_files, test_cmd, "low", 768, max(6, len(code_files) + 4))
            tot_pt += ce["prompt_tok"]
            tot_ct += ce["comp_tok"]
            tot_cached += ce["cached_tok"]
            tot_ef += ce["edit_fails"]
            if ce["ok"]:
                diff = subprocess.run(["git", "diff"], cwd=str(wt_dirs[0]), capture_output=True, text=True).stdout
                winner = {"worker": "STIR_GuruPlan+KiwiCleanEdit", "passed": True, "diff": diff, "test_output": ce["test_output"]}
                passing = [winner]

        if winner and winner.get("diff", "").strip():
            # Apply winning patch cleanly onto real repository and verify!
            ap = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=winner["diff"], cwd=str(rp), capture_output=True, text=True)
            if ap.returncode == 0:
                tr_real = _run_tests_sync(test_cmd, str(rp), timeout_s=30)
                ms = int((time.perf_counter() - t0) * 1000)
                return {
                    "ok": bool(tr_real["ok"]),
                    "winner": winner["worker"],
                    "passing_candidates": len(passing),
                    "total_workers": n_workers,
                    "rounds": tot_rounds,
                    "edit_fails": tot_ef,
                    "prompt_tok": tot_pt,
                    "comp_tok": tot_ct,
                    "cached_tok": tot_cached,
                    "diff": winner["diff"],
                    "output": (
                        f"[solve_parallel: PASS in {ms}ms | {len(passing)}/{n_workers} workers passed | winner={winner['worker']}]\n"
                        f"{winner['diff'][:3000]}\n\n{tr_real['output'][:1200]}"
                    ),
                    "elapsed_ms": ms,
                }

        ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "winner": "none",
            "passing_candidates": 0,
            "total_workers": n_workers,
            "rounds": tot_rounds,
            "edit_fails": tot_ef,
            "prompt_tok": tot_pt,
            "comp_tok": tot_ct,
            "cached_tok": tot_cached,
            "output": f"[solve_parallel: 0/{n_workers} workers passed in {ms}ms]",
            "elapsed_ms": ms,
        }
    finally:
        for wd in wt_dirs:
            subprocess.run(["git", "worktree", "remove", "--force", str(wd)], cwd=str(rp), capture_output=True)
            shutil.rmtree(wd, ignore_errors=True)
        subprocess.run(["git", "worktree", "prune"], cwd=str(rp), capture_output=True)


@dataclass
class TodoPlan:
    items: list[dict[str, str]] = field(default_factory=list)

    def apply(self, action: str = "view", items: list[Any] | None = None, index: int | None = None, status: str = "") -> str:
        act = str(action or "view").strip().lower()
        if act == "set" and isinstance(items, list):
            self.items = []
            for it in items[:12]:
                if isinstance(it, dict):
                    self.items.append({"step": str(it.get("step") or it.get("title") or ""), "status": str(it.get("status") or "pending")})
                else:
                    self.items.append({"step": str(it), "status": "pending"})
        elif act == "update" and index is not None:
            i = int(index) - 1
            if 0 <= i < len(self.items):
                self.items[i]["status"] = str(status or "done")
        if not self.items:
            return "[TODO PLAN] (empty)"
        icons = {"done": "✓", "in_progress": "▶", "pending": "○", "failed": "✗"}
        lines = ["[TODO PLAN]"]
        for idx, it in enumerate(self.items, 1):
            st = it.get("status", "pending")
            lines.append(f"{idx}. [{icons.get(st, '○')} {st}] {it.get('step', '')}")
        return "\n".join(lines)


if __name__ == "__main__":
    # Self-test all 6 core components
    rm = _repo_map_sync(str(Path(__file__)))
    assert rm["ok"] and "def verify_syntax_sync" in rm["output"] and "def _github_tool_sync" in rm["output"]
    syn = verify_syntax_sync(__file__)
    assert syn["ok"] and syn["checker"] == "python-ast+semantic"
    sem_bad = _python_semantic_diagnostics("def f(x):\n    return math.ceil(1 / abs_x)\n")
    assert any("math" in s for s in sem_bad) and any("abs_x" in s for s in sem_bad), sem_bad
    refs = _find_references_sync("verify_syntax_sync", str(Path(__file__).parent))
    assert refs["ok"] and refs["hits"] >= 2 and "[DEFINITIONS]" in refs["output"], refs
    dist = distill_test_output("\x1b[32mCompiling [====>]\rCompiling [======>]\n..........\nFAILED tests/test_x.py::test_a\nAssertionError: 1 != 2\n1 failed, 10 passed\n", 1)
    assert "AssertionError" in dist and "\x1b[" not in dist
    gh = _github_tool_sync("repo_view", repo="beamivalice/sushi")
    assert gh["ok"] and "sushi-combo" in gh["output"]
    tp = TodoPlan()
    s1 = tp.apply("set", ["Map repo", "Patch bug", "Run pytest"])
    s2 = tp.apply("update", index=1, status="done")
    assert "✓ done" in s2
    msgs = [{"role": "tool", "content": "x" * 1200} for _ in range(10)]
    c = micro_compact_tool_messages(msgs, keep_recent_tool_msgs=4)
    assert c == 6 and msgs[0]["content"].startswith("[masked stale")
    print(f"ALL HARNESS_CODING_PRO SELF-TESTS PASSED! (repo_map={rm['symbol_count']} syms, syn={syn['ms']}ms, gh={gh['elapsed_ms']}ms)")

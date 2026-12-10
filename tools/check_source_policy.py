#!/usr/bin/env python3
"""Enforce cross-repository Rust, Kotlin, and documentation source hygiene policies."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

UNSAFE_ALLOWED_CRATES = frozenset({"lmk-kernels", "lmk-model", "lmk-ime"})

POLICY_EXEMPT_FILES = frozenset(
    {
        pathlib.Path("tools/check_source_policy.py"),
        pathlib.Path("tools/test_check_source_policy.py"),
    }
)


def repo_files(root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
    )
    paths: list[pathlib.Path] = []
    for raw in out.split(b"\x00"):
        if not raw:
            continue
        p = root / raw.decode("utf-8")
        if p.is_file():
            paths.append(p)
    return sorted(paths)


def read_text_or_none(path: pathlib.Path) -> str | None:
    raw = path.read_bytes()
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def strip_rust_comments_and_strings(lines: list[str]) -> list[str]:
    """Return lines with string/char literals and comments blanked to spaces, preserving line indices."""
    out: list[str] = []
    block_comment = 0
    in_string = False
    raw_hashes: int | None = None
    for line in lines:
        chars = list(line)
        n = len(chars)
        i = 0
        while i < n:
            ch = chars[i]
            nxt = chars[i + 1] if i + 1 < n else ""
            if block_comment > 0:
                chars[i] = " "
                if ch == "/" and nxt == "*":
                    chars[i + 1] = " "
                    block_comment += 1
                    i += 2
                    continue
                if ch == "*" and nxt == "/":
                    chars[i + 1] = " "
                    block_comment -= 1
                    i += 2
                    continue
                i += 1
                continue
            if raw_hashes is not None:
                chars[i] = " "
                if ch == '"':
                    end = i + 1
                    while end < n and chars[end] == "#":
                        end += 1
                    if end - (i + 1) >= raw_hashes:
                        for k in range(i + 1, i + 1 + raw_hashes):
                            chars[k] = " "
                        i = i + 1 + raw_hashes
                        raw_hashes = None
                        continue
                i += 1
                continue
            if in_string:
                chars[i] = " "
                if ch == "\\" and i + 1 < n:
                    chars[i + 1] = " "
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == "/" and nxt == "/":
                for k in range(i, n):
                    chars[k] = " "
                break
            if ch == "/" and nxt == "*":
                chars[i] = " "
                chars[i + 1] = " "
                block_comment += 1
                i += 2
                continue
            if ch == "r" or (ch == "b" and nxt == "r"):
                start = i + 1 if ch == "r" else i + 2
                j = start
                while j < n and chars[j] == "#":
                    j += 1
                if j < n and chars[j] == '"':
                    for k in range(i, j + 1):
                        chars[k] = " "
                    raw_hashes = j - start
                    i = j + 1
                    continue
            if ch == "b" and nxt == '"':
                chars[i] = " "
                chars[i + 1] = " "
                in_string = True
                i += 2
                continue
            if ch == '"':
                chars[i] = " "
                in_string = True
                i += 1
                continue
            if ch == "'" and i + 2 < n:
                # Skip char literals like '{' or '}' without mistaking lifetimes ('a).
                if chars[i + 1] == "\\":
                    end = line.find("'", i + 2)
                    if end != -1 and end - i <= 10:
                        for k in range(i, end + 1):
                            chars[k] = " "
                        i = end + 1
                        continue
                elif chars[i + 2] == "'":
                    for k in range(i, i + 3):
                        chars[k] = " "
                    i += 3
                    continue
            i += 1
        out.append("".join(chars))
    return out


def test_only_line_indices(lines: list[str], code_lines: list[str]) -> set[int]:
    """Identify line indices gated by #[cfg(test)] or #[cfg(all(test, ...))] on their decorated item."""
    test_lines: set[int] = set()
    i = 0
    n = len(lines)
    while i < n:
        stripped = code_lines[i].strip()
        if re.search(r"#\[\s*cfg\s*\(\s*(?:test|all\s*\([^)]*\btest\b[^)]*\))\s*\)\s*\]", stripped):
            start = i
            j = i + 1
            # Advance across sibling attributes/doc comments to the decorated item.
            attr_depth = 0
            while j < n:
                c_s = code_lines[j].strip()
                raw_s = lines[j].strip()
                if attr_depth > 0:
                    attr_depth += c_s.count("[") - c_s.count("]")
                    j += 1
                    continue
                if c_s.startswith("#["):
                    attr_depth = c_s.count("[") - c_s.count("]")
                    j += 1
                    continue
                if c_s == "" and (raw_s == "" or raw_s.startswith("//")):
                    j += 1
                    continue
                break
            # Consume until item finishes ({ ... } block or semicolon if no brace opens).
            brace_depth = 0
            saw_brace = False
            while j < n:
                c_s = code_lines[j]
                opens = c_s.count("{")
                closes = c_s.count("}")
                if opens > 0:
                    saw_brace = True
                brace_depth += opens - closes
                if saw_brace and brace_depth <= 0:
                    j += 1
                    break
                if not saw_brace and ";" in c_s:
                    j += 1
                    break
                j += 1
            test_lines.update(range(start, j))
            i = j
            continue
        i += 1
    return test_lines


def check_rust_attributes(rel: pathlib.Path, code_lines: list[str], issues: list[str]) -> None:
    attr_depth = 0
    attr_start = 0
    attr_buf: list[str] = []
    for idx, c_line in enumerate(code_lines, 1):
        s = c_line.strip()
        if attr_depth == 0:
            m = re.search(r"#!?\s*\[", s)
            if not m:
                continue
            attr_start = idx
            tail = s[m.start() :]
            attr_depth = tail.count("[") - tail.count("]")
            attr_buf = [tail]
        else:
            attr_depth += s.count("[") - s.count("]")
            attr_buf.append(s)
        if attr_depth <= 0:
            attr_depth = 0
            joined = " ".join(attr_buf)
            if re.search(r"\ballow\s*\(", joined):
                issues.append(
                    f"{rel}:{attr_start}: [rust-allow] `#[allow]` is forbidden; refactor or use `#[expect(..., reason = ...)]`"
                )
            if re.search(r"cfg\s*\(\s*any\s*\((?=[^)]*\btest\b)(?=[^)]*\bfeature\b)", joined):
                issues.append(
                    f"{rel}:{attr_start}: [rust-cfg-testing] `cfg(any(test, feature = ...))` is forbidden; use `#[cfg(feature = \"testing\")]`"
                )


def _is_block_doc_start(raw_stripped: str) -> bool:
    return raw_stripped.startswith("/**") and not raw_stripped.startswith("/***") and raw_stripped != "/**/"


def _is_outer_doc_attr(code_stripped: str) -> bool:
    return bool(re.match(r"^#\s*\[\s*doc\b", code_stripped))


def _update_stack(stack: list[str], c_line: str) -> None:
    opens = c_line.count("{")
    closes = c_line.count("}")
    if opens > closes:
        if re.match(r"^pub(?:\s|$)", c_line):
            if re.search(r"\benum\b", c_line):
                stack.append("pub_enum")
            elif re.search(r"\bstruct\b", c_line):
                stack.append("pub_struct")
            elif re.search(r"\btrait\b", c_line):
                stack.append("pub_trait")
            else:
                stack.append("other")
        elif stack and stack[-1] == "pub_enum":
            stack.append("variant")
        else:
            stack.append("other")
        for _ in range(opens - closes - 1):
            stack.append("other")
    elif closes > opens:
        for _ in range(closes - opens):
            if stack:
                stack.pop()


def check_private_doc_comments(
    rel: pathlib.Path,
    lines: list[str],
    code_lines: list[str],
    test_lines: set[int],
    issues: list[str],
) -> None:
    stack: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        c_line = code_lines[i].strip()
        stripped = lines[i].strip()
        is_line_doc = stripped.startswith("///")
        is_block_doc = c_line == "" and _is_block_doc_start(stripped)
        is_doc_attr = _is_outer_doc_attr(c_line)
        if i not in test_lines and (is_line_doc or is_block_doc or is_doc_attr):
            doc_start = i
            j = i
            attr_depth = 0
            in_block_doc = False
            while j < n:
                c_j = code_lines[j].strip()
                raw_j = lines[j].lstrip()
                if in_block_doc:
                    if "*/" in raw_j:
                        in_block_doc = False
                    j += 1
                    continue
                if attr_depth > 0:
                    attr_depth += c_j.count("[") - c_j.count("]")
                    j += 1
                    continue
                if c_j == "" and _is_block_doc_start(raw_j):
                    if "*/" not in raw_j[3:]:
                        in_block_doc = True
                    j += 1
                    continue
                if c_j.startswith("#["):
                    attr_depth = c_j.count("[") - c_j.count("]")
                    j += 1
                    continue
                if raw_j.startswith("///") or raw_j == "":
                    j += 1
                    continue
                break
            if j < n and j not in test_lines:
                nxt_code = code_lines[j].strip()
                top = stack[-1] if stack else None
                in_pub_enum = top == "pub_enum"
                in_enum_variant = len(stack) >= 2 and stack[-2] == "pub_enum" and top == "variant"
                in_pub_trait = top == "pub_trait"
                is_pub_api = bool(re.match(r"^pub(?:\s|$)", nxt_code))
                is_pub_macro = any("#[macro_export]" in code_lines[k] for k in range(doc_start, j))
                if not is_pub_api and not in_pub_enum and not in_enum_variant and not in_pub_trait and not is_pub_macro:
                    issues.append(
                        f"{rel}:{doc_start + 1}: [rust-doc] doc comment/attribute on non-public item: {lines[j].strip()[:72]}"
                    )
            while i < j:
                _update_stack(stack, code_lines[i].strip())
                i += 1
            continue

        _update_stack(stack, c_line)
        i += 1


def has_preceding_safety_comment(lines: list[str], code_lines: list[str], idx: int) -> bool:
    """Check whether contiguous comments/attributes directly preceding `idx` contain `SAFETY:`."""
    k = idx - 1
    while k >= 0:
        raw = lines[k].strip()
        code = code_lines[k].strip()
        if "SAFETY:" in raw:
            return True
        if raw == "" or code == "" or code.startswith("#["):
            k -= 1
            continue
        break
    return False


def check_text_hygiene(rel: pathlib.Path, lines: list[str], issues: list[str]) -> None:
    if rel in POLICY_EXEMPT_FILES:
        return
    for i, line in enumerate(lines, 1):
        if "/home/" in line:
            issues.append(f"{rel}:{i}: [hardcoded-home] contains `/home/` path")
        if "/Users/" in line:
            issues.append(f"{rel}:{i}: [hardcoded-home] contains `/Users/` path")


def check_rust_file(rel: pathlib.Path, lines: list[str], issues: list[str]) -> None:
    if len(rel.parts) < 3 or rel.parts[0] != "core" or rel.parts[1] not in {"crates", "tools"} or rel.suffix != ".rs":
        return
    code_lines = strip_rust_comments_and_strings(lines)
    check_rust_attributes(rel, code_lines, issues)
    test_lines = test_only_line_indices(lines, code_lines)
    in_src = "src" in rel.parts
    crate_name = rel.parts[2]
    allow_unsafe = rel.parts[1] == "crates" and crate_name in UNSAFE_ALLOWED_CRATES

    for idx, (raw_line, c_line) in enumerate(zip(lines, code_lines)):
        i = idx + 1
        c_stripped = c_line.strip()
        if re.search(r"\bunsafe\s*(?:\{|impl\b|extern\b)", c_stripped):
            if "SAFETY:" not in raw_line and not has_preceding_safety_comment(lines, code_lines, idx):
                issues.append(f"{rel}:{i}: [rust-safety] `unsafe` construct missing `// SAFETY:` comment")
        if in_src and not allow_unsafe and re.search(r"\bunsafe\b", c_stripped):
            issues.append(
                f"{rel}:{i}: [rust-unsafe-crate] `unsafe` is forbidden in `{crate_name}`"
            )
        if not in_src or idx in test_lines:
            continue
        if ".unwrap()" in c_line:
            issues.append(
                f"{rel}:{i}: [rust-unwrap] non-test `.unwrap()` is forbidden outside `#[cfg(test)]`"
            )
        if re.match(r"^pub(?:\s*\([^)]*\))?\s+use\s+.*::\*\s*;", c_stripped):
            issues.append(
                f"{rel}:{i}: [rust-glob-export] public glob re-export `pub use ...::*;` is forbidden"
            )

    if in_src:
        check_private_doc_comments(rel, lines, code_lines, test_lines, issues)


def _kotlin_code_before_line_comment(line: str) -> str:
    in_string = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_string:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "/" and idx + 1 < len(line) and line[idx + 1] == "/":
            return line[:idx]
    return line


def check_kotlin_file(rel: pathlib.Path, lines: list[str], issues: list[str]) -> None:
    if rel.parts[:3] != ("android", "app", "src") or rel.suffix != ".kt":
        return
    for i, line in enumerate(lines, 1):
        if "!!" in line:
            issues.append(f"{rel}:{i}: [kotlin-bang] non-null assertion `!!` is forbidden")
    if rel.parts[:4] == ("android", "app", "src", "main"):
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith(("//", "/*", "*")):
                continue
            code = _kotlin_code_before_line_comment(line)
            if re.search(r"@(?:file:)?Suppress(?:Lint)?\s*\(", code):
                prev = lines[i - 2].strip() if i >= 2 else ""
                if not prev.startswith("//"):
                    issues.append(
                        f"{rel}:{i}: [kotlin-suppress] `@Suppress`/`@SuppressLint`/`@file:Suppress` requires a `//` explanation above it"
                    )


def check_repo(root: pathlib.Path = ROOT) -> tuple[int, list[str]]:
    issues: list[str] = []
    files = repo_files(root)

    for path in files:
        rel = path.relative_to(root)
        text = read_text_or_none(path)
        if text is None:
            continue
        lines = text.splitlines()
        check_text_hygiene(rel, lines, issues)
        check_rust_file(rel, lines, issues)
        check_kotlin_file(rel, lines, issues)

    for crate_dir in sorted((root / "core" / "crates").iterdir()):
        if not crate_dir.is_dir():
            continue
        readme = crate_dir / "README.md"
        lib_rs = crate_dir / "src" / "lib.rs"
        if not readme.is_file():
            issues.append(f"{crate_dir.relative_to(root)}: [crate-readme] missing README.md")
        if lib_rs.is_file() and '#![doc = include_str!("../README.md")]' not in lib_rs.read_text():
            issues.append(
                f"{lib_rs.relative_to(root)}: [crate-doc] missing `#![doc = include_str!(\"../README.md\")]`"
            )

    return len(files), issues


def main() -> int:
    inspected, issues = check_repo(ROOT)
    if issues:
        for item in issues:
            print(item, file=sys.stderr)
        print(f"Policy check failed: {len(issues)} violation(s)", file=sys.stderr)
        return 1

    print(f"Policy check passed ({inspected} files inspected, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

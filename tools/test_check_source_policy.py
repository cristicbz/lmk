#!/usr/bin/env python3
"""Unit tests for tools/check_source_policy.py."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_source_policy as policy


class SourcePolicyTests(unittest.TestCase):
    def test_text_hygiene_catches_hardcoded_home_paths(self) -> None:
        issues: list[str] = []
        policy.check_text_hygiene(
            pathlib.Path("core/crates/lmk-core/src/lib.rs"),
            [
                "// fixture path /Users/me or /home/alice/x",
                "// portable path build/corpora/en.txt",
            ],
            issues,
        )
        self.assertEqual(len(issues), 2, issues)
        self.assertTrue(all("[hardcoded-home]" in c for c in issues))

    def test_rust_allow_and_cfg_any_test_feature_rejected(self) -> None:
        issues: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-core/src/lib.rs"),
            [
                "#[allow(clippy::all)]",
                "#[cfg(any(test, feature = \"testing\"))]",
                "pub fn helper() {}",
                "#[cfg(any(feature = \"testing\", test))]",
                "pub fn helper2() {}",
            ],
            issues,
        )
        self.assertTrue(any("[rust-allow]" in m for m in issues), issues)
        self.assertEqual(sum(1 for m in issues if "[rust-cfg-testing]" in m), 2, issues)

    def test_rust_cfg_all_test_exempts_unwrap_and_test_docs(self) -> None:
        issues: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-ime/src/worker/mod.rs"),
            [
                "pub fn prod() -> usize { 1 }",
                "#[cfg(all(test, unix))]",
                "mod unix_tests {",
                "    /// OK inside test module",
                "    fn helper() { let _ = Some(1).unwrap(); }",
                "}",
            ],
            issues,
        )
        self.assertEqual(issues, [])

    def test_rust_non_test_unwrap_and_glob_export_rejected(self) -> None:
        issues: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-search/src/qwen3.rs"),
            [
                "pub use sub::*;",
                "pub fn bad() { let _ = Some(1).unwrap(); }",
            ],
            issues,
        )
        self.assertEqual(len(issues), 2, issues)
        self.assertIn("[rust-glob-export]", issues[0])
        self.assertIn("[rust-unwrap]", issues[1])

    def test_rust_private_doc_forms_and_public_allowed_docs(self) -> None:
        issues: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-core/src/lib.rs"),
            [
                "#![doc = include_str!(\"../README.md\")]",
                "/// Allowed public struct doc.",
                "pub enum Mode {",
                "    /// Allowed variant doc.",
                "    Fast,",
                "}",
                "/// Forbidden private line doc.",
                "fn priv_one() {}",
                "/** Forbidden private block doc. */",
                "fn priv_two() {}",
                "#[doc = \"Forbidden private attr\"]",
                "struct PrivThree;",
            ],
            issues,
        )
        self.assertEqual(len(issues), 3, issues)
        self.assertTrue(all("[rust-doc]" in m for m in issues))

    def test_rust_unsafe_confinement_and_safety_comment(self) -> None:
        disallowed: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-search/src/lib.rs"),
            [
                "pub fn f() {",
                "    // SAFETY: test comment",
                "    unsafe { }",
                "}",
            ],
            disallowed,
        )
        self.assertEqual(len(disallowed), 1)
        self.assertIn("[rust-unsafe-crate]", disallowed[0])

        missing_safety: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/crates/lmk-ime/tests/unsafely.rs"),
            [
                "fn bad() {",
                "    unsafe { }",
                "}",
            ],
            missing_safety,
        )
        self.assertEqual(len(missing_safety), 1)
        self.assertIn("[rust-safety]", missing_safety[0])

    def test_kotlin_suppress_file_inline_and_bang(self) -> None:
        issues: list[str] = []
        policy.check_kotlin_file(
            pathlib.Path("android/app/src/main/java/dev/lmk/ime/Demo.kt"),
            [
                "@file:Suppress(\"DEPRECATION\")",
                "package dev.lmk.ime",
                "// Explaining why API 33 requires this suppression.",
                "@Suppress(\"DEPRECATION\")",
                "fun ok() {}",
                "fun inlineBad() { @Suppress(\"UNCHECKED_CAST\") val x = 1 }",
                "fun bangBad(s: String?) = s!!",
            ],
            issues,
        )
        self.assertEqual(len(issues), 3, issues)
        self.assertIn("[kotlin-bang]", issues[0])
        self.assertIn("[kotlin-suppress]", issues[1])
        self.assertIn("[kotlin-suppress]", issues[2])

    def test_rust_tools_checked_and_core_tools_path_allowed_in_docs(self) -> None:
        tool_issues: list[str] = []
        policy.check_rust_file(
            pathlib.Path("core/tools/uniffi-bindgen/src/main.rs"),
            [
                "fn helper(opt: Option<i32>) -> i32 {",
                "    unsafe { }",
                "    opt.unwrap()",
                "}",
            ],
            tool_issues,
        )
        self.assertEqual(len(tool_issues), 3, tool_issues)
        self.assertTrue(any("[rust-safety]" in m for m in tool_issues))
        self.assertTrue(any("[rust-unsafe-crate]" in m for m in tool_issues))
        self.assertTrue(any("[rust-unwrap]" in m for m in tool_issues))

        doc_issues: list[str] = []
        policy.check_text_hygiene(
            pathlib.Path("core/README.md"),
            ["Bindings helper lives in `core/tools/uniffi-bindgen`."],
            doc_issues,
        )
        self.assertEqual(doc_issues, [])


if __name__ == "__main__":
    unittest.main()

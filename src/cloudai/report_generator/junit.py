# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from cloudai.core import (
    SENSITIVE_KEY_RE,
    SENSITIVE_KEYWORDS,
    ExecutionResult,
    ExecutionResults,
    ExecutionStatus,
)
from cloudai.models.scenario import JUnitReportConfig
from cloudai.util.atomic_write import atomic_write_bytes

SECRET_SUBSTITUTIONS = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer)\s+[^\s]+"), r"\1 ***"),
    (
        re.compile(
            rf"""(?i)([A-Za-z0-9_.-]*(?:{SENSITIVE_KEYWORDS})[A-Za-z0-9_.-]*)"""
            r"""(\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;]+)"""
        ),
        r"\1\2***",
    ),
)
INVALID_XML_RE = re.compile(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
TRUNCATION_CASE_NAME = 'case="cloudai.report-truncated"'


class TextSanitizer:
    """Bounds, redacts and XML-escapes report text under one report's limits."""

    def __init__(self, config: JUnitReportConfig) -> None:
        self.redact_secrets = config.redact_secrets
        self.short_limit = config.max_text_chars

    def sanitize(self, text: str, limit: int) -> str:
        # Truncate before scanning: the regexes are linear in input length and the tail is discarded anyway.
        text = text[:limit]
        if self.redact_secrets and SENSITIVE_KEY_RE.search(text):
            for pattern, replacement in SECRET_SUBSTITUTIONS:
                text = pattern.sub(replacement, text)
        return INVALID_XML_RE.sub("", text)[:limit]

    def short(self, text: str) -> str:
        """Sanitize a name, path or message under the non-traceback limit."""
        return self.sanitize(text, self.short_limit)


def default_classname(system_name: str, scenario_name: str) -> str:
    """Create a stable default JUnit classname."""

    def component(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"

    return f"cloudai.{component(system_name)}.{component(scenario_name)}"


def result_type(result: ExecutionResult) -> str:
    if result.error_type:
        return result.error_type
    return {
        ExecutionStatus.FAILED: "cloudai.failure",
        ExecutionStatus.ERROR: "cloudai.error",
        ExecutionStatus.TIMED_OUT: "cloudai.timeout",
        ExecutionStatus.CANCELLED: "cloudai.cancelled",
        ExecutionStatus.SETUP_FAILED: "cloudai.setup",
        ExecutionStatus.CLEANUP_FAILED: "cloudai.cleanup",
        ExecutionStatus.PENDING: "cloudai.incomplete",
        ExecutionStatus.RUNNING: "cloudai.incomplete",
        ExecutionStatus.SKIPPED: "cloudai.skip",
        ExecutionStatus.PASSED: "",
    }[result.status]


def artifact_path(result: ExecutionResult, results_root: Path) -> str:
    path = Path(result.output_path)
    try:
        return path.relative_to(results_root).as_posix()
    except ValueError:
        return path.as_posix()


@lru_cache(maxsize=4096)
def available_streams(output_path: str) -> tuple[str, ...]:
    """Report only the standard streams that exist; cached because a report is rendered repeatedly."""
    return tuple(stream for stream in ("stdout.txt", "stderr.txt") if (Path(output_path) / stream).is_file())


def case_message(result: ExecutionResult, artifacts: str, text: TextSanitizer) -> str:
    parts = [f"Artifacts: {artifacts}"]
    for stream in available_streams(result.output_path):
        parts.append(f"{stream.removesuffix('.txt').capitalize()}: {artifacts}/{stream}")
    if result.job_id:
        parts.append(f"Job ID: {result.job_id}")
    if result.backend_state:
        parts.append(f"Backend state: {result.backend_state}")
    if result.backend_exit_code:
        parts.append(f"Exit code: {result.backend_exit_code}")
    if result.message:
        parts.append(result.message)
    return text.short("\n".join(parts))


def unique_case_name(case_name: str, taken: set[str]) -> str:
    """Disambiguate a case name that collided with an earlier one, usually after truncation."""
    if case_name not in taken:
        return case_name
    suffix = 2
    while f"{case_name} #{suffix}" in taken:
        suffix += 1
    logging.warning("Duplicate JUnit case name %r, reporting the later one as '#%d'", case_name, suffix)
    return f"{case_name} #{suffix}"


def outcome_tag(status: ExecutionStatus) -> str:
    if status == ExecutionStatus.SKIPPED:
        return "skipped"
    return "failure" if status == ExecutionStatus.FAILED else "error"


def render_junit_payload(
    document: ExecutionResults,
    results_root: Path,
    config: JUnitReportConfig,
    results: list[ExecutionResult],
    include_traceback: bool = True,
) -> bytes:
    """Map structured execution results to deterministic xUnit2-compatible XML."""
    text = TextSanitizer(config)
    classname = text.short(config.classname or default_classname(document.system_name, document.scenario_name))
    results_root = results_root.absolute()
    ordered_results = sorted(results, key=lambda result: result.case_name)

    suite = ET.Element("testsuite", {"name": classname})
    properties = ET.SubElement(suite, "properties")
    for name, value in (
        ("cloudai.schema_version", str(document.schema_version)),
        ("cloudai.system", text.short(document.system_name)),
        ("cloudai.scenario", text.short(document.scenario_name)),
    ):
        ET.SubElement(properties, "property", {"name": name, "value": value})

    counts: dict[str, int] = {"errors": 0, "failures": 0, "skipped": 0}
    case_names: set[str] = set()
    for result in ordered_results:
        case_name = unique_case_name(text.short(result.case_name), case_names)
        case_names.add(case_name)
        artifacts = text.short(artifact_path(result, results_root))
        case = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": classname,
                "file": artifacts,
                "name": case_name,
                "time": f"{result.duration_seconds:.3f}",
            },
        )
        if result.status == ExecutionStatus.PASSED:
            continue

        tag = outcome_tag(result.status)
        counts[{"failure": "failures", "skipped": "skipped"}.get(tag, "errors")] += 1
        message = case_message(result, artifacts, text)
        outcome = ET.SubElement(case, tag, {"message": message, "type": text.short(result_type(result))})
        if tag != "skipped" and include_traceback:
            outcome.text = text.sanitize(result.traceback or message, config.max_traceback_chars)

    totals = {
        "errors": str(counts["errors"]),
        "failures": str(counts["failures"]),
        "skipped": str(counts["skipped"]),
        "tests": str(len(ordered_results)),
        "time": f"{sum(result.duration_seconds for result in ordered_results):.3f}",
    }
    suite.attrib.update(totals)
    root = ET.Element("testsuites", {"name": document.scenario_name, **totals})
    root.append(suite)
    # Sort attributes and escape exactly as canonical XML does, so a rerun with the same results is byte-identical.
    for element in root.iter():
        element.attrib = dict(sorted(element.attrib.items()))
    ET.indent(root)
    payload = ET.canonicalize(xml_data=ET.tostring(root, encoding="unicode"), with_comments=False)
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + payload.encode("utf-8") + b"\n"


def truncation_marker(dropped: int, total: int) -> ExecutionResult:
    """Make the loss of cases visible as a failing case rather than a silently short report."""
    return ExecutionResult(
        name="cloudai.report",
        case_name=f"{TRUNCATION_CASE_NAME} iter=0 step=0 action={{}}",
        iteration=0,
        step=0,
        status=ExecutionStatus.ERROR,
        error_type="cloudai.report-truncated",
        message=f"{dropped} of {total} cases were dropped to fit the JUnit size limit",
        output_path=str(Path.cwd()),
    )


def build_junit_payload(
    document: ExecutionResults,
    results_root: Path,
    config: JUnitReportConfig,
) -> bytes:
    """Serialize the report, degrading detail and finally case count so a bounded report is always produced."""
    limit = config.max_file_size_bytes
    payload = render_junit_payload(document, results_root, config, document.results)
    if len(payload) <= limit:
        return payload

    logging.warning("JUnit report exceeds %d bytes, dropping tracebacks", limit)
    payload = render_junit_payload(document, results_root, config, document.results, include_traceback=False)
    if len(payload) <= limit:
        return payload

    # Failures are what a report is read for, so they are the last thing dropped.
    prioritized = sorted(document.results, key=lambda result: result.status == ExecutionStatus.PASSED)
    total = len(prioritized)
    kept = total
    while True:
        # Re-estimate from the payload just measured rather than shaving a fixed fraction off each round.
        kept = min(kept - 1, max(1, kept * limit // len(payload)))
        results = [*prioritized[:kept], truncation_marker(total - kept, total)]
        payload = render_junit_payload(document, results_root, config, results, include_traceback=False)
        if len(payload) <= limit or kept == 1:
            logging.warning("Dropped %d of %d JUnit cases to fit %d bytes", total - kept, total, limit)
            return payload


def write_junit(document: ExecutionResults, results_root: Path, config: JUnitReportConfig) -> Path:
    """Atomically write the JUnit representation of already-loaded structured results."""
    output = Path(config.output)
    if not output.is_absolute():
        output = results_root / output
    atomic_write_bytes(output, build_junit_payload(document, results_root, config))
    return output

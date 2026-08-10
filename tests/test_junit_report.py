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

import stat
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from cloudai.core import (
    ExecutionResult,
    ExecutionResults,
    ExecutionResultsStore,
    ExecutionStatus,
    TestScenario,
    format_action_value,
    format_case_name,
    redact_action,
)
from cloudai.models.scenario import JUnitReportConfig, parse_reports_spec
from cloudai.report_generator.junit import (
    TRUNCATION_CASE_NAME,
    build_junit_payload,
    default_classname,
    write_junit,
)
from cloudai.reporter import JUnitReporter
from cloudai.util.atomic_write import default_file_mode


def make_result(status: ExecutionStatus, index: int = 0, **changes: object) -> ExecutionResult:
    values: dict[str, object] = {
        "name": f"case-{index}",
        "case_name": f'case="case-{index}" iter=0 step=0 action={{}}',
        "iteration": 0,
        "step": index,
        "status": status,
        "duration_seconds": 1.23456,
        "message": "details",
        "output_path": f"/results/case-{index}/0",
        "job_id": "12345",
        "backend_state": "FAILED",
        "backend_exit_code": "1:0",
    }
    values.update(changes)
    return ExecutionResult.model_validate(values)


@pytest.mark.parametrize(
    ("status", "child_tag"),
    [
        (ExecutionStatus.PASSED, None),
        (ExecutionStatus.FAILED, "failure"),
        (ExecutionStatus.ERROR, "error"),
        (ExecutionStatus.SKIPPED, "skipped"),
        (ExecutionStatus.TIMED_OUT, "error"),
        (ExecutionStatus.CANCELLED, "error"),
        (ExecutionStatus.SETUP_FAILED, "error"),
        (ExecutionStatus.CLEANUP_FAILED, "error"),
        (ExecutionStatus.PENDING, "error"),
        (ExecutionStatus.RUNNING, "error"),
    ],
)
def test_status_mapping(tmp_path: Path, status: ExecutionStatus, child_tag: str | None) -> None:
    document = ExecutionResults(
        scenario_name="scenario",
        system_name="system",
        results=[make_result(status)],
    )

    root = ET.fromstring(build_junit_payload(document, tmp_path, JUnitReportConfig()))
    testcase = root.find("./testsuite/testcase")
    assert testcase is not None
    children = list(testcase)
    assert [child.tag for child in children] == ([] if child_tag is None else [child_tag])
    assert testcase.find("system-out") is None and testcase.find("system-err") is None


def test_failure_payload_is_sanitized_redacted_and_bounded(tmp_path: Path) -> None:
    result = make_result(
        ExecutionStatus.FAILED,
        case_name='case="日本語\x00" iter=0 step=0 action={}',
        message="token=top-secret bad\x01value",
        traceback="Authorization: Bearer abc123\ntrace\x0b日本語" * 20,
    )
    config = JUnitReportConfig(max_text_chars=256, max_traceback_chars=256)

    payload = build_junit_payload(
        ExecutionResults(scenario_name="scenario", system_name="system", results=[result]),
        tmp_path,
        config,
    )
    text = payload.decode()

    assert "日本語" in text
    assert "top-secret" not in text
    assert "abc123" not in text
    assert "\x00" not in text and "\x01" not in text and "\x0b" not in text
    assert ET.fromstring(payload).find("./testsuite/testcase/failure") is not None
    assert "Job ID: 12345" in text and "Exit code: 1:0" in text


def test_quoted_secret_is_fully_redacted() -> None:
    result = make_result(ExecutionStatus.ERROR, message="api_key='two words' after")
    payload = build_junit_payload(
        ExecutionResults(scenario_name="scenario", system_name="system", results=[result]),
        Path("/results"),
        JUnitReportConfig(),
    )

    assert "two words" not in payload.decode()


def test_output_is_deterministic_and_sorted(tmp_path: Path) -> None:
    first = make_result(ExecutionStatus.PASSED, index=1)
    second = make_result(ExecutionStatus.PASSED, index=0)
    config = JUnitReportConfig(classname="nixl-nightly.lyris.aarch64.gtest")

    payload_a = build_junit_payload(
        ExecutionResults(scenario_name="scenario", system_name="system", results=[first, second]),
        tmp_path,
        config,
    )
    payload_b = build_junit_payload(
        ExecutionResults(scenario_name="scenario", system_name="system", results=[second, first]),
        tmp_path,
        config,
    )

    assert payload_a == payload_b
    root = ET.fromstring(payload_a)
    testcases = root.findall("./testsuite/testcase")
    assert [case.attrib["name"] for case in testcases] == [second.case_name, first.case_name]
    assert all(case.attrib["classname"] == config.classname for case in testcases)
    assert [case.attrib["time"] for case in testcases] == ["1.235", "1.235"]


def test_duplicate_case_identity_is_disambiguated(tmp_path: Path) -> None:
    duplicate_name = 'case="same" iter=0 step=0 action={}'
    document = ExecutionResults(
        scenario_name="scenario",
        system_name="system",
        results=[
            make_result(ExecutionStatus.PASSED, index=0, case_name=duplicate_name),
            make_result(ExecutionStatus.PASSED, index=1, case_name=duplicate_name),
        ],
    )

    root = ET.fromstring(build_junit_payload(document, tmp_path, JUnitReportConfig()))

    assert [case.attrib["name"] for case in root.iter("testcase")] == [duplicate_name, f"{duplicate_name} #2"]


def test_empty_suite_and_default_classname(tmp_path: Path) -> None:
    document = ExecutionResults(scenario_name="my scenario", system_name="DGX / H100")
    root = ET.fromstring(build_junit_payload(document, tmp_path, JUnitReportConfig()))
    suite = root.find("testsuite")

    assert suite is not None
    assert suite.attrib == {
        "errors": "0",
        "failures": "0",
        "name": default_classname(document.system_name, document.scenario_name),
        "skipped": "0",
        "tests": "0",
        "time": "0.000",
    }


def test_write_junit_is_atomic_readable_and_parseable(tmp_path: Path) -> None:
    document = ExecutionResults(
        scenario_name="scenario",
        system_name="system",
        results=[make_result(ExecutionStatus.PASSED, output_path=str(tmp_path / "case" / "0"))],
    )
    output = write_junit(document, tmp_path, JUnitReportConfig(output="artifacts/report.xml"))

    assert output == tmp_path / "artifacts/report.xml"
    assert stat.S_IMODE(output.stat().st_mode) == default_file_mode()
    testcase = ET.parse(output).find("./testsuite/testcase")
    assert testcase is not None and testcase.attrib["file"] == "case/0"
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))


def test_oversized_report_drops_tracebacks_before_cases(tmp_path: Path) -> None:
    results = [
        make_result(ExecutionStatus.ERROR, index=index, message="short", traceback="x" * 4096) for index in range(4)
    ]
    document = ExecutionResults(scenario_name="scenario", system_name="system", results=results)

    payload = build_junit_payload(document, tmp_path, JUnitReportConfig(max_file_size_bytes=4096))
    root = ET.fromstring(payload)

    assert len(payload) <= 4096
    assert len(list(root.iter("testcase"))) == len(results)
    assert all(error.text is None for error in root.iter("error"))


def test_oversized_report_keeps_failures_and_marks_the_truncation(tmp_path: Path) -> None:
    results = [make_result(ExecutionStatus.PASSED, index=index) for index in range(40)]
    results.append(make_result(ExecutionStatus.FAILED, index=99, message="the one that matters"))
    document = ExecutionResults(scenario_name="scenario", system_name="system", results=results)

    payload = build_junit_payload(document, tmp_path, JUnitReportConfig(max_file_size_bytes=2048))
    root = ET.fromstring(payload)
    names = [case.attrib["name"] for case in root.iter("testcase")]

    assert len(payload) <= 2048
    assert len(names) < len(results)
    assert any("case-99" in name for name in names)
    assert any(TRUNCATION_CASE_NAME in name for name in names)


def test_results_dir_without_structured_results_explains_itself(tmp_path: Path, slurm_system) -> None:
    reporter = JUnitReporter(slurm_system, TestScenario(name="ts", test_runs=[]), tmp_path, JUnitReportConfig())

    with pytest.raises(FileNotFoundError, match="older CloudAI versions do not contain it"):
        reporter.generate()


def test_execution_results_reject_malformed_metadata(tmp_path: Path) -> None:
    path = tmp_path / "execution-results.json"
    path.write_text('{"schema_version":1,"scenario_name":"s","system_name":"x","results":[{}]}')

    with pytest.raises(ValidationError):
        ExecutionResults.from_file(path)


def test_execution_results_store_handles_concurrent_updates(tmp_path: Path) -> None:
    store = ExecutionResultsStore(tmp_path, "scenario", "system")

    def add_result(index: int) -> None:
        store.upsert(make_result(ExecutionStatus.PASSED, index=index, output_path=str(tmp_path / str(index))))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(add_result, range(25)))

    persisted = ExecutionResults.from_file(store.path)
    assert len(persisted.results) == 25
    assert [result.name for result in persisted.results] == sorted(f"case-{index}" for index in range(25))


def test_case_name_preserves_existing_nixl_grammar() -> None:
    assert format_case_name("nixl case", 2, 3, {"size": 1024, "mode": "read write"}) == (
        "case=\"nixl case\" iter=2 step=3 action={mode='read write',size=1024}"
    )
    assert format_action_value([True, None, "safe"]) == "[True,None,safe]"


def test_unrepresentable_action_values_degrade_instead_of_dropping_the_case() -> None:
    assert format_action_value(float("nan")) == "'nan'"
    assert format_action_value({1: "a"}) == "{1:a}"
    assert format_action_value(object()) == "<object object at 0x>"


def test_nonfinite_duration_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_result(ExecutionStatus.PASSED, duration_seconds=float("inf"))


def test_junit_report_configuration_uses_registered_model() -> None:
    reports = parse_reports_spec(
        {"junit": {"enable": True, "output": "native.xml", "classname": "nixl-nightly.bia.x86_64.gtest"}}
    )

    assert reports is not None
    config = reports["junit"]
    assert isinstance(config, JUnitReportConfig)
    assert config.enable and config.output == "native.xml"


def test_action_secrets_are_redacted_before_persistence() -> None:
    assert redact_action({"size": 1, "nested": {"hf_token": "secret-value"}}) == {
        "size": 1,
        "nested": {"hf_token": "***"},
    }

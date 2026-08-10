# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from copy import deepcopy
from pathlib import Path
from typing import cast
from xml.etree import ElementTree as ET

import pytest
from pydantic import ConfigDict

from cloudai._core.exceptions import JobSubmissionError
from cloudai.core import (
    BaseJob,
    BaseRunner,
    ExecutionResults,
    ExecutionStatus,
    JobStatusResult,
    System,
    TestDefinition,
    TestDependency,
    TestRun,
    TestScenario,
    cancelled_result,
    cleanup_failed_result,
)
from cloudai.models.scenario import JUnitReportConfig
from cloudai.models.workload import CmdArgs
from cloudai.reporter import JUnitReporter
from cloudai.systems.slurm import SlurmSystem


class MyRunner(BaseRunner):
    def __init__(self, mode: str, system: System, test_scenario: TestScenario, output_path: Path):
        super().__init__(mode, system, test_scenario, output_path)
        self.runner_job_status_result = JobStatusResult(is_successful=True)
        self.submitted_trs: list[TestRun] = []
        self.killed_by_dependency: list[BaseJob] = []

    def get_runner_job_status(self, job: BaseJob) -> JobStatusResult:
        return self.runner_job_status_result

    def _submit_test(self, tr: TestRun) -> BaseJob:
        self.submitted_trs.append(tr)
        return BaseJob(tr, 0)

    def delayed_submit_test(self, tr: TestRun, delay: int = 0):
        super().delayed_submit_test(tr, 0)

    def delayed_kill_job(self, job: BaseJob, delay: int = 0):
        self.killed_by_dependency.append(job)


class MyWorkload(TestDefinition):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    workload_status_result: JobStatusResult = JobStatusResult(is_successful=True)

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        return self.workload_status_result


@pytest.fixture
def test_scenario(slurm_system: SlurmSystem) -> TestScenario:
    test = MyWorkload(name="n", description="d", test_template_name="wrk", cmd_args=CmdArgs())
    test_scenario = TestScenario(
        name="Test Scenario",
        test_runs=[TestRun("tr-name", test, 1, [], output_path=slurm_system.output_path / "tr-name")],
    )
    return test_scenario


@pytest.fixture
def runner(slurm_system: SlurmSystem, test_scenario: TestScenario) -> MyRunner:
    return MyRunner(
        mode="dry-run", system=slurm_system, test_scenario=test_scenario, output_path=slurm_system.output_path
    )


class TestGetJobStatus:
    def test_both_successful(self, runner: MyRunner):
        job = BaseJob(runner.test_scenario.test_runs[0], 0)
        assert runner.get_job_status(job).is_successful

    def test_runner_job_failed(self, runner: MyRunner):
        job = BaseJob(runner.test_scenario.test_runs[0], 0)
        runner.runner_job_status_result = JobStatusResult(is_successful=False, error_message="runner job failed")
        res = runner.get_job_status(job)
        assert not res.is_successful
        assert res.error_message == "runner job failed"

    def test_workload_job_failed(self, runner: MyRunner):
        tr = runner.test_scenario.test_runs[0]
        job = BaseJob(tr, 0)
        tdef = cast(MyWorkload, tr.test)
        tdef.workload_status_result = JobStatusResult(is_successful=False, error_message="workload job failed")
        res = runner.get_job_status(job)
        assert not res.is_successful
        assert res.error_message == "workload job failed"

    def test_both_failed_runner_status_reported(self, runner: MyRunner):
        tr = runner.test_scenario.test_runs[0]
        job = BaseJob(tr, 0)
        tdef = cast(MyWorkload, tr.test)
        tdef.workload_status_result = JobStatusResult(is_successful=False, error_message="workload job failed")
        runner.runner_job_status_result = JobStatusResult(is_successful=False, error_message="runner job failed")
        res = runner.get_job_status(job)
        assert res == runner.runner_job_status_result


class TestStructuredExecutionResults:
    def test_initial_pending_result_is_persisted(self, runner: MyRunner):
        document = ExecutionResults.from_file(runner.result_store.path)

        assert len(document.results) == 1
        assert document.results[0].status == ExecutionStatus.PENDING
        assert document.results[0].case_name == 'case="tr-name" iter=0 step=0 action={}'

    def test_dry_run_is_recorded_as_skipped(self, runner: MyRunner):
        runner.submit_test(runner.test_scenario.test_runs[0])

        assert runner.monitor_jobs() == 1
        document = ExecutionResults.from_file(runner.result_store.path)
        assert document.results[0].status == ExecutionStatus.SKIPPED
        assert document.results[0].error_type == "cloudai.dry-run"

    def test_workload_failure_is_recorded(self, runner: MyRunner, monkeypatch: pytest.MonkeyPatch):
        runner.mode = "run"
        runner.test_scenario.job_status_check = False
        tr = runner.test_scenario.test_runs[0]
        workload = cast(MyWorkload, tr.test)
        workload.workload_status_result = JobStatusResult(False, "semantic failure")
        monkeypatch.setattr(type(runner.system), "is_job_completed", lambda self, job: True)
        runner.submit_test(tr)

        runner.monitor_jobs()

        [result] = ExecutionResults.from_file(runner.result_store.path).results
        assert result.status == ExecutionStatus.FAILED
        assert result.message == "semantic failure"

    def test_submission_failure_is_recorded(self, runner: MyRunner, monkeypatch: pytest.MonkeyPatch):
        def fail_submission(tr: TestRun) -> BaseJob:
            raise JobSubmissionError(tr.name, "submit", "", "failed", "cannot submit")

        monkeypatch.setattr(runner, "_submit_test", fail_submission)

        with pytest.raises(SystemExit) as exc_info:
            runner.submit_test(runner.test_scenario.test_runs[0])

        assert exc_info.value.code == 1
        [result] = ExecutionResults.from_file(runner.result_store.path).results
        assert result.status == ExecutionStatus.SETUP_FAILED
        assert result.error_type == "JobSubmissionError"

    def test_shutdown_records_cancellation(self, runner: MyRunner, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(type(runner.system), "kill", lambda self, job: None)
        runner.submit_test(runner.test_scenario.test_runs[0])

        runner.shutdown()
        runner.monitor_jobs()

        [result] = ExecutionResults.from_file(runner.result_store.path).results
        assert result.status == ExecutionStatus.CANCELLED

    def test_result_persistence_failure_does_not_stop_execution(
        self, runner: MyRunner, monkeypatch: pytest.MonkeyPatch
    ):
        def fail_to_persist(result) -> None:
            raise RuntimeError("disk full")

        monkeypatch.setattr(runner.result_store, "upsert", fail_to_persist)

        runner.submit_test(runner.test_scenario.test_runs[0])

        assert len(runner.jobs) == 1

    def test_live_junit_snapshot_tracks_state(self, runner: MyRunner):
        config = JUnitReportConfig(enable=True)
        reporter = JUnitReporter(runner.system, runner.test_scenario, runner.scenario_root, config)
        runner.set_result_change_callback(reporter.generate_snapshot)

        initial_result = ET.parse(runner.scenario_root / "junit.xml").find("./testsuite/testcase/error")
        assert initial_result is not None and initial_result.attrib["type"] == "cloudai.incomplete"

        runner.submit_test(runner.test_scenario.test_runs[0])
        runner.monitor_jobs()

        assert ET.parse(runner.scenario_root / "junit.xml").find("./testsuite/testcase/skipped") is not None

    def test_cleanup_failure_only_marks_the_test_run_it_happened_for(self, runner: MyRunner):
        clean_tr = runner.test_scenario.test_runs[0]
        broken_tr = deepcopy(clean_tr)
        broken_tr.name = "broken-tr"
        job = BaseJob(clean_tr, 0)
        runner.record_job_result(job, cleanup_failed_result("broken-tr: cleanup failed"), broken_tr)

        runner.record_job_result(job, JobStatusResult(is_successful=True), clean_tr)
        runner.record_job_result(job, JobStatusResult(is_successful=True), broken_tr)

        document = ExecutionResults.from_file(runner.result_store.path)
        results = {result.name: result.status for result in document.results}
        assert results["tr-name"] == ExecutionStatus.PASSED
        assert results["broken-tr"] == ExecutionStatus.CLEANUP_FAILED

    def test_a_terminal_outcome_is_not_overwritten_by_a_later_one(self, runner: MyRunner):
        tr = runner.test_scenario.test_runs[0]
        job = BaseJob(tr, 0)
        runner.record_job_result(job, cleanup_failed_result("cleanup failed"), tr)

        runner.record_job_result(job, cancelled_result(), tr)

        [result] = ExecutionResults.from_file(runner.result_store.path).results
        assert result.status == ExecutionStatus.CLEANUP_FAILED

    def test_batched_records_persist_and_notify_once(self, runner: MyRunner, monkeypatch: pytest.MonkeyPatch):
        writes, notifications = [], []
        monkeypatch.setattr("cloudai._core.execution.atomic_write_bytes", lambda path, payload: writes.append(payload))
        runner.set_result_change_callback(lambda document: notifications.append(document))
        notifications.clear()

        with runner.batched_records():
            for iteration in range(5):
                runner.record(runner.test_scenario.test_runs[0], ExecutionStatus.RUNNING, job_id=str(iteration))

        assert (len(writes), len(notifications)) == (1, 1)
        assert b'"job_id": "4"' in writes[0]
        assert notifications[0].results[0].job_id == "4"

    def test_iterations_are_separate_cases(self, slurm_system: SlurmSystem, test_scenario: TestScenario):
        test_scenario.test_runs[0].iterations = 2
        runner = MyRunner("dry-run", slurm_system, test_scenario, slurm_system.output_path)
        runner.submit_test(test_scenario.test_runs[0])

        runner.monitor_jobs()
        runner.monitor_jobs()

        results = ExecutionResults.from_file(runner.result_store.path).results
        assert [(result.iteration, result.status) for result in results] == [
            (0, ExecutionStatus.SKIPPED),
            (1, ExecutionStatus.SKIPPED),
        ]


class TestHandleDependencies:
    """
    Tests for BaseRunner.handle_dependencies method.

    Both main and dependent TestRuns use the same MyWorkload test definition to reproduce an issue when jobs
    comparison was done incorrectly.
    """

    @pytest.fixture
    def tr_main(self, runner: MyRunner) -> TestRun:
        return runner.test_scenario.test_runs[0]

    def test_no_dependencies(self, runner: MyRunner, tr_main: TestRun):
        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.submitted_trs) == 0

    def test_start_post_comp(self, runner: MyRunner, tr_main: TestRun):
        tr_dep = deepcopy(tr_main)
        tr_dep.dependencies = {"start_post_comp": TestDependency(tr_main)}
        runner.test_scenario.test_runs.append(tr_dep)

        runner.handle_dependencies(BaseJob(tr_dep, 0))  # self, should not trigger anything
        assert len(runner.submitted_trs) == 0

        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.submitted_trs) == 1
        assert runner.submitted_trs[0] == tr_dep

    def test_end_post_comp(self, runner: MyRunner, tr_main: TestRun):
        tr_dep = deepcopy(tr_main)
        tr_dep.dependencies = {"end_post_comp": TestDependency(tr_main)}
        runner.test_scenario.test_runs.append(tr_dep)

        # self not running, main completed -> nothing to kill
        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.killed_by_dependency) == 0

        # self is running, main completed -> should kill
        runner.submit_test(tr_dep)

        runner.handle_dependencies(BaseJob(tr_dep, 0))  # self, should not kill
        assert len(runner.killed_by_dependency) == 0

        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.killed_by_dependency) == 1
        assert runner.killed_by_dependency[0].test_run == tr_dep

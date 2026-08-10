# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from cloudai.core import ExecutionResults, ExecutionStatus, JobIdRetrievalError, JobStatusResult, TestRun, TestScenario
from cloudai.systems.lsf.lsf_runner import LSFRunner
from cloudai.systems.lsf.lsf_system import LSFSystem
from cloudai.systems.slurm import SlurmJob, SlurmRunner, SlurmSystem
from cloudai.util import CommandShell
from cloudai.workloads.sleep.sleep import SleepCmdArgs, SleepTestDefinition


class MockCommandShell(CommandShell):
    def execute(self, command):
        mock_popen = Mock(spec=subprocess.Popen)
        mock_popen.communicate.return_value = (
            "",
            "sbatch: error: Batch job submission failed: Requested node configuration is not available",
        )
        return mock_popen


@pytest.fixture
def test_scenario(slurm_system: SlurmSystem) -> TestScenario:
    test_scenario = TestScenario(
        name="Test Scenario",
        test_runs=[
            TestRun(
                "tr-name",
                SleepTestDefinition(name="n", description="d", test_template_name="Sleep", cmd_args=SleepCmdArgs()),
                1,
                [],
                output_path=slurm_system.output_path / "tr-name",
            )
        ],
    )
    test_scenario.test_runs[0].output_path.mkdir(parents=True, exist_ok=True)
    return test_scenario


@pytest.fixture
def slurm_runner(slurm_system: SlurmSystem, test_scenario: TestScenario) -> SlurmRunner:
    runner = SlurmRunner(
        mode="run", system=slurm_system, test_scenario=test_scenario, output_path=slurm_system.output_path
    )
    runner.cmd_shell = MockCommandShell()
    return runner


def test_job_id_retrieval_error(slurm_runner: SlurmRunner):
    tr = slurm_runner.test_scenario.test_runs[0]
    with pytest.raises(JobIdRetrievalError) as excinfo:
        slurm_runner._submit_test(tr)
    assert "Failed to retrieve job ID." in str(excinfo.value)
    assert "sbatch: error: Batch job submission failed: Requested node configuration is not available" in str(
        excinfo.value
    )


@pytest.mark.parametrize(
    "stdout, stderr, expected_job_id",
    [
        ("Submitted batch job 123456", "", 123456),
        ("submitted with Job ID 123456", "", 123456),
        ("", "sbatch: error: Batch job submission failed:...", None),
    ],
)
def test_slurm_get_job_id(slurm_runner: SlurmRunner, stdout: str, stderr: str, expected_job_id: int | None):
    res = slurm_runner.get_job_id(stdout, stderr)
    assert res == expected_job_id


def test_slurm_runner_on_job_completion_calls_cleanup(slurm_runner: SlurmRunner):
    tr = slurm_runner.test_scenario.test_runs[0]
    job = SlurmJob(tr, id=1)
    slurm_runner.store_job_metadata = Mock()
    cleanup = Mock()
    slurm_runner.get_cmd_gen_strategy = Mock(return_value=Mock(cleanup_job_artifacts=cleanup))

    with patch.object(SlurmSystem, "complete_job") as complete_job:
        slurm_runner.on_job_completion(job)

    complete_job.assert_called_once_with(job)
    slurm_runner.store_job_metadata.assert_called_once_with(job)
    cleanup.assert_called_once()


def test_slurm_runner_records_cleanup_failure(slurm_runner: SlurmRunner):
    tr = slurm_runner.test_scenario.test_runs[0]
    job = SlurmJob(tr, id=1)
    slurm_runner.store_job_metadata = Mock()
    slurm_runner.get_cmd_gen_strategy = Mock(
        return_value=Mock(cleanup_job_artifacts=Mock(side_effect=RuntimeError("cleanup failed")))
    )

    with patch.object(SlurmSystem, "complete_job"):
        slurm_runner.on_job_completion(job)

    [result] = ExecutionResults.from_file(slurm_runner.result_store.path).results
    assert result.status == ExecutionStatus.CLEANUP_FAILED
    assert result.message == "tr-name: cleanup failed"


def test_slurm_runner_records_cleanup_failure_per_test_run(slurm_runner: SlurmRunner):
    first, second = slurm_runner.test_scenario.test_runs[0], copy.deepcopy(slurm_runner.test_scenario.test_runs[0])
    second.name = "second-tr"
    job = SlurmJob(first, id=1)
    slurm_runner.store_job_metadata = Mock()
    slurm_runner.completed_test_runs = Mock(return_value=[first, second])
    slurm_runner.get_cmd_gen_strategy = Mock(
        side_effect=lambda _system, tr: Mock(
            cleanup_job_artifacts=Mock(side_effect=RuntimeError("cleanup failed") if tr is second else None)
        )
    )

    with patch.object(SlurmSystem, "complete_job"):
        slurm_runner.on_job_completion(job)

    statuses = {
        result.name: result.status for result in ExecutionResults.from_file(slurm_runner.result_store.path).results
    }
    assert statuses["second-tr"] == ExecutionStatus.CLEANUP_FAILED
    assert statuses.get("tr-name") != ExecutionStatus.CLEANUP_FAILED


@pytest.mark.parametrize(
    ("state", "status", "error_type"),
    [
        ("COMPLETED", ExecutionStatus.FAILED, "workload"),
        ("", ExecutionStatus.FAILED, "workload"),
        ("FAILED", ExecutionStatus.FAILED, "workload"),
        ("TIMEOUT", ExecutionStatus.TIMED_OUT, "workload"),
        ("CANCELLED+", ExecutionStatus.CANCELLED, "workload"),
        ("NODE_FAIL", ExecutionStatus.ERROR, "workload"),
    ],
)
def test_slurm_backend_status_mapping(
    slurm_runner: SlurmRunner,
    state: str,
    status: ExecutionStatus,
    error_type: str,
):
    job = SlurmJob(slurm_runner.test_scenario.test_runs[0], id=1)
    job.backend_state = state
    job.backend_exit_code = "1:0"

    result = slurm_runner.refine_failure(job, JobStatusResult(False, "workload check failed", error_type="workload"))

    assert result.is_successful is False
    assert result.status == status
    assert result.error_type == error_type


def test_slurm_backend_state_never_flips_a_successful_run(slurm_runner: SlurmRunner):
    """A workload that reports success stays successful no matter what Slurm says about the job."""
    job = SlurmJob(slurm_runner.test_scenario.test_runs[0], id=1)
    job.backend_state = "FAILED"
    slurm_runner.store_job_metadata = Mock()

    assert slurm_runner.get_job_status(job).is_successful is True


@pytest.mark.parametrize(
    "stdout, stderr, expected_job_id",
    [
        ("Job <123456> is submitted", "", 123456),
        ("", "error: ...", None),
    ],
)
def test_lsf_get_job_id(
    test_scenario: TestScenario, tmp_path: Path, stdout: str, stderr: str, expected_job_id: int | None
):
    lsf_runner = LSFRunner(
        mode="run",
        system=LSFSystem(name="test_system", install_path=Path(), output_path=tmp_path),
        test_scenario=test_scenario,
        output_path=tmp_path,
    )
    res = lsf_runner.get_job_id(stdout, stderr)
    assert res == expected_job_id

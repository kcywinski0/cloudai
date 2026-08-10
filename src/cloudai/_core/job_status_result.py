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


from .execution import ExecutionStatus


class JobStatusResult:
    """
    Encapsulates the result of a job status retrieval.

    Attributes
        is_successful (bool): Indicates if the job was successful.
        error_message (str): Error message if the job was not successful.
        status (ExecutionStatus): Structured outcome used by machine-readable reporters.
        error_type (str): Stable backend or workload failure type.
    """

    def __init__(
        self,
        is_successful: bool,
        error_message: str = "",
        status: ExecutionStatus | None = None,
        error_type: str = "",
    ):
        self.is_successful = is_successful
        self.error_message = error_message
        self.status = status or (ExecutionStatus.PASSED if is_successful else ExecutionStatus.FAILED)
        self.error_type = error_type

    def __str__(self):
        return (
            f"JobStatusResult(is_successful={self.is_successful}, error_message={self.error_message}, "
            f"status={self.status.value})"
        )


def error_result(error: BaseException, status: ExecutionStatus) -> JobStatusResult:
    """Outcome recorded for an execution interrupted by an exception."""
    return JobStatusResult(
        is_successful=False,
        error_message=str(error),
        status=status,
        error_type=type(error).__name__,
    )


def cleanup_failed_result(message: str) -> JobStatusResult:
    """Outcome recorded for an execution whose artifact cleanup failed."""
    return JobStatusResult(
        is_successful=False,
        error_message=message,
        status=ExecutionStatus.CLEANUP_FAILED,
        error_type="cloudai.cleanup",
    )


def cancelled_result() -> JobStatusResult:
    """Outcome recorded for executions terminated by a runner shutdown."""
    return JobStatusResult(
        is_successful=False,
        error_message="Execution cancelled during runner shutdown",
        status=ExecutionStatus.CANCELLED,
        error_type="cloudai.cancelled",
    )


def dry_run_result() -> JobStatusResult:
    """Outcome recorded for executions that a dry run never launched."""
    return JobStatusResult(
        is_successful=True,
        error_message="CloudAI dry-run; workload was not executed",
        status=ExecutionStatus.SKIPPED,
        error_type="cloudai.dry-run",
    )

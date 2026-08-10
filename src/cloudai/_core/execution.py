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

import json
import math
import re
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

from cloudai.util.atomic_write import atomic_write_bytes

EXECUTION_RESULTS_FILE = "execution-results.json"
SAFE_ACTION_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SENSITIVE_KEYWORDS = r"password|passwd|secret|token|api[_-]?key|authorization"
SENSITIVE_KEY_RE = re.compile(f"(?i){SENSITIVE_KEYWORDS}")
OBJECT_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")


class ExecutionStatus(str, Enum):
    """Structured state of one CloudAI workload execution."""

    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    SKIPPED = "skipped"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    SETUP_FAILED = "setup_failed"
    CLEANUP_FAILED = "cleanup_failed"


class ExecutionResult(BaseModel):
    """Serializable result for one iteration or DSE step."""

    model_config = ConfigDict(extra="forbid")

    name: str
    case_name: str
    iteration: int = Field(ge=0)
    step: int = Field(ge=0)
    action: dict[str, Any] = Field(default_factory=dict)
    status: ExecutionStatus
    duration_seconds: float = Field(default=0.0, ge=0.0, le=1_000_000_000, allow_inf_nan=False)
    message: str = ""
    error_type: str = ""
    traceback: str = ""
    output_path: str
    job_id: str = ""
    backend_state: str = ""
    backend_exit_code: str = ""

    @property
    def identity(self) -> tuple[str, int, int]:
        return self.name, self.iteration, self.step


class ExecutionResults(BaseModel):
    """Versioned scenario-level execution result document."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    scenario_name: str
    system_name: str
    results: list[ExecutionResult] = Field(default_factory=list)

    @classmethod
    def from_file(cls, path: Path) -> ExecutionResults:
        return cls.model_validate_json(path.read_bytes())


class ExecutionResultsStore:
    """Thread-safe, atomically persisted execution result collection."""

    def __init__(self, results_root: Path, scenario_name: str, system_name: str) -> None:
        self.path = results_root / EXECUTION_RESULTS_FILE
        self.scenario_name = scenario_name
        self.system_name = system_name
        self.results: dict[tuple[str, int, int], ExecutionResult] = {}
        self.lock = RLock()
        self.deferred_saves = 0

    @contextmanager
    def defer_saves(self) -> Iterator[None]:
        """Collapse the saves of a bulk update into a single write on exit."""
        with self.lock:
            self.deferred_saves += 1
            try:
                yield
            finally:
                self.deferred_saves -= 1
            self.save()

    def snapshot(self) -> ExecutionResults:
        with self.lock:
            return ExecutionResults(
                scenario_name=self.scenario_name,
                system_name=self.system_name,
                results=sorted(self.results.values(), key=lambda result: result.identity),
            )

    def save(self) -> None:
        with self.lock:
            if self.deferred_saves:
                return
            atomic_write_bytes(self.path, self.snapshot().model_dump_json(indent=2).encode("utf-8") + b"\n")

    def seed(self, results: Iterable[ExecutionResult]) -> None:
        """Store planned results with a single persist."""
        with self.lock:
            for result in results:
                self.results[result.identity] = result
            self.save()

    def upsert(self, result: ExecutionResult) -> None:
        with self.lock:
            self.results[result.identity] = result
            self.save()

    def get(self, name: str, iteration: int, step: int) -> ExecutionResult | None:
        with self.lock:
            return self.results.get((name, iteration, step))


def format_case_name(name: str, iteration: int, step: int, action: dict[str, Any]) -> str:
    """Build stable case identity compatible with existing NIXL CI reports."""
    action_text = ",".join(
        f"{format_action_value(key)}={format_action_value(value)}" for key, value in sorted(action.items())
    )
    return f"case={json.dumps(name, ensure_ascii=False)} iter={iteration} step={step} action={{{action_text}}}"


def redact_action(action: dict[str, Any]) -> dict[str, Any]:
    """Redact credential-like DSE fields before persisting report metadata."""

    def redact_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: "***" if SENSITIVE_KEY_RE.search(str(key)) else redact_value(item) for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(redact_value(item) for item in value)
        if isinstance(value, list):
            return [redact_value(item) for item in value]
        return value

    return redact_value(action)


def format_action_value(value: Any) -> str:
    """Format structured DSE action values deterministically."""
    if value is None or type(value) is bool:
        return repr(value)
    if type(value) is int:
        return str(value)
    if type(value) is float:
        return repr(value) if math.isfinite(value) else repr(str(value))
    if type(value) is str:
        if SAFE_ACTION_TOKEN_RE.fullmatch(value) and value not in {"None", "True", "False"}:
            return value
        return repr(value)
    if type(value) is list:
        return "[" + ",".join(format_action_value(item) for item in value) + "]"
    if type(value) is tuple:
        items = ",".join(format_action_value(item) for item in value)
        return f"({items}{',' if len(value) == 1 else ''})"
    if type(value) is dict:
        items = ",".join(
            f"{format_action_value(key)}:{format_action_value(value[key])}"
            for key in sorted(value, key=format_action_value)
        )
        return f"{{{items}}}"
    return format_unknown_action_value(value)


def format_unknown_action_value(value: Any) -> str:
    """Represent a value of an unmodelled type without losing the case, keeping the text stable across runs."""
    return OBJECT_ADDRESS_RE.sub("0x", repr(value))

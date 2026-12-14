"""The run record of ``run`` and ``recompute``: step timings, total runtime, analysis/benchmark.json
and the run log (analysis/run_log.json)."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import hydra_workflow.output_layout as layout
from hydra_workflow.services.logger_services import logger


def relative_path(output_dir: str | Path, path: str | Path) -> str:
    """Path of a file inside output_dir, relative to it (the paths of the manifest)"""

    return Path(path).resolve().relative_to(Path(output_dir).resolve()).as_posix()


class RunRecord:
    def __init__(self, run_id: str, output_dir: str | Path) -> None:
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self.step_runtime_seconds: dict[str, float] = {}
        self.status = "success"
        self.error: str | None = None
        self._started_at = time.perf_counter()

    @property
    def analysis_dir(self) -> Path:
        return layout.analysis_dir(self.output_dir)

    @property
    def benchmark_path(self) -> Path:
        return layout.benchmark_path(self.output_dir)

    @property
    def run_log_path(self) -> Path:
        return layout.run_log_path(self.output_dir)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Time the block as step ``name``"""

        step_start = time.perf_counter()
        yield
        self.step_runtime_seconds[name] = round(time.perf_counter() - step_start, 6)

    def fail(self, exc: BaseException) -> None:
        """Mark the run as failed with ``exc``"""

        self.status = "failed"
        self.error = str(exc)

    def benchmark(self) -> dict[str, object]:
        """The benchmark.json payload; the total runtime runs up to this call"""

        return {
            "run_id": self.run_id,
            "status": self.status,
            "error": self.error,
            "total_runtime_seconds": round(time.perf_counter() - self._started_at, 6),
            "step_runtime_seconds": self.step_runtime_seconds,
        }

    def write_benchmark(self, payload: dict[str, object]) -> Path:
        """Write ``payload`` (from benchmark()) to analysis/benchmark.json; return its path"""

        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        with open(self.benchmark_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return self.benchmark_path

    def dump_run_log(self) -> str:
        """Write the run log (the process-wide logger) to analysis/run_log.json; return its path"""

        return logger.dump_json(self.run_log_path)

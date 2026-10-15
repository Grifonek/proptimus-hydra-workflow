from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import traceback
from typing import Any


class GlobalLogger:
    """
    Process-wide logger.
    Import `logger` and call `logger.add(...)` from anywhere.
    """

    def __init__(self) -> None:
        self._events = []
        self._run_id = None
        self._metadata = {}

    def start_run(
        self,
        run_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self._events = []
        self._run_id = run_id
        self._metadata = metadata or {}
        self.add("Run started", level="INFO")

    def add(self, message: str, level: str = "INFO", **data: object) -> None:
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": str(level).upper(),
            "message": str(message),
        }
        if data:
            event["data"] = self._safe_json_obj(data)
        self._events.append(event)

    def add_event(self, event: dict[str, object]) -> None:
        """Append an existing JSON event without changing its contents"""
        
        try:
            copied_event = json.loads(json.dumps(event))
        except TypeError:
            copied_event = self._safe_json_obj(event)
        if isinstance(copied_event, dict):
            self._events.append(copied_event)

    def add_exception(self, exc: BaseException, message: str = "Unhandled exception") -> None:
        self.add(
            message=message,
            level="ERROR",
            exception_type=type(exc).__name__,
            exception_message=str(exc),
            traceback=traceback.format_exc(),
        )

    def add_warning(self, message: str, **data: object) -> None:
        self.add(message=message, level="WARNING", **data)

    def print(self, message: str, end: str = "\n", silence: bool = False) -> None:
        if not silence:
            print(message, end=end)

    def dump_json(self, output_dir: str | Path, filename: str = "run_log.json") -> str:
        output_dir = Path(output_dir)
        analysis_dir = output_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "run_id": self._run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": self._safe_json_obj(self._metadata),
            "events": self._events,
        }

        output_path = analysis_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return str(output_path)

    def _safe_json_obj(self, obj: Any) -> Any:
        try:
            json.dumps(obj)
            return obj
        except TypeError:
            if isinstance(obj, dict):
                return {str(k): self._safe_json_obj(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple, set)):
                return [self._safe_json_obj(v) for v in obj]
            return str(obj)


logger = GlobalLogger()

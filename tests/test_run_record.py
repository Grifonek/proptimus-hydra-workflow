"""The run record: step timer, benchmark.json and the run log of run and recompute."""

import json
import tempfile
import unittest
from pathlib import Path

from hydra_workflow.run_record import RunRecord, relative_path
from hydra_workflow.services.logger_services import logger


class StepTimerTest(unittest.TestCase):
    def test_steps_are_recorded_by_name_in_order(self):
        record = RunRecord(run_id="job", output_dir="out")
        with record.step("detect_input_format"):
            pass
        with record.step("normalize_input"):
            pass
        steps = record.benchmark()["step_runtime_seconds"]
        self.assertEqual(list(steps), ["detect_input_format", "normalize_input"])
        self.assertTrue(all(seconds >= 0 for seconds in steps.values()))

    def test_a_failing_step_is_not_recorded(self):
        record = RunRecord(run_id="job", output_dir="out")
        with self.assertRaises(RuntimeError):
            with record.step("extract_ligands"):
                raise RuntimeError("boom")
        self.assertEqual(record.benchmark()["step_runtime_seconds"], {})


class BenchmarkTest(unittest.TestCase):
    def test_success_payload(self):
        payload = RunRecord(run_id="job", output_dir="out").benchmark()
        self.assertEqual(
            list(payload),
            ["run_id", "status", "error", "total_runtime_seconds", "step_runtime_seconds"],
        )
        self.assertEqual(payload["run_id"], "job")
        self.assertEqual(payload["status"], "success")
        self.assertIsNone(payload["error"])
        self.assertGreaterEqual(payload["total_runtime_seconds"], 0)

    def test_failed_payload(self):
        record = RunRecord(run_id="job", output_dir="out")
        record.fail(ValueError("Empty file"))
        payload = record.benchmark()
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["error"], "Empty file")


class FilesTest(unittest.TestCase):
    def test_benchmark_is_written_under_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = RunRecord(run_id="job", output_dir=tmp)
            payload = {
                "run_id": "job",
                "status": "success",
                "error": None,
                "total_runtime_seconds": 1.5,
                "step_runtime_seconds": {"finalize_output": 0.25},
            }
            path = record.write_benchmark(payload)
            self.assertEqual(path, Path(tmp) / "analysis" / "benchmark.json")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                '{\n  "run_id": "job",\n  "status": "success",\n  "error": null,\n'
                '  "total_runtime_seconds": 1.5,\n  "step_runtime_seconds": {\n'
                '    "finalize_output": 0.25\n  }\n}',
            )

    def test_run_log_is_dumped_under_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger.start_run(run_id="job", metadata={})
            logger.add("Pipeline completed successfully")
            record = RunRecord(run_id="job", output_dir=tmp)
            path = record.dump_run_log()
            self.assertEqual(Path(path), Path(tmp) / "analysis" / "run_log.json")
            self.assertEqual(record.run_log_path, Path(tmp) / "analysis" / "run_log.json")
            events = json.loads(Path(path).read_text(encoding="utf-8"))["events"]
            self.assertEqual(events[-1]["message"], "Pipeline completed successfully")


class RelativePathTest(unittest.TestCase):
    def test_path_inside_output_dir_is_relative_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "job"
            self.assertEqual(
                relative_path(output_dir, output_dir / "main_results" / "MAIN_RESULT.cif"),
                "main_results/MAIN_RESULT.cif",
            )


if __name__ == "__main__":
    unittest.main()

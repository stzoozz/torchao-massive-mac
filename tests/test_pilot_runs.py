"""Keep aggregate study summaries separate from auditable pilot runs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from quantstudy.evaluation.runs import load_run, pilot_run_dirs


class PilotRunDiscoveryTests(TestCase):
    def test_aggregate_summary_and_incomplete_run_coexist_with_pilot(self):
        with TemporaryDirectory() as tmp:
            results = Path(tmp)
            incomplete = results / "torch-int4-dev64"
            aggregate = results / "precision-study"
            complete = results / "mlx-bf16-dev64"
            for directory in (incomplete, aggregate, complete):
                directory.mkdir()
            (incomplete / "summary.json").write_text('{"samples": 1}')
            (aggregate / "summary.json").write_text('{"datasets": ["massive", "snips"]}')
            (complete / "summary.json").write_text('{"samples": 1}')
            (complete / "requests.jsonl").write_text('{"id": "sample"}\n')
            (results / "mlx-bf16-fixed32.json").write_text("{}")

            self.assertEqual(list(pilot_run_dirs(results)), [complete, incomplete])
            self.assertEqual(load_run(complete), ({"samples": 1}, [{"id": "sample"}]))
            with self.assertRaises(FileNotFoundError) as missing:
                load_run(incomplete)
            self.assertEqual(Path(missing.exception.filename), incomplete / "requests.jsonl")

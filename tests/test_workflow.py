import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from dynamics import CASES
from operators import forecast
from report import verify
from run import METHODS, Model


class ExperimentWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        shutil.copytree(SRC, cls.root/"src", ignore=shutil.ignore_patterns("__pycache__"))
        cls.args = ["--run","smoke","--seeds","41","--device","cpu","--epochs","2",
                    "--report","1","--train","8","--val","3","--test","4",
                    "--batch","4","--ends","4","--order","6","--width","8",
                    "--latent","4","--bandwidth-scales","4"]
        cls.command("run.py",cls.args)
        cls.folder = cls.root/"results"/"smoke"

    @classmethod
    def command(cls, script, args, check=True):
        result = subprocess.run([sys.executable,str(cls.root/"src"/script),*args],
                                cwd=cls.root, capture_output=True, text=True, timeout=150,
                                env={**os.environ,"MPLCONFIGDIR":str(cls.root/"mpl"),
                                     "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
        if check and result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        return result

    def test_artifacts_metrics_and_best_checkpoint(self):
        rows = verify(self.folder)
        self.assertEqual({r['system'] for r in rows},set(CASES))
        progress = (self.folder/"progress.log").read_text()
        for row in rows:
            case = row["system"]
            with self.subTest(case=case):
                path = self.folder/case/"seed-41"
                self.assertIn(f"{case} seed=41 2/2",progress)
                self.assertEqual(row,json.loads((path/"metrics.json").read_text()))
                for image in ["forecast.png","learning.png"]:
                    with Image.open(path/image) as im:
                        im.verify()
                with np.load(path/"data.npz") as d, np.load(path/"forecasts.npz") as fc:
                    t = d["time"]
                    # Derive the evaluation interval independently of the saved mask.
                    prefix = t <= CASES[case][1]+1e-12
                    np.testing.assert_array_equal(fc["prefix"],prefix)
                    self.assertEqual(list(fc["methods"]),list(METHODS))
                    dim = len(CASES[case][2])
                    self.assertEqual(fc["predictions"].shape,(3,4,len(t),dim))
                    for method, pred in zip(METHODS,fc["predictions"]):
                        error = pred[:,~prefix] - d["test"][:,~prefix]
                        np.testing.assert_allclose(np.mean(error**2),row["mse"][method],rtol=1e-12)
                    if case == "linear":
                        persistence = d["test"][:,prefix][:,-1:]
                        persistence_mse = np.mean((persistence-d["test"][:,~prefix])**2)
                        self.assertLess(row["mse"]["Deep OKHS"],persistence_mse)
                    model = Model(dim,4,8).double()
                    model.load_state_dict(torch.load(path/"best.pt",weights_only=True))
                    np.testing.assert_array_equal(model.W.detach(),fc["W"])
                    for split in ["validation","test"]:
                        x = d[split]
                        z = model.encoder(torch.from_numpy(x[:,0])).detach().numpy()
                        pred = forecast(fc["W"].T,fc["readout"],z,x[:,prefix],t,prefix,.8)
                        if split == "test":
                            np.testing.assert_allclose(pred,fc["predictions"][2],atol=1e-9)
                        else:
                            score = np.mean((pred[:,~prefix]-x[:,~prefix])**2)
                            np.testing.assert_allclose(score,row["validation_mse"],rtol=1e-7,atol=1e-12)

    def test_hidden_future_cannot_change_forecasts(self):
        # Change only the withheld test targets, preserving the training set,
        # validation set and observed prefix. All three forecasts should survive.
        from dynamics import trajectories
        from run import run_case
        from types import SimpleNamespace
        from unittest.mock import patch

        config = SimpleNamespace(**json.loads((self.folder/"config.json").read_text()))
        def changed(case, initial, time, q, refine):
            x = trajectories(case, initial, time, q, refine)
            if len(x) == config.train + config.val + config.test:
                x[-config.test:, time > CASES[case][1]+1e-12] += 100.
            return x

        dtype, threads = torch.get_default_dtype(),torch.get_num_threads()
        self.addCleanup(torch.set_default_dtype,dtype)
        self.addCleanup(torch.set_num_threads,threads)
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(2)
        folder = self.root/"changed"
        with patch("run.trajectories",side_effect=changed):
            metrics = run_case("linear",41,config,folder)
        relative = Path("linear/seed-41/forecasts.npz")
        with np.load(folder/relative) as changed_run, np.load(self.folder/relative) as original:
            np.testing.assert_allclose(changed_run["predictions"],original["predictions"],
                                       atol=1e-7,rtol=1e-6)
        self.assertGreater(min(metrics["mse"].values()),9000.)

    def test_existing_run_is_protected(self):
        path = self.folder/"results.json"
        original = path.read_bytes()
        self.assertNotEqual(self.command("run.py",self.args,check=False).returncode,0)
        self.assertEqual(path.read_bytes(),original)

    def test_refit_and_single_epoch(self):
        args = self.args.copy()
        args[1] = "refit"
        args[args.index("--epochs")+1] = "1"
        self.command("run.py",args+["--systems","linear","--refit-w"])
        rows = verify(self.root/"results"/"refit")
        self.assertEqual(rows[0]["best_epoch"],1)

    def test_report_and_rejection_of_corrupted_scores(self):
        # Populate the four expected series from fresh fixtures in temporary storage.
        rows = json.loads((self.folder/"results.json").read_text())
        first = ["linear","logistic","lotka"]
        config = json.loads((self.folder/"config.json").read_text())
        for series in ["comparison","comparison-extension","reproduction-01","reproduction-02"]:
            cases = [c for c in CASES if c not in first] if series=="comparison-extension" else first
            folder = self.folder.parent/series
            folder.mkdir()
            (folder/"config.json").write_text(json.dumps(dict(config,run=series,systems=cases)))
            (folder/"results.json").write_text(json.dumps([r for r in rows if r["system"] in cases]))
            for case in cases:
                shutil.copytree(self.folder/case,folder/case)
        self.command("report.py",[])
        folder = self.folder.parent/"comparison"
        with (folder/"all_scores.csv").open() as f:
            scores = list(csv.DictReader(f))
        self.assertEqual(len(scores), (7+2*3)*len(METHODS))
        for case in CASES:
            self.assertTrue(any(s["system"]==case for s in scores))
        self.assertIn("Deep OKHS",(folder/"REPORT.md").read_text())
        with Image.open(folder/"comparison.png") as im:
            im.verify()
        forecasts = folder/"linear"/"seed-41"/"forecasts.npz"
        with np.load(forecasts) as f:
            arrays = dict(f)
        np.savez(forecasts,**dict(arrays,methods=arrays["methods"][::-1]))
        with self.assertRaises(AssertionError):
            verify(folder)
        np.savez(forecasts,**arrays)
        path = folder/"results.json"
        corrupted = json.loads(path.read_text())
        corrupted[0]["mse"]["Deep OKHS"] += 1
        path.write_text(json.dumps(corrupted))
        with self.assertRaises(AssertionError):
            verify(folder)

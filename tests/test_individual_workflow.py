"""User workflows for physical forecasts, independent test data and report regeneration."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT/'src'
sys.path.insert(0, str(SRC))
from individual_modes import IndividualForecast
from individual_predict import load_model
from individual_report import read_series
from individual_trial import prepare, trial
from cheap_modes_trial import trial as trial_common


def cli(script, *args):
    return subprocess.run([sys.executable, str(SRC/script), *map(str,args)], text=True,
                          capture_output=True, timeout=90,
                          env={**os.environ,'MPLBACKEND':'Agg','OPENBLAS_NUM_THREADS':'1'})


class IndividualWorkflows(unittest.TestCase):
    def test_forecast_one_observable_from_four_coordinates(self):
        rng = np.random.default_rng(80)
        x = rng.normal(size=(60,4))
        rates = np.array([-.2,-.45,-1.2,-2.5])
        t = np.linspace(1,2,8)
        y = (x[:,None,:1]*np.exp(t[:,None]*rates[0])
             + x[:,None,2:3]*np.exp(t[:,None]*rates[2]))
        model = IndividualForecast.from_history(np.diag(rates),1,t,lambda x:x,x[:40],y[:40])
        model.tune(x[:40],y[:40],x[40:50],y[40:50])
        pairs,pred = model.forecast(x[50:])
        self.assertTrue(all(pair == (0,2) for pair in pairs))
        np.testing.assert_allclose(pred,y[50:],atol=1e-10)
        with self.assertRaises(ValueError):
            model.forecast([0.,1.])

    def test_incomplete_or_invalid_validation_targets_rejected_before_retune(self):
        model, x, y, _, _ = prepare('balanced_energy',18103,12100000)
        model.tune(x[0],y[0],x[1],y[1])
        reference = model.forecast(x[2][:2])
        for invalid in [y[1][:1],y[1][:,:1],y[1][:,:,:1],np.full_like(y[1],np.nan)]:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                model.tune(x[0],y[0],x[1],invalid)
        pairs, values = model.forecast(x[2][:2])
        self.assertEqual(pairs,reference[0])
        np.testing.assert_array_equal(values,reference[1])

    def test_trial_and_cli_forecast_only_from_physical_initial_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial('cubic_sensor',18103,12100000,root,'refined')
            artifact = root/'models/cubic_sensor/18103.npz'
            model,times,_ = load_model(artifact)
            with np.load(root/'cubic_sensor/18103.npz') as data:
                x0 = data['initial'][5]
                expected_pair = tuple(i for i in data['pair_ids'][data['selected'][5]] if i>=0)
            pairs,expected = model.forecast(x0)
            self.assertEqual(pairs,[expected_pair])
            proc = cli('individual_predict.py',artifact,*x0)
            self.assertEqual(proc.returncode,0,proc.stderr)
            metadata, header, *rows = proc.stdout.splitlines()
            self.assertIn('eigenvalues:',metadata)
            self.assertEqual(header,'time,y0,y1,y2,y3')
            table = np.array(list(csv.reader(rows)),dtype=float)
            np.testing.assert_allclose(table[:,0],times)
            np.testing.assert_allclose(table[:,1:],expected[0])

    def test_cli_rejects_nonfinite_and_incomplete_state(self):
        artifact = PROJECT/'results/individual-modes/confirmation/models/balanced_energy/18103.npz'
        for x0 in (['1','2'], ['0','1','nan','3']):
            proc = cli('individual_predict.py',artifact,*x0)
            self.assertEqual(proc.returncode,2)
            self.assertIn('4 finite physical coordinates',proc.stderr)
            self.assertNotIn('time,y',proc.stdout)

    def test_individual_experiment_encodes_only_initial_measurements(self):
        from select_space import raw_features
        with patch('select_space.raw_features', wraps=raw_features) as encode:
            model, x, _, _, _ = prepare('pendulum',41,12100000)
        self.assertEqual([call.args[0].shape[1] for call in encode.call_args_list], [1,1,1])
        expected = model.forecast(x[2][0])
        saved, _, _ = load_model(PROJECT/'results/individual-modes/confirmation/models/pendulum/41.npz')
        # Compare the same guide, independently of validation strategy.
        saved.rule = 'modal'
        pairs, values = saved.forecast(x[2][0])
        self.assertEqual(pairs, expected[0])
        np.testing.assert_allclose(values, expected[1])

    def test_hidden_future_changes_scores_but_never_selections(self):
        model,x,y,t,features = prepare('balanced_energy',18103,12100000)
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp)/key for key in ('real','altered')]
            for folder,hidden in zip(folders,(y[2],-2*y[2])):
                folder.mkdir()
                with patch('individual_trial.prepare',return_value=(model,x,[*y[:2],hidden],t,features)):
                    trial('balanced_energy',18103,12100000,folder,'refined')
            with np.load(folders[0]/'balanced_energy/18103.npz') as a, np.load(folders[1]/'balanced_energy/18103.npz') as b:
                for name in ['fixed','modal','selected']:
                    np.testing.assert_array_equal(a[name],b[name])
                self.assertFalse(np.allclose(a['mse'],b['mse']))

    def test_saved_report_regeneration_including_no_pair_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('confirmation','repeat'):
                shutil.copytree(PROJECT/'results/individual-modes'/name,root/name,
                                ignore=shutil.ignore_patterns('models'))
            # Real series can contain a model that always uses the common space.
            file = root/'confirmation/stuart_landau/53.npz'
            with np.load(file) as archive:
                state = dict(archive)
            state['selected'] = state['fixed'].copy()
            np.savez(file,**state)
            scores = root/'confirmation/scores.csv'
            with scores.open() as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if (r['case'],r['seed'])==('stuart_landau','53'):
                    r['selected'] = r['fixed']
            with scores.open('w') as f:
                writer = csv.DictWriter(f,rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            examples = root/'confirmation/stuart_landau/examples.npz'
            with np.load(examples) as archive:
                state = dict(archive)
            state['selected'] = state['fixed']
            np.savez(examples,**state)
            proc = cli('individual_report.py',root)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertIn('Независимый повтор',(root/'TABLES.md').read_text())
            for name in ('gain','two-forecasts','hard-cases','mode-switches'):
                self.assertEqual((root/(name+'.png')).read_bytes()[:8],b'\x89PNG\r\n\x1a\n')

    def test_zero_loss_ties_and_corrupted_oracle(self):
        with tempfile.TemporaryDirectory() as tmp, patch('individual_report.POOL',['test']):
            root = Path(tmp)
            (root/'test').mkdir()
            (root/'scores.csv').write_text('case,seed,candidates,fixed,selected,modal,oracle,full\n'
                                           'test,1,2,0,0,0,0,0\n')
            state = dict(mse=np.array([[0.,0.],[0.,1.]]), fixed=np.array([0,0]),
                         selected=np.array([1,0]), modal=np.array([1,0]),oracle=np.array([0,0]),
                         full=np.zeros(2))
            file = root/'test/1.npz'
            np.savez(file,**state)
            summaries, detail = read_series(root)
            np.testing.assert_array_equal(detail['test'],np.ones((2,5)))
            self.assertEqual(summaries['test']['oracle'],1.)
            state['oracle'][1] = 1
            np.savez(file,**state)
            with self.assertRaisesRegex(ValueError,'minimum'):
                read_series(root)

    def test_global_adaptive_selector_keeps_complex_plane(self):
        rows = trial_common('damped_pair',18100,7800000)
        adaptive = next(r for r in rows if r['rule']=='adaptive')
        self.assertEqual(adaptive['pair'],adaptive['oracle'])
        self.assertEqual(len(adaptive['pair'].split()),1)
        self.assertGreater(complex(adaptive['spectrum']).imag,0.)
        self.assertLessEqual(adaptive['deploy'],1.1*adaptive['minimum'])

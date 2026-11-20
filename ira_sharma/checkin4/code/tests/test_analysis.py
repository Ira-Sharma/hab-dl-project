"""CPU checks of pairing, statistical calculations and validation selections."""
import importlib.util,sys,unittest,itertools
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from src.statistics import sign_flip_p,holm
spec=importlib.util.spec_from_file_location('analysis',ROOT/'code/09_analyse_results.py');analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
class AnalysisChecks(unittest.TestCase):
 def test_exact_sign_flip_matches_enumeration(self):
  d=np.array([.03,-.01,.08,-.02,.005,.07]);signs=np.array(list(itertools.product([-1,1],repeat=len(d))));expected=np.mean(np.abs(signs@d)>=abs(d.sum())-1e-12);self.assertAlmostEqual(sign_flip_p(d),expected)
 def test_zero_effect(self):self.assertEqual(sign_flip_p([0,0,0]),1)
 def test_holm_uses_all_tests(self):np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
 def test_incomplete_triplet_excluded(self):
  rows=[dict(split='per_lake',condition='sparse0.001',lake='a',seed=1,method=m) for m in ['Baseline','H2','H3']]+[dict(split='per_lake',condition='sparse0.001',lake='b',seed=2,method='Baseline')]
  result=analysis.complete_blocks(pd.DataFrame(rows));self.assertEqual(len(result),3);self.assertEqual(set(result.lake),{'a'})
 def test_duplicate_run_rejected(self):
  row=dict(split='per_lake',condition='sparse0.001',lake='a',seed=1,method='Baseline')
  with self.assertRaises(ValueError):analysis.complete_blocks(pd.DataFrame([row,row]))
 def test_selected_weights(self):
  d=pd.read_csv(ROOT/'results/recomputed/chosen_weights.csv');got={(r.split,r.selected_for):r['lambda'] for _,r in d.iterrows()};self.assertEqual(got,{('per_lake','H2'):.3,('per_lake','H3'):.1,('yearwise','H2'):.3,('yearwise','H3'):.3,('leave_one_lake_out','H2'):.1,('leave_one_lake_out','H3'):3})
if __name__=='__main__':unittest.main()

"""挥拍级 SOM 测试，无需视频或参与者数据。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from tools.analysis.stroke_som import (apply_review, fit, group_distances, quality,
                                       stability, standardize, write_table)


class StrokeSomTests(unittest.TestCase):
    def test_review_filter_and_peak_identity(self):
        rows = [dict(pid='S10', block=1, video='v.mov', peak_frame=i, decision=d, qc=qc)
                for i, d, qc in [(1,'keep','通过'), (2,'pending','通过'), (3,'drop','通过'), (4,'keep','缺失')]]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'review.csv'
            write_table(path, rows)
            self.assertEqual([r['peak_frame'] for r in apply_review(rows,path)], [1,2])
            self.assertEqual([r['peak_frame'] for r in apply_review(rows,path,True)], [1])
            rows[0]['peak_frame'] = 99
            with self.assertRaises(ValueError):
                apply_review(rows,path)

    def test_boundary_and_validity(self):
        info = dict(times=np.arange(20)/60, speed=np.r_[0.,np.ones(18),0.], fps=60)
        s = dict(T1=0, T3=9, T4=19, peak_speed=1.)
        mask = np.ones(20, bool)
        self.assertFalse(quality(info,s,{'wrist':mask}))
        mask[9] = False
        self.assertIn('wrist',quality(info,s,{'wrist':mask}))
        info['speed'][0] = 1
        self.assertIn('速度边界不全',quality(info,s,{}))

    def test_distances(self):
        rows = group_distances(np.array([[0.],[2.],[4.],[6.]]), np.array(['a','a','b','b']))
        self.assertEqual([r['pairs'] for r in rows], [1,4,4,1])
        self.assertEqual([r['mean_distance'] for r in rows], [2,4,4,2])

    def test_training(self):
        x = np.random.default_rng(0).normal(size=(24,10))
        z, mu, sd = standardize(x)
        np.testing.assert_allclose(z*sd+mu,x,atol=1e-12)
        with self.assertRaises(ValueError):
            standardize(np.ones((10,3)))
        m, bm, weights, coords = fit(z,4,42,300)
        np.testing.assert_array_equal(bm,fit(z,4,42,300)[1])
        self.assertAlmostEqual(m['qe'],cdist(z,weights).min(1).mean())
        self.assertEqual(np.isclose(cdist(coords,coords),1).sum(1).max(),6)
        np.testing.assert_allclose(stability([bm,bm],coords),1)


if __name__ == '__main__':
    unittest.main()

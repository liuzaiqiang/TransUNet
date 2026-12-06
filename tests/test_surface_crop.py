import unittest
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from medical.metrics import metric

class SurfaceCropTest(unittest.TestCase):
    def test_exact_distances(self):
        rng=np.random.default_rng(42)
        for i in range(12):
            p=np.zeros((22,25,29),bool); g=p.copy()
            p[2:12,2:12,3:14]=rng.random((10,10,11))>.7
            g[8:17,8:20,9:19]=rng.random((9,12,10))>.5
            if i%2==0:p[0,0,0]=True
            for spacing in (None,(2.5,.8,1.3)):
                st=generate_binary_structure(3,1)
                ps=p^binary_erosion(p,structure=st,border_value=0)
                gs=g^binary_erosion(g,structure=st,border_value=0)
                a=distance_transform_edt(~gs,sampling=spacing)[ps]
                b=distance_transform_edt(~ps,sampling=spacing)[gs]
                got=metric(p,g,spacing=spacing)
                self.assertEqual(got['hd95'],float(np.percentile(np.concatenate([a,b]),95)))
                self.assertEqual(got['assd'],float((a.mean()+b.mean())/2))
                self.assertEqual(got['tp'],int((p&g).sum()))
        self.assertIsNone(metric(np.zeros((3,3,3)),np.zeros((3,3,3)))['hd95'])

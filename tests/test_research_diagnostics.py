import tempfile
import unittest
from pathlib import Path
import numpy as np
from medical.research_diagnostics import case_matrices, counts_from_matrix, region_fields, Confidence, Report
from medical.metrics import metric

class ResearchDiagnosticsTests(unittest.TestCase):
    def test_counts_and_surfaces(self):
        g=np.zeros((2,8,8),np.uint8);p=g.copy()
        g[:,2:5,2:5]=1;p[:,2:5,3:6]=1;p[0,7,7]=1
        m,sl=case_matrices(p,g,2)
        self.assertEqual(counts_from_matrix(m,1),(12,103,7,6))
        a=metric(p==1,g==1);b=metric(p==1,g==1,counts=counts_from_matrix(m,1),diagnostic=True)
        self.assertEqual(a,{k:v for k,v in b.items() if k!="surface_diagnostics"})
        self.assertTrue(0<=b["surface_diagnostics"]["nsd_boundary_voxel"]<=1)
        c=Confidence(2);c.add(p,g,np.full(p.shape,.95))
        self.assertEqual(c.fields(1)["high_confidence_fp_count"],7)
        with tempfile.TemporaryDirectory() as tmp:
            r=Report(tmp,"synthetic",["BG","target"])
            r.add_case("a",p,g,[b],(m,sl),c);r.finish()
            self.assertTrue((Path(tmp)/"research_diagnostics"/"per_slice_organ.csv").exists())
            self.assertTrue((Path(tmp)/"research_diagnostics"/"confusion_matrix_raw.csv").exists())
    def test_empty(self):
        self.assertIsNone(region_fields((0,10,0,0))["dice_unified"])
if __name__=="__main__":unittest.main()

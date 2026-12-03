"""Deployment regression tests; never substitutes synthetic output for scientific results."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import h5py
from medical.data import make_split, load_split, val_from_slices
from medical import visualize

class DeploymentTests(unittest.TestCase):
    def test_listed_slices_and_render(self):
        from matplotlib import pyplot as plt
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);ls=r/'lists/lists_Synapse';ls.mkdir(parents=True)
            (r/'train_npz').mkdir();(r/'test_vol_h5').mkdir();names=[]
            for case in ('case0001','case0002'):
                for i in range(4):
                    n=f'{case}_slice{i:03}';names.append(n)
                    np.savez(r/'train_npz'/(n+'.npz'),image=np.zeros((8,8),np.float32),label=np.ones((8,8),np.uint8))
            (ls/'train.txt').write_text('\n'.join(names));(ls/'test_vol.txt').write_text('case0003\n')
            with h5py.File(r/'test_vol_h5/case0003.npy.h5','w') as f:
                f['image']=np.zeros((4,8,8),np.float32);f['label']=np.ones((4,8,8),np.uint8)
            m=r/'split.json';make_split(r,m,1,2222);s=load_split(r,m)
            name,x,y=next(val_from_slices(r,s,r/'missing_raw',listed_only=True))
            self.assertEqual(x.shape,(4,8,8))
            self.assertNotIn(name,s['train_cases']);self.assertNotIn(name,s['test_cases'])
            def fake_overlay(im,masks,**kw):
                f,ax=plt.subplots();ax.imshow(im,cmap='gray');return f
            out=r/'predictions';visualize.save_masks(out,name,x,y,y,'Synapse')
            with patch.object(visualize,'check_overlay',return_value=fake_overlay):
                visualize.render_directory(out,'Synapse',1,2)
            self.assertEqual(len(list(out.glob('*.png'))),16)
            self.assertFalse(plt.get_fignums())
if __name__=='__main__':unittest.main()

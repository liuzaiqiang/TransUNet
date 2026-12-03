"""CPU synthetic integration with a clearly labelled stand-in, NOT TransUNet validation."""
import tempfile, unittest,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np,h5py,torch
from torch import nn
from medical import run
from medical.data import make_split,acdc_state
from medical.model import loss_parts
from medical.metrics import metric

class StandIn(nn.Module):
    def __init__(self,c):super().__init__();self.conv=nn.Conv2d(1,c['classes'],1)
    def forward(self,x):return self.conv(x)

class AdapterTests(unittest.TestCase):
    def test_loss_equivalence(self):
        torch.manual_seed(12);z=torch.randn(2,4,8,8,requires_grad=True);y=torch.randint(0,4,(2,8,8));a,ce,di=loss_parts(z,y,4);p=z.softmax(1)
        ref=sum(1-(2*(p[:,i]*(y==i)).sum()+1e-5)/(p[:,i].square().sum()+(y==i).sum()+1e-5) for i in range(4))/4
        torch.testing.assert_close(di,ref);a.backward();self.assertTrue(torch.isfinite(z.grad).all())
    def test_empty(self):
        p=np.zeros((4,4));g=p.copy();g[0,0]=1;r=metric(p,g);self.assertEqual(r['dice'],0);self.assertIsNone(r['hd95']);self.assertEqual(metric(g,p)['dice'],0);self.assertIsNone(metric(p,p)['dice']);self.assertEqual(metric(g,g)['hd95'],0)
    def test_flow(self):
        with tempfile.TemporaryDirectory() as td, patch.object(run,'build',StandIn), patch.object(run,'ROOT',Path(td)):
            t=Path(td);rng=np.random.default_rng(12)
            for kind in ('Synapse','ACDC'):
                r=t/kind; split=None;vd=None
                if kind=='Synapse':
                    ls=r/'lists/lists_Synapse';ls.mkdir(parents=True);(r/'train_npz').mkdir();(r/'test_vol_h5').mkdir();vd=r/'val_vol';vd.mkdir();train=[]
                    for patient in (1,2):
                        x=rng.random((2,32,32),dtype=np.float32);y=rng.integers(0,9,x.shape,dtype=np.uint8);case=f'case{patient:04d}'
                        for i in range(2):
                            n=f'{case}_slice{i:03d}';train.append(n);np.savez(r/'train_npz'/f'{n}.npz',image=x[i],label=y[i])
                        with h5py.File(vd/f'{case}.npy.h5','w') as f:f['image']=x;f['label']=y
                    (ls/'train.txt').write_text('\n'.join(train));(ls/'test_vol.txt').write_text('case0003\n')
                    with h5py.File(r/'test_vol_h5/case0003.npy.h5','w') as f:f['image']=x;f['label']=y
                    split=t/'split.json';make_split(r,split,1,2222)
                else:
                    ls=r/'lists_ACDC';ls.mkdir(parents=True)
                    for patient,phase in enumerate(('train','valid','test'),1):
                        (r/phase).mkdir();x=rng.random((2,32,32),dtype=np.float32);y=rng.integers(0,4,x.shape,dtype=np.uint8);names=[]
                        if phase=='test':
                            name=f'case_{patient:03d}_volume_ED';np.savez(r/phase/f'{name}.npz',img=x,label=y);names=[name]
                        else:
                            for i in range(2):
                                name=f'case_{patient:03d}_sliceED_{i}';np.savez(r/phase/f'{name}.npz',img=x[i],label=y[i]);names.append(name)
                        (ls/f'{phase}.txt').write_text('\n'.join(names))
                out=t/f'{kind}_train';a=SimpleNamespace(dataset=kind,data_root=str(r),split=str(split) if split else None,val_volume_dir=str(vd) if vd else None,raw_img_dir=None,label_map_source=None,pretrained=None,out=str(out),size=32,batch=2,lr=None,seed=1234,workers=0,device='cpu',topn=1,amp=False,smoke=True,random_init=True,max_batches=2,epochs=None,iterations=None)
                run.train(a);ckpt=out/json.loads((out/'best.json').read_text())['checkpoint'];q=torch.load(ckpt,weights_only=True);self.assertEqual(json.loads((out/'history.json').read_text())[-1]['iteration'],2);self.assertEqual(q['config']['dataset'],kind)
                b=SimpleNamespace(dataset=kind,checkpoint=str(ckpt),out=str(t/f'{kind}_eval'),device='cpu',phase='val',limit=0,overlay=False);run.test(b)
                self.assertTrue((Path(b.out)/'metrics.csv').exists());self.assertTrue(list((Path(b.out)/'predictions').glob('*.npz')))
                b.phase='test';b.out=str(t/f'{kind}_test');
                with self.assertRaises(ValueError):run.test(b)
                # Exercise test inference with the synthetic data directly; cannot turn smoke into formal result.
                m=StandIn(q['config']);m.load_state_dict(q['model'],strict=True);s,_=run.state(q['config']);rr=run.evaluate(m,q['config'],s,torch.device('cpu'),'test');self.assertEqual(rr['phase'],'test')
if __name__=='__main__':unittest.main()

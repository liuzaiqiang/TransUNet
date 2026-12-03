import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from medical.experiment_paths import training_spec, parameter_parts, training_path, test_path, training_log_name

class ExperimentPathsTests(unittest.TestCase):
    def args(self, **kw):
        d=dict(dataset='Synapse',size=224,batch=6,lr=None,seed=1234,amp=False,smoke=False,max_batches=0,epochs=None,iterations=None,output_root=None)
        d.update(kw)
        return SimpleNamespace(**d)

    def test_default_and_overrides(self):
        self.assertEqual(parameter_parts(self.args()), ('Synapse','model_R50-ViT-B_16','img_224','batch_6','iters_14000','lr_0.0025','seed_1234','amp_0'))
        self.assertIn('iters_20000',parameter_parts(self.args(dataset='ACDC')))
        self.assertIn('epochs_150',parameter_parts(self.args(epochs=150)))
        self.assertIn('lr_0.001',parameter_parts(self.args(lr=.001)))
        self.assertIn('amp_1',parameter_parts(self.args(amp=True)))
        self.assertIn('smoke_iters_2',parameter_parts(self.args(smoke=True,max_batches=2)))
        for kw in ({'epochs':0},{'iterations':0},{'lr':float('nan')},{'epochs':1,'iterations':2}):
            with self.assertRaises(ValueError):training_spec(self.args(**kw))

    def test_locations(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);a=self.args()
            p=training_path(a,r)
            self.assertEqual(p.parent,training_path(a,r).parent)
            self.assertNotEqual(p,training_path(a,r))
            self.assertFalse(p.exists())
            self.assertEqual(p.relative_to(r).parts[0],'model_pth')
            self.assertEqual(training_path(self.args(smoke=True,max_batches=2),r).relative_to(r).parts[0],'smoke_runs')
            self.assertEqual(training_path(self.args(output_root=r/'custom'/'Synapse'),r).relative_to(r).parts[:2],('custom','Synapse'))
            self.assertEqual(test_path(p/'best.pth','test').parent,p/'test_results')
            self.assertEqual(test_path(p/'best.pth','val',r/'custom_test').parent,r/'custom_test')
            c=dict(dataset='Synapse',model='R50-ViT-B_16',size=224,batch=6,budget_kind='iters',budget_value=14000,lr=.0025,seed=1234,amp=False)
            self.assertEqual(training_log_name(c,'abc'),'train_Synapse_model_R50-ViT-B_16_img_224_batch_6_iters_14000_lr_0.0025_seed_1234_amp_0_abc.log')

if __name__=='__main__':unittest.main()

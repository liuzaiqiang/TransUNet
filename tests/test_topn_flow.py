"""CPU regression: controlled Dice values, actual runner and checkpoint I/O, not real model accuracy."""
import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset
from medical import run

class StandIn(nn.Module):
    def __init__(self,c):
        super().__init__();self.conv=nn.Conv2d(1,c['classes'],1)
    def forward(self,x):return self.conv(x)

class TopNFlowTests(unittest.TestCase):
    def exercise(self,dataset,enabled,threshold,expected,retained,save_last=0):
        # Epoch 4 ties the tail, epoch 6 ties the updated tail. Neither qualifies.
        scores=[.50,.80,.81,.80,.83,.81]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);out=root/'train';pre=root/'fake.npz';pre.touch()
            k=9 if dataset=='Synapse' else 4
            ds=TensorDataset(torch.zeros(2,1,8,8),torch.ones(2,8,8,dtype=torch.long))
            state={'train_slices':['sample'],'train_cases':list(range(18)),'test_cases':list(range(12)),'source_hashes':{},'train':[]}
            calls=[];epoch=[0]
            def evaluate(m,c,s,d,phase,out=None,limit=0,overlay=False,surface=True,**kw):
                if out is not None:return {}
                if not surface:
                    epoch[0]+=1;calls.append(('basic',epoch[0],phase,limit))
                    return {'dice':scores[epoch[0]-1],'iou':.4,'phase':phase,'by_organ':{n:{'dice':scores[epoch[0]-1]} for n in (run.NAMES if dataset=='Synapse' else run.ACDC_NAMES)[1:]}}
                calls.append(('full',epoch[0],phase,limit))
                # Deliberately reverse test quality relative to ranking Dice.
                return dict(dice=1-scores[epoch[0]-1],hd95=float(epoch[0]),iou=.2,assd=2.,hd95_n=3,dice_n=4,
                            by_case={str(i):{} for i in range(12)},by_organ={n:{'dice':.75} for n in run.NAMES[1:]},slices=4,distance_unit='voxel_grid',case_class_metrics=[])
            for name,value in [('ROOT',root),('state',lambda c:(state,'test-fingerprint')),
                               ('cases',lambda *a:[('val',np.zeros((1,8,8)),np.zeros((1,8,8)))]),
                               ('Training',lambda *a:ds),('ACDCTraining',lambda *a:ds),('build',StandIn),
                               ('load_pretrained',lambda *a:{'mock':True}),('evaluate',evaluate)]:
                stack.enter_context(patch.object(run,name,value))
            a=SimpleNamespace(dataset=dataset,data_root=str(root),split=None,val_volume_dir=None,raw_img_dir=None,
                 pretrained=str(pre),out=str(out),size=8,batch=2,lr=.01,
                 seed=1234,workers=0,device='cpu',topn=2,topn_enabled=enabled,topn_dice_threshold=threshold,
                 amp=False,smoke=False,random_init=False,max_batches=0,epochs=6,iterations=None,save_last=save_last)
            run.train(a)
            saved=json.loads((out/'config.json').read_text())
            self.assertEqual(saved['launch_arguments']['seed'],1234)
            self.assertEqual(saved['runtime']['device'],'cpu')
            self.assertEqual(saved['runtime']['torch'],str(torch.__version__))
            self.assertIn('git_tracked_dirty',saved['runtime'])
            self.assertIn('packages',saved['runtime'])
            for weight in out.glob('*.pth'):
                q=torch.load(weight,map_location='cpu',weights_only=True)
                self.assertEqual(q['config'],saved)
            train_log=Path(saved['log_file']).read_text()
            self.assertIn('[CONFIG] runtime=',train_log)
            self.assertEqual(train_log.count('[FILE_LOAD_OK] kind=PRETRAINED'),1)
            self.assertIn('[FILE_CHECK_OK] kind=DATASET_INDEX',train_log)
            self.assertEqual([e for t,e,p,l in calls if t=='basic'],list(range(1,7)))
            all_full = expected if enabled or dataset=='ACDC' else [1,2,3,5]
            if dataset=='Synapse' and save_last and 6 not in all_full:all_full=[*all_full,6]
            self.assertEqual([e for t,e,p,l in calls if t=='full'],all_full)
            self.assertTrue(all(p=='test' and l==0 for t,e,p,l in calls if t=='full'))
            if dataset=='ACDC':
                self.assertEqual(expected,[])
                self.assertFalse(list(out.glob('topn*')))
                self.assertFalse((out/'evaluation_summary.json').exists())
                self.assertEqual({p.name for p in out.glob('*.pth')},{'best.pth'})
                best=json.loads((out/'best.json').read_text())
                self.assertEqual(best['epoch'],5)
                q=torch.load(out/'best.pth',map_location='cpu',weights_only=True)
                self.assertNotIn('topn',q['config'])
                self.assertNotIn('save_last',q['config'])
                self.assertFalse((out/'last.json').exists())
                self.assertNotIn('topn_entry',q)
                return
            board=json.loads((out/'topn.json').read_text())
            self.assertEqual([e['epoch'] for e in board],retained)
            actual={p.name for p in out.glob('*.pth')}
            last_name=json.loads((out/'last.json').read_text())['checkpoint'] if save_last else None
            self.assertEqual(actual,{e['checkpoint'] for e in board}|({last_name} if save_last else set()))
            self.assertTrue(all('_Aorta75.00_GB75.00_KL75.00_KR75.00_Liver75.00_PC75.00_SP75.00_SM75.00.pth' in n for n in actual))
            self.assertEqual(json.loads((out/'config.json').read_text())['save_last'],save_last)
            self.assertEqual(json.loads((out/'evaluation_summary.json').read_text())['full_count'],len(expected))
            self.assertEqual(bool(list(out.glob('last_epoch_*.pth'))),bool(save_last))
            self.assertEqual((out/'last.json').exists(),bool(save_last))
            if save_last:
                q=torch.load(out/last_name,map_location='cpu',weights_only=True)
                self.assertEqual((q['epoch'],q['iteration'],q['val_dice']),(6,6,.81))
                self.assertEqual(q['config']['save_last'],1)
                self.assertTrue(last_name.startswith('last_epoch_006_'))
                b=SimpleNamespace(dataset=dataset,checkpoint=str(out/last_name),out=str(root/'last_eval'),
                                  device='cpu',phase='test',limit=0,overlay=False)
                run.test(b)
                self.assertEqual(json.loads((Path(b.out)/'test_config.json').read_text())['epoch'],6)
            if expected:
                history=[json.loads(l) for l in (out/'topn_history.jsonl').read_text().splitlines()]
                self.assertEqual([e['epoch'] for e in history],expected)
                self.assertEqual(len(history),len(expected))
                for e in board:
                    q=torch.load(out/e['checkpoint'],map_location='cpu',weights_only=True)
                    self.assertEqual(q['topn_entry']['full_hd95'],float(e['epoch']))
                # Explicitly testing the non-best retained checkpoint must work.
                b=SimpleNamespace(dataset=dataset,checkpoint=str(out/board[-1]['checkpoint']),out=str(root/'eval'),
                                  device='cpu',phase='test',limit=0,overlay=False)
                run.test(b);test_config=json.loads((Path(b.out)/'test_config.json').read_text())
                self.assertEqual(test_config['test_arguments']['checkpoint'],b.checkpoint)
                self.assertEqual(test_config['test_runtime']['device'],'cpu')
                self.assertEqual(test_config['config']['runtime'],saved['runtime'])
                test_log=(Path(b.out)/'test.log').read_text()
                self.assertIn('[FILE_LOAD_OK] kind=CHECKPOINT path=',test_log)
                self.assertIn('[FILE_LOAD_OK] kind=CHECKPOINT_MODEL_STRICT',test_log)
                self.assertIn('[FILE_LOAD_OK] kind=CHECKPOINT_INDEX',test_log)
            elif board:
                self.assertTrue(board[0]['checkpoint'].startswith('best_epoch_005_'))
            else:
                self.assertFalse((out/'best.json').exists())

    def test_synapse_online(self):self.exercise('Synapse',1,79,[2,3,5],[5,3])
    def test_acdc_ignores_topn(self):self.exercise('ACDC',1,79,[],[5],save_last=1)
    def test_disabled(self):self.exercise('Synapse',0,99,[],[5])
    def test_empty_board(self):self.exercise('Synapse',1,99,[],[])
    def test_last_with_full_board(self):self.exercise('Synapse',1,79,[2,3,5],[5,3],save_last=1)
    def test_last_with_empty_board(self):self.exercise('Synapse',1,99,[],[],save_last=1)
    def test_last_with_topn_disabled(self):self.exercise('Synapse',0,99,[],[5],save_last=1)

if __name__=='__main__':unittest.main()

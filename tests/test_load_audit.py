"""Read actual small input files; exercise worker logging without GPU training."""
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from medical import data,run,visualize
from medical.load_audit import reset_load_audit

class LoadAuditTests(unittest.TestCase):
    def setUp(self):
        reset_load_audit()

    def test_read_success_once_and_failure_after_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'sample.npz'
            np.savez(p,image=np.zeros((8,8)),label=np.zeros((8,8)))
            with self.assertLogs(level='INFO') as logs:
                data.npz_read(p);data.npz_read(p)
                p.write_bytes(b'broken')
                with self.assertRaises(Exception):data.npz_read(p)
            self.assertEqual(sum('[FILE_LOAD_OK]' in line for line in logs.output),1)
            self.assertTrue(any('[FILE_LOAD_FAILED]' in line and str(p) in line for line in logs.output))

    def test_list_and_h5_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'train.txt';p.write_text('case0001_slice000\n')
            q=Path(tmp)/'case0001.npy.h5'
            with h5py.File(q,'w') as f:
                f['image']=np.zeros((2,8,8));f['label']=np.zeros((2,8,8))
            with self.assertLogs(level='INFO') as logs:
                for _ in range(3):data.read_list(p);data.h5_read(q)
            self.assertEqual(sum('[FILE_LOAD_OK]' in line for line in logs.output),2)

    def test_workers_log_first_pass_only(self):
        for kind in ('Synapse','ACDC'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);names=[f'slice{i}' for i in range(6)]
                for name in names:
                    np.savez(root/(name+'.npz'),**{'image' if kind=='Synapse' else 'img':np.zeros((8,8)),'label':np.zeros((8,8))})
                ds=(data.Training(kind,root,names,8,False) if kind=='Synapse' else
                    data.ACDCTraining([('case',i,str(root/(n+'.npz'))) for i,n in enumerate(names)],8))
                ds.load_log_file=str(root/'load.log')
                logger=logging.getLogger();old_handlers=logger.handlers[:];old_level=logger.level
                handler=logging.FileHandler(ds.load_log_file,encoding='utf8')
                logger.handlers=[handler];logger.setLevel(logging.INFO)
                try:
                    loader=DataLoader(ds,batch_size=2,shuffle=True,num_workers=2,worker_init_fn=run.worker_seed)
                    for epoch in (1,2):
                        ds.report_loads=(epoch==1)
                        self.assertEqual(sum(len(x) for x,y in loader),6)
                finally:
                    handler.close();logger.handlers=old_handlers;logger.setLevel(old_level)
                lines=(root/'load.log').read_text().splitlines()
                for name in names:
                    self.assertEqual(sum('[FILE_LOAD_OK]' in l and l.endswith('/'+name+'.npz') for l in lines),1)

    def test_prediction_read_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);x=np.zeros((2,8,8));p=root/'prediction.npz'
            np.savez(p,image=x,gt=x,prediction=x)
            with patch.object(visualize,'check_overlay'),patch.object(visualize,'render_case'),self.assertLogs(level='INFO') as logs:
                visualize.render_directory(root,'Synapse');visualize.render_directory(root,'Synapse')
            self.assertEqual(sum('[FILE_LOAD_OK] kind=PREDICTION_NPZ' in l for l in logs.output),1)

    def test_corrupt_checkpoint_is_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'bad.pth';p.write_bytes(b'broken');out=root/'test'
            a=SimpleNamespace(dataset='Synapse',checkpoint=str(p),out=str(out),device='cpu',phase='test',limit=0,overlay=False)
            with self.assertRaises(Exception):run.test(a)
            log=(out/'test.log').read_text()
            self.assertIn('[FILE_LOAD_FAILED] kind=CHECKPOINT',log)
            self.assertNotIn('[FILE_LOAD_OK] kind=CHECKPOINT',log)

if __name__=='__main__':unittest.main()

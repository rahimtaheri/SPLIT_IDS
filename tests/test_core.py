import tempfile
import unittest
from pathlib import Path
import copy
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.metrics import pairwise_distances
from split_ids.metrics import binary_metrics, pool_metrics
from split_ids.attacks import select_labels, adaptive_ratio, perturb_features, per_sample_bce
from split_ids.defence import densout
from split_ids.models import ClientModel, ServerModel
from split_ids.training import SplitServer, seed_all
from split_ids.reporting import holm
from split_ids.config import load_config, validate_config
from split_ids.data import prepare_data


class MathematicalTests(unittest.TestCase):
    def test_metrics_against_independent_library(self):
        y = np.array([1,1,1,1,1,0,0,0,0,0])
        p = np.array([.9,.8,.7,.2,.1,.8,.1,.2,.3,.4])
        m = binary_metrics(y,p)
        self.assertEqual((m['tp'],m['tn'],m['fp'],m['fn']),(3,4,1,2))
        self.assertAlmostEqual(m['accuracy'],accuracy_score(y,p>=.5))
        self.assertAlmostEqual(m['f1'],f1_score(y,p>=.5))
        self.assertAlmostEqual(m['balanced_accuracy'],balanced_accuracy_score(y,p>=.5))
        self.assertEqual(pool_metrics([binary_metrics(y[:4],p[:4]),binary_metrics(y[4:],p[4:])]),m)

    def test_high_loss_selection_and_no_toggle(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.9,.2,.8]);rng=np.random.default_rng(1)
        new,idx,loss=select_labels(y,p,.5,'clp',rng)
        self.assertEqual(set(idx),{1,2})
        np.testing.assert_array_equal(new,[0,1,0,1])
        again,_,_=select_labels(y,p,.5,'clp',rng)
        np.testing.assert_array_equal(again,new)
        np.testing.assert_array_equal(y,[0,0,1,1])
        self.assertTrue(np.isfinite(per_sample_bce(np.array([0,1]),np.array([1.,0.]))).all())

    def test_adaptive_and_hybrid_bounds(self):
        self.assertAlmostEqual(adaptive_ratio(.2,.8,.7),.25)
        self.assertAlmostEqual(adaptive_ratio(.3,.8,.7),.3)
        self.assertAlmostEqual(adaptive_ratio(.1,.6,.7),.1)
        x=np.full((20,4),.5,dtype=np.float32);sel=np.array([1,3,5])
        z=perturb_features(x,sel,.05,np.random.default_rng(2),True)
        self.assertLessEqual(float(abs(z-x).max()),.050001)
        np.testing.assert_array_equal(z[[0,2,4]],x[[0,2,4]])

    def test_lof_against_equations_4_to_6(self):
        x=np.random.default_rng(4).normal(size=(40,3)).astype(np.float32);k=5
        keep,scores,_=densout(x,k,.5)
        d=pairwise_distances(x).astype(float);np.fill_diagonal(d,np.inf)
        neighbours=np.argsort(d,axis=1)[:,:k]
        kth=np.take_along_axis(d,neighbours,axis=1)[:,-1]
        reach=np.maximum(kth[neighbours],np.take_along_axis(d,neighbours,axis=1))
        lrd=1/(reach.mean(axis=1)+1e-10)
        reference=(lrd[neighbours]/lrd[:,None]).mean(axis=1)
        np.testing.assert_allclose(scores,reference,rtol=2e-6)
        np.testing.assert_array_equal(keep,scores<=1.5)

    def test_split_gradient_and_adam_equal_unsplit(self):
        torch.set_num_threads(1);seed_all(7)
        client=ClientModel(6);server=SplitServer(.001)
        reference_client=copy.deepcopy(client);reference_server=copy.deepcopy(server.model)
        opt_client=torch.optim.Adam(client.parameters(),lr=.001)
        opt_ref=torch.optim.Adam(list(reference_client.parameters())+list(reference_server.parameters()),lr=.001)
        for _ in range(2):
            x=torch.randn(7,6);y=torch.randint(0,2,(7,)).float()
            opt_client.zero_grad();z=client(x)
            _,grad,_=server.handle(z.detach().numpy(),y.numpy(),train=True)
            z.backward(torch.from_numpy(grad));opt_client.step()
            opt_ref.zero_grad();loss=torch.nn.functional.binary_cross_entropy(reference_server(reference_client(x)),y)
            loss.backward();opt_ref.step()
        for a,b in zip(list(client.parameters())+list(server.model.parameters()),list(reference_client.parameters())+list(reference_server.parameters())):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)

    def test_holm(self):
        np.testing.assert_allclose(holm([.01,.03,.2]),[.03,.06,.2])

    def test_paper_config_refuses_missing_settings(self):
        c=load_config('configs/paper_CIC2017_Bot.yaml')
        with self.assertRaisesRegex(ValueError,'Resolve these settings'):
            validate_config(c)

    def test_train_only_scaling_smote_and_manifest(self):
        c=load_config('configs/demo_no_attack.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            clients,audit=prepare_data(c,11,tmp)
            import pandas as pd
            manifest=pd.read_csv(Path(tmp)/'split_manifest.csv')
            self.assertFalse(manifest.source_row_id.duplicated().any())
            for cid,d in enumerate(clients):
                self.assertFalse(set(d.val_ids)&set(d.test_ids))
                self.assertFalse(set(d.train_ids)&(set(d.val_ids)|set(d.test_ids)))
                self.assertEqual(sum(audit['clients'][cid]['test'].values()),len(d.y_test))
                self.assertEqual(np.sum(d.y_train==0),np.sum(d.y_train==1))
                self.assertTrue(np.all((d.x_train>=-1e-6)&(d.x_train<=1+1e-6)))
                self.assertFalse(any(v.startswith('smote') for v in d.val_ids))
            # Recompute a scaler directly from original TRAIN rows and compare the saved extrema.
            import json
            frame=pd.read_csv(c['data']['csv']);features=audit['features']
            for cid in range(len(clients)):
                train=manifest[(manifest.client_id==cid)&(manifest.split=='train')].source_row_id
                scaler=json.loads((Path(tmp)/f'scaler_{cid:02d}.json').read_text())
                np.testing.assert_allclose(scaler['data_min'],frame.loc[train,features].min().to_numpy(),rtol=1e-6)

    def test_flower_record_roundtrip(self):
        from split_ids.transport import FlowerRecordTransport
        t=FlowerRecordTransport()
        a=np.arange(12,dtype=np.float32).reshape(3,4)
        result=t.exchange({'activations':a,'labels':np.array([0,1,0],dtype=np.float32)})
        np.testing.assert_array_equal(a,result['activations'])
        self.assertEqual(set(result),{'activations','labels'})


if __name__=='__main__':
    unittest.main()

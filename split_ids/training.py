"""Sequential split training with independent front ends and a shared back end."""
import copy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import random
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from .models import ClientModel, ServerModel
from .metrics import binary_metrics, pool_metrics
from .attacks import select_labels, adaptive_ratio, perturb_features
from .defence import densout
from .transport import make_transport
from .config import dump_json


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class SplitServer:
    """Receives only cut-layer activations and training labels, never raw features."""
    def __init__(self, lr, weight_decay=0.0):
        self.model = ServerModel()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.loss = nn.BCELoss()

    def handle(self, activation, labels=None, train=False):
        self.model.train(train)
        z = torch.tensor(activation, dtype=torch.float32, requires_grad=train)
        if train:
            self.optimizer.zero_grad(set_to_none=True)
            p = self.model(z)
            y = torch.as_tensor(labels, dtype=torch.float32)
            loss = self.loss(p, y)
            loss.backward()
            grad = z.grad.detach().numpy().copy()
            self.optimizer.step()
            return p.detach().numpy(), grad, float(loss.item())
        with torch.no_grad():
            return self.model(z).numpy(), None, None


@dataclass
class TrainState:
    x: np.ndarray
    clean_y: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    keep: np.ndarray
    gamma: float
    previous_mean: float | None = None
    selected: np.ndarray | None = None


class SplitTrainer:
    def __init__(self, cfg, data, seed, out):
        seed_all(seed)
        self.cfg, self.data, self.seed = cfg, data, seed
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.transport = make_transport(cfg['runtime']['transport'])
        self.server = SplitServer(cfg['training']['learning_rate'], cfg['training']['weight_decay'])
        dim = data[0].x_train.shape[1]
        first = ClientModel(dim)
        self.clients = [copy.deepcopy(first) if cfg['training']['identical_initial_clients']
                        else ClientModel(dim) for _ in data]
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=cfg['training']['learning_rate'], weight_decay=cfg['training']['weight_decay'])
                           for m in self.clients]
        self.order_rng = np.random.default_rng(seed + 80001)
        self.batch_rng = [np.random.default_rng(seed + 90001 + cid) for cid in range(len(data))]
        self.attack_rng = [np.random.default_rng(seed + 100001 + cid) for cid in range(len(data))]
        atk = cfg['attack']
        count = atk['compromised_clients']
        if atk['selection'] == 'random':
            self.compromised = set(np.random.default_rng(seed + 110001).choice(len(data), count, replace=False).tolist())
        else:
            self.compromised = set(range(count))
        self.states = [TrainState(d.x_train.copy(), d.y_train.copy(), d.y_train.copy(),
                                 d.train_ids.copy(), np.ones(len(d.y_train), dtype=bool), atk['gamma']) for d in data]
        self.events, self.history = [], []
        self.filter_seconds = 0.
        self.training_seconds = 0.
        self.initialised_attack = False
        self.initialised_filter = False
        self.server_steps = 0

    def probabilities(self, cid, x):
        model = self.clients[cid]
        model.eval()
        values = []
        with torch.no_grad():
            for start in range(0, len(x), self.cfg['training']['batch_size']):
                z = model(torch.as_tensor(x[start:start + self.cfg['training']['batch_size']], dtype=torch.float32))
                request = self.transport.exchange({'activations': z.numpy()})
                p, _, _ = self.server.handle(request['activations'])
                values.append(self.transport.exchange({'probabilities': p})['probabilities'])
        return np.concatenate(values)

    def filter_states(self, epoch):
        for cid, st in enumerate(self.states):
            keep, scores, seconds = densout(st.x, self.cfg['defence']['k'], self.cfg['defence']['delta'])
            st.keep = keep
            self.filter_seconds += seconds
            np.savez_compressed(self.out / f'filter_client_{cid:02d}.npz', scores=scores,
                                keep=keep, sample_ids=st.ids)
            self.events.append(dict(kind='densout', epoch=epoch, client=cid, samples=len(keep),
                                    removed=int((~keep).sum()), seconds=seconds))
        self.initialised_filter = True

    def initialise_or_update_attack(self, epoch):
        atk, de = self.cfg['attack'], self.cfg['defence']
        mode = atk['mode']
        if epoch < atk['start_epoch']:
            return
        if not self.initialised_filter and de['enabled'] and de['timing'] == 'after_smote_before_attack':
            self.filter_states(epoch)
        update = not self.initialised_attack or mode == 'adaptive' and (epoch - atk['start_epoch']) % atk['interval'] == 0
        if mode != 'none' and update:
            # No model update occurs between clients' loss measurements at this selection event.
            for cid in sorted(self.compromised):
                st = self.states[cid]
                clean_x = self.data[cid].x_train
                probability = self.probabilities(cid, clean_x)
                labels, selected, losses = select_labels(st.clean_y, probability, st.gamma, mode, self.attack_rng[cid])
                if mode == 'adaptive':
                    st.gamma = adaptive_ratio(st.gamma, float(losses.mean()), st.previous_mean,
                                              atk['eta'], atk['gamma_min'], atk['gamma_max'])
                    labels, selected, losses = select_labels(st.clean_y, probability, st.gamma, mode, self.attack_rng[cid])
                    st.previous_mean = float(losses.mean())
                st.labels, st.selected = labels, selected
                st.x = perturb_features(clean_x, selected, atk['epsilon'], self.attack_rng[cid], atk['clip_features']) if mode == 'hybrid' else clean_x.copy()
                event = dict(kind=mode, epoch=epoch, client=cid, gamma=st.gamma,
                             selected=len(selected), mean_clean_label_loss=float(losses.mean()))
                self.events.append(event)
                np.savez_compressed(self.out / f'poison_epoch_{epoch:03d}_client_{cid:02d}.npz',
                    selected=selected, selected_ids=st.ids[selected], loss=losses, labels=labels,
                    gamma=np.array(st.gamma))
            self.initialised_attack = True
        if not self.initialised_filter and de['enabled']:
            self.filter_states(epoch)

    def evaluate(self, split, save=False):
        all_metrics, tables, all_y, all_p = [], [], [], []
        total_loss, samples = 0., 0
        for cid, d in enumerate(self.data):
            x, y, ids = (d.x_val, d.y_val, d.val_ids) if split == 'validation' else (d.x_test, d.y_test, d.test_ids)
            p = self.probabilities(cid, x)
            m = binary_metrics(y, p, self.cfg['training']['threshold'])
            all_metrics.append(m)
            tables.append(dict(client=str(cid), **m))
            all_y.append(y)
            all_p.append(p)
            # Use torch BCE for validation, consistent with the training criterion.
            total_loss += float(nn.functional.binary_cross_entropy(torch.tensor(p), torch.tensor(y, dtype=torch.float32), reduction='sum'))
            samples += len(y)
            if save:
                pd.DataFrame(dict(source_row_id=ids, y_true=y, probability=p,
                    y_pred=(p >= self.cfg['training']['threshold']).astype(int))).to_csv(self.out / f'{split}_client_{cid:02d}.csv', index=False)
        pooled = pool_metrics(all_metrics)
        # Audit count pooling against direct concatenation of predictions.
        if pooled != binary_metrics(np.concatenate(all_y), np.concatenate(all_p), self.cfg['training']['threshold']):
            raise AssertionError('Pooled confusion matrix differs from direct evaluation.')
        tables.append(dict(client='server', **pooled))
        if save:
            pd.DataFrame(tables).to_csv(self.out / f'{split}_metrics.csv', index=False)
        return pooled, total_loss / samples, tables

    def snapshot(self, epoch, validation_loss):
        return dict(epoch=epoch, validation_loss=validation_loss,
                    server=copy.deepcopy(self.server.model.state_dict()),
                    server_optimizer=copy.deepcopy(self.server.optimizer.state_dict()),
                    clients=[copy.deepcopy(m.state_dict()) for m in self.clients],
                    client_optimizers=[copy.deepcopy(o.state_dict()) for o in self.optimizers],
                    config=copy.deepcopy(self.cfg), seed=self.seed,
                    compromised_clients=sorted(self.compromised))

    def restore(self, checkpoint):
        self.server.model.load_state_dict(checkpoint['server'])
        self.server.optimizer.load_state_dict(checkpoint['server_optimizer'])
        for model, optimizer, state, opt in zip(self.clients, self.optimizers, checkpoint['clients'], checkpoint['client_optimizers']):
            model.load_state_dict(state)
            optimizer.load_state_dict(opt)

    def fit(self):
        cfg = self.cfg
        best_loss, best, patience = float('inf'), None, 0
        start = perf_counter()
        for epoch in range(cfg['training']['epochs']):
            self.initialise_or_update_attack(epoch)
            order = np.arange(len(self.clients))
            if cfg['training']['client_order'] == 'random_each_epoch':
                order = self.order_rng.permutation(order)
            summed_loss, seen = 0., 0
            for cid in order:
                cid = int(cid)
                model, optimizer, st = self.clients[cid], self.optimizers[cid], self.states[cid]
                model.train()
                active = self.batch_rng[cid].permutation(np.flatnonzero(st.keep))
                bs = cfg['training']['batch_size']
                for offset in range(0, len(active), bs):
                    ix = active[offset:offset + bs]
                    optimizer.zero_grad(set_to_none=True)
                    z = model(torch.as_tensor(st.x[ix], dtype=torch.float32))
                    request = self.transport.exchange({'activations': z.detach().numpy(), 'labels': st.labels[ix].astype(np.float32)})
                    _, grad, loss = self.server.handle(request['activations'], request['labels'], train=True)
                    response = self.transport.exchange({'gradients': grad})
                    z.backward(torch.from_numpy(response['gradients']))
                    optimizer.step()
                    self.server_steps += 1
                    summed_loss += loss * len(ix)
                    seen += len(ix)
            _, val_loss, _ = self.evaluate('validation')
            if not np.isfinite(val_loss):
                raise FloatingPointError('Non-finite validation loss.')
            self.history.append(dict(epoch=epoch + 1, train_bce=summed_loss / seen,
                                     validation_bce=val_loss, server_steps=self.server_steps))
            print(f"{cfg['dataset']} seed={self.seed} epoch={epoch+1} val_bce={val_loss:.6f}", flush=True)
            if val_loss < best_loss:
                best_loss, patience = val_loss, 0
                best = self.snapshot(epoch + 1, val_loss)
            else:
                patience += 1
            if psutil.Process().memory_info().rss > cfg['runtime']['rss_limit_gb'] * 1024 ** 3:
                raise MemoryError('Process RSS exceeded configured memory budget. No result is published.')
            if patience >= cfg['training']['patience']:
                break
        self.training_seconds = perf_counter() - start
        if cfg['attack']['mode'] != 'none' and not self.initialised_attack:
            raise ValueError('Early stopping occurred before the configured attack began.')
        self.restore(best)
        torch.save(best, self.out / 'best_checkpoint.pt')
        metrics, _, _ = self.evaluate('test', save=True)
        pd.DataFrame(self.history).to_csv(self.out / 'learning_curve.csv', index=False)
        dump_json(self.out / 'events.json', self.events)
        summary = dict(dataset=cfg['dataset'], seed=self.seed, attack=cfg['attack']['mode'],
            defence=bool(cfg['defence']['enabled']), compromised_clients=sorted(self.compromised),
            gamma=cfg['attack']['gamma'], k=cfg['defence']['k'], delta=cfg['defence']['delta'],
            epochs_completed=len(self.history), best_epoch=best['epoch'],
            server_steps=self.server_steps, training_seconds=self.training_seconds,
            filtering_seconds=self.filter_seconds, metrics=metrics,
            implementation_status=cfg['provenance']['status'], transport=self.transport.name)
        dump_json(self.out / 'result.json', summary)
        return summary

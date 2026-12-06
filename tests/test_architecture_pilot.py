import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import models
import test_infrastructure as fixtures
from benchmark_workflow import digest
from dev_architecture_pilot import MODEL_ORDER, PARAMETERS, pin_identity, run_model
from dev_pilot import FrameSelection
from experiment_runner import seed_all
from process_monitor import Monitor
from train_utils import GuitarTabLoss, train_model
from visualizer import extract_feature_maps


class ArchitectureTests(unittest.TestCase):
    def test_shapes_connections_manual_forward_and_counts(self):
        for name in MODEL_ORDER:
            model = getattr(models, name)().eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS[name])
            x = torch.randn(2, 1, 256)
            maps = extract_feature_maps(model, x)
            shapes = ((2, 32, 256), (2, 128, 64)) if name == 'FrequencyUNetPlusPlus' else ((2, 64, 128), (2, 256, 32))
            self.assertEqual(tuple(maps['encoder.0'].shape), shapes[0])
            self.assertEqual(tuple(maps['encoder.2'].shape), shapes[1])
            with torch.no_grad():
                if name == 'FrequencyUNetPlusPlus':
                    nodes = {}
                    for i, block in enumerate(model.encoder):
                        nodes[i, 0] = block(x if i == 0 else model.pool(nodes[i-1, 0]))
                    for j in range(1, 4):
                        for i in range(4-j):
                            branches = [nodes[i, k] for k in range(j)] + [model.ups[f'{i}_{j}'](nodes[i+1, j-1])]
                            self.assertTrue(all(t.shape[-1] == 256//2**i for t in branches))
                            nodes[i, j] = model.nested[f'{i}_{j}'](torch.cat(branches, 1))
                    final = nodes[0, 3]
                    self.assertEqual(len(model.nested), 6)
                else:
                    stem = model.stem(x)
                    e1 = model.encoder[0](stem)
                    e2 = model.encoder[1](e1)
                    e3 = model.encoder[2](e2)
                    final = model.relu(model.decoder[2](model.relu(model.decoder[1](
                        model.relu(model.decoder[0](e3)+e2))+e1))+stem)
                expected = torch.stack([head(final.flatten(1)) for head in model.heads], 1)
                self.assertTrue(torch.equal(expected, model(x)))
            for batch in (1, 3):
                model.train()
                output = model(torch.randn(batch, 1, 256))
                self.assertEqual(output.shape, (batch, 6, 26))
                self.assertTrue(torch.isfinite(output).all())
                model.zero_grad(set_to_none=True)
                GuitarTabLoss()(output, torch.randint(26, (batch, 6))).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            clone = getattr(models, name)()
            clone.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
            self.assertEqual(digest(model.state_dict()), digest(clone.state_dict()))

    def test_invalid_inputs_widths_and_hooks_cleanup(self):
        for name in MODEL_ORDER:
            for width in (0, -8, 7, 12, True, 8.):
                with self.assertRaises(ValueError):
                    getattr(models, name)(width)
            model = getattr(models, name)(24).eval()
            self.assertEqual(model(torch.randn(2, 1, 24)).shape, (2, 6, 26))
            for x in (torch.randn(0,1,24), torch.randn(1,2,24), torch.randn(1,1,32),
                      torch.zeros(1,1,24,dtype=torch.long), torch.full((1,1,24),float('nan')),
                      torch.full((1,1,24),float('inf')), torch.randn(24)):
                with self.assertRaises(ValueError):
                    model(x)
            model.train()
            model.encoder[0].eval()
            modes = [m.training for m in model.modules()]
            before, rng = digest(model.state_dict()), torch.get_rng_state().clone()
            x = torch.zeros(1,1,24)
            for _ in range(2):
                extract_feature_maps(model, x)
            with self.assertRaises(ValueError):
                extract_feature_maps(model, torch.zeros(1,2,24))
            self.assertEqual(before, digest(model.state_dict()))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(modes, [m.training for m in model.modules()])
            self.assertTrue(all(not m._forward_hooks for m in model.modules()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_strict_cuda_backward(self):
        seed_all(42)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        for name in MODEL_ORDER:
            model = getattr(models, name)().cuda()
            logits = model(torch.randn(2,1,256,device='cuda'))
            loss = GuitarTabLoss().cuda()(logits, torch.randint(26,(2,6),device='cuda'))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            del model, logits, loss
        torch.cuda.empty_cache()

    def test_cpu_pilot_matches_continuous_and_completed_resume(self):
        fixture = fixtures.Acceptance()
        fixture.setUp()
        try:
            source, val = fixture.data()
            data = dict(train=FrameSelection(source,[0,2,2,5]), val=FrameSelection(val,[0,2,3,4]))
            for name in MODEL_ORDER:
                seed_all(42)
                model = getattr(models,name)()
                optimizer = torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=0.)
                train_model(model,optimizer,data['train'],data['val'],num_epochs=1,batch_size=2,device='cpu',
                            checkpoint_dir=fixture.root/f'{name}-continuous')
                reference = torch.load(fixture.root/f'{name}-continuous'/'last_checkpoint.pt',weights_only=True)
                folder = fixture.root/name
                with Monitor(fixture.root/f'{name}-monitor','dev_architecture_model') as monitor:
                    result = run_model(name,dict(device='cpu',root=str(fixture.root),reserve_gib=0),data,[],folder,monitor,2,{})
                saved = torch.load(folder/'last_checkpoint.pt',weights_only=True)
                for key in ('model_state_dict','optimizer_state_dict','history','global_step','rng_state'):
                    self.assertEqual(digest(reference[key]),digest(saved[key]),key)
                with Monitor(fixture.root/f'{name}-repeat','dev_architecture_model') as monitor, patch('torch.optim.Adam.step',side_effect=AssertionError('Completed pilot must not step')):
                    run_model(name,dict(device='cpu',root=str(fixture.root),reserve_gib=0),data,[],folder,monitor,2,{})
                self.assertTrue(result['resume_verified'] and result['completed_restore_verified'])
                self.assertEqual(len((folder/'step_loss.jsonl').read_text().splitlines()),2)
                with Monitor(fixture.root/f'{name}-stop','dev_architecture_model') as monitor:
                    monitor.stopping = lambda: True
                    with self.assertRaises(InterruptedError):
                        run_model(name,dict(device='cpu',root=str(fixture.root),reserve_gib=0),data,[],folder,monitor,2,{})
        finally:
            fixture.tearDown()

    def test_attempt_identity_rejects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'identity.json'
            pin_identity(path,dict(code='a',data='b',lr=.0003))
            pin_identity(path,dict(code='a',data='b',lr=.0003))
            with self.assertRaises(ValueError):
                pin_identity(path,dict(code='a',data='changed',lr=.0003))

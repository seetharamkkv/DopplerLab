"""Tests for independent backward branch and directional closure objective."""
import unittest
import torch
from kinematics.research.closure import (
    BackwardBranch,
    SmoothResidualClosureHead,
    closure_objective,
    closure_clip_metrics,
    CLOSURE_LOSS_DEFAULT,
)


class ClosureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.t = torch.linspace(0.0, 10.0, 101)
        self.p = torch.stack((-40.0 + 8.0 * self.t, 12.0 + 0.05 * self.t.square()), -1)
        self.v = torch.stack((torch.full_like(self.t, 8.0), 0.1 * self.t), -1)
        self.p0 = self.p[0]
        self.x = torch.randn(len(self.t), 33)
        self.z = torch.randn(len(self.t), 16)
        self.direct = self.p + torch.randn_like(self.p) * 0.5

    def test_backward_branch_ignores_p0_and_starts_at_predicted_endpoint(self):
        head = SmoothResidualClosureHead(
            encoded_dim=16, controls=8, width=32, layers=1, feat_in=33
        )
        head.eval()
        with torch.no_grad():
            for param in head.backward.parameters():
                param.normal_(std=0.05)

        p0_a = self.p0
        p0_b = self.p0 + torch.tensor([35.0, -22.0])
        z_b = self.z + 5.0
        direct_b = self.direct + torch.tensor([35.0, -22.0])

        out_a = head(self.z, self.direct, self.p, p0_a, self.t, x=self.x)
        out_b = head(z_b, direct_b, self.p + 10.0, p0_b, self.t, x=self.x)

        # Forward branch must anchor to supplied p0 and differ when p0 changes.
        torch.testing.assert_close(out_a['position'][0], p0_a)
        torch.testing.assert_close(out_b['position'][0], p0_b)
        self.assertGreater(float((out_a['position'] - out_b['position']).detach().abs().max()), 10.0)

        # Backward branch must be strictly invariant to p0 and forward activations.
        torch.testing.assert_close(out_a['backward_endpoint'], out_b['backward_endpoint'], rtol=0, atol=0)
        torch.testing.assert_close(out_a['backward_position'], out_b['backward_position'], rtol=0, atol=0)
        torch.testing.assert_close(out_a['backward_velocity'], out_b['backward_velocity'], rtol=0, atol=0)

        # Backward displacement must be zero at final frame, so p_back[-1] == pred_endpoint.
        torch.testing.assert_close(out_a['backward_displacement'][-1], torch.zeros(2), rtol=0, atol=1e-6)
        torch.testing.assert_close(out_a['backward_position'][-1], out_a['backward_endpoint'], rtol=0, atol=1e-6)

        # Backward start at t=0 must NOT be hardcoded to p0.
        self.assertGreater(float((out_a['backward_position'][0] - p0_a).detach().norm()), 1.0)

    def test_gradient_direction_in_closure_and_control(self):
        head = SmoothResidualClosureHead(
            encoded_dim=16, controls=8, width=32, layers=1, feat_in=33
        )
        target = dict(
            position=self.p,
            velocity=self.v,
            times=self.t,
            p0=self.p0,
        )

        # 1. Pure agreement loss with detached backward: gradient hits forward only.
        out = head(self.z, self.direct, self.p, self.p0, self.t, x=self.x)
        agree_only_cfg = {k: 0.0 for k in CLOSURE_LOSS_DEFAULT}
        agree_only_cfg['closure_agreement'] = 1.0
        loss, terms = closure_objective(out, target, head, agree_only_cfg, agree_detach_backward=True)
        loss.backward()

        fwd_grad = float(head.correction.weight.grad.abs().sum())
        bwd_grad = sum(
            float(p.grad.abs().sum()) for p in head.backward.parameters() if p.grad is not None
        )
        self.assertGreater(fwd_grad, 0.0)
        self.assertEqual(bwd_grad, 0.0)

        # 2. Control configuration: agreement=0, backward losses active -> backward trains,
        #    and forward receives identical gradients as without backward branch.
        head.zero_grad(set_to_none=True)
        out2 = head(self.z, self.direct, self.p, self.p0, self.t, x=self.x)
        ctrl_cfg = dict(CLOSURE_LOSS_DEFAULT, closure_agreement=0.0)
        loss_ctrl, terms_ctrl = closure_objective(out2, target, head, ctrl_cfg, agree_detach_backward=True)
        self.assertTrue(torch.isfinite(loss_ctrl))
        loss_ctrl.backward()
        self.assertGreater(float(head.correction.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.backward.endpoint_head[-1].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(head.backward.motion_head.weight.grad.abs().sum()), 0.0)
        for k in ('backward_ade', 'backward_endpoint', 'backward_p0', 'closure_agreement'):
            self.assertIn(k, terms_ctrl)
            self.assertTrue(torch.isfinite(terms_ctrl[k]))

        m = closure_clip_metrics({k: v.detach() for k, v in out2.items()}, target)
        for key in ('ade_m', 'fde_m', 'initial_error_m', 'backward_p0_error_m',
                    'backward_endpoint_error_m', 'backward_ade_m', 'branch_disagreement_m'):
            self.assertIn(key, m)

    def test_smooth_to_closure_pipeline_contract(self):
        import contextlib, importlib, io, json, os, sys, tempfile, types
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from scipy.io import wavfile
        from test_batch3_pipeline import FakeBase, module_stub

        fake = types.ModuleType('kinematics.run')
        fake.model_from_checkpoint = lambda cp, device: (lambda m: (m.load_state_dict(cp['model']), m)[1])(FakeBase().to(device))
        fake.save_checkpoint = lambda path, cp: (Path(path).parent.mkdir(parents=True, exist_ok=True), torch.save(cp, path))
        fake.data_fingerprint = lambda root: 'fixture-closure-fp'

        with tempfile.TemporaryDirectory() as directory, module_stub('kinematics.run', fake):
            prev = Path.cwd()
            os.chdir(directory)
            try:
                root = Path(directory) / 'data'
                root.mkdir()
                split = dict(train=['clip0', 'clip1', 'clip2', 'clip3'], val=['clip4', 'clip5'], test=['clip6'])
                from kinematics.data import FEATURES, evaluate_motion
                for i in range(7):
                    sample = root / f'clip{i}'
                    (sample / 'metadata').mkdir(parents=True)
                    sr = 22050
                    n = sr
                    wavfile.write(sample / 'audio.wav', sr, (np.sin(np.arange(n) * (.02 + i * .003)) * .1).astype(np.float32))
                    times = np.arange(1 + n // 512) * 512 / sr
                    schedule = dict(boundaries_s=[0., 1.1], acceleration_vectors_mps2=[[.1, .05]],
                                  initial_position_m=[-5., 3.], initial_velocity_mps=[2., .1])
                    state, acc = evaluate_motion(schedule, times)
                    (sample / 'metadata/motion.json').write_text(json.dumps(dict(motion=schedule, source_sha256=f'source{i}')))
                    np.save(sample / 'metadata/frame_times.npy', times)
                    np.save(sample / 'metadata/state_frames.npy', state)
                    np.save(sample / 'metadata/accel_frames.npy', acc)
                cp = dict(model=FakeBase().state_dict(), split=split, feature_config=FEATURES, data_fingerprint='fixture-closure-fp')
                base = Path(directory) / 'base.pt'
                torch.save(cp, base)

                def call(module, argv):
                    with patch.object(sys, 'argv', [module, *map(str, argv)]), contextlib.redirect_stdout(io.StringIO()):
                        importlib.import_module('kinematics.research.' + module).main()

                fwd_out = Path(directory) / 'fwd'
                common = ['--data', root, '--base-checkpoint', base, '--width', '16', '--layers', '1',
                          '--controls', '4', '--epochs', '1', '--accumulation', '2', '--device', 'cpu']
                call('train', common + ['--output', fwd_out, '--name', 'fwd', '--kind', 'smooth_residual'])

                ctrl_out = Path(directory) / 'ctrl'
                call('train', common + ['--output', ctrl_out, '--name', 'ctrl', '--kind', 'smooth_residual_closure',
                                        '--init-head', fwd_out / 'best.pt', '--loss-weight', 'closure_agreement=0.0'])
                clos_out = Path(directory) / 'clos'
                call('train', common + ['--output', clos_out, '--name', 'clos', '--kind', 'smooth_residual_closure',
                                        '--init-head', fwd_out / 'best.pt', '--loss-weight', 'closure_agreement=0.25'])

                vm = json.loads((clos_out / 'val_metrics.json').read_text())
                self.assertIn('backward_p0_error_m', vm['metrics'])
                self.assertIn('branch_disagreement_m', vm['metrics'])
                call('evaluate', ['--data', root, '--checkpoint', clos_out / 'best.pt', '--output', clos_out / 'val_export'])
                call('batch3_audit', ['--data', root, '--base-checkpoint', base,
                                      '--research-checkpoints', ctrl_out / 'best.pt', clos_out / 'best.pt',
                                      '--controls', '4', '--output', Path(directory) / 'audit'])
                audit = json.loads((Path(directory) / 'audit/metrics.json').read_text())
                self.assertIn('backward_p0_error_m', audit['models']['research_1_clos']['metrics'])
            finally:
                os.chdir(prev)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

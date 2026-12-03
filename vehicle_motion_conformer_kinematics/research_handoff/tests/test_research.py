import unittest
import torch
from kinematics.research.geometry import basis, fit_controls, physical_fit, trajectory_metrics, integrate
from kinematics.research.heads import TrajectoryHead, CueDecoder
from kinematics.research.losses import objective


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.t = torch.linspace(0, 10, 81)
        self.p0 = torch.tensor([-40., 12.])
        self.v = torch.stack((torch.ones_like(self.t)*8, self.t*.15), -1)
        self.p = integrate(self.v, self.t, self.p0)
        self.target = dict(times=self.t, p0=self.p0, position=self.p, velocity=self.v)

    def test_basis_reproduces_quadratic_and_derivatives(self):
        b, db, ddb = basis(self.t, 8)
        c = fit_controls(self.p, self.t, 8)
        torch.testing.assert_close(b.sum(-1), torch.ones_like(self.t), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(b@c, self.p, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(db@c, self.v, atol=1e-4, rtol=1e-5)
        self.assertLess(float((ddb@c)[:, 0].abs().max()), 1e-4)
        torch.testing.assert_close((b@c)[0], self.p0)

    def test_frozen_zero_residual_is_exact_anchored_baseline(self):
        head = TrajectoryHead(12, controls=8, width=16, layers=1)
        direct = self.p+torch.tensor([3.,-2.])
        out = head(torch.randn(81,12), direct, self.p, self.p0, self.t)
        torch.testing.assert_close(out['position'], self.p)
        torch.testing.assert_close(out['position'][0], self.p0)
        loss, terms = objective(out, self.target, head)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(head.correction.weight.grad.abs().sum()), 0)

    def test_all_decoder_modes_train_and_anchor(self):
        for kind in ['global','primitive','iterative','diffusion']:
            head = TrajectoryHead(12, controls=8, width=16, layers=1,kind=kind,steps=2,primitives=3)
            if kind == 'primitive':
                head.set_primitives(torch.randn(3,8,2))
            out = head(torch.randn(81,12), self.p+2, self.p, self.p0,self.t)
            torch.testing.assert_close(out['position'][0],self.p0)
            label = torch.tensor(1) if kind == 'primitive' else None
            loss, _ = objective(out,self.target,head,primitive_label=label)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            head.eval()
            with torch.no_grad():
                predicted = head(torch.randn(81,12),self.p+2,self.p,self.p0,self.t)['position']
            self.assertTrue(torch.isfinite(predicted).all())
            torch.testing.assert_close(predicted[0],self.p0)

    def test_prior_oracle_anchor(self):
        for oracle in [False, True]:
            head = CueDecoder(8,16,oracle)
            out = head(self.t,self.p0,self.p.norm(dim=-1),self.v.norm(dim=-1))
            torch.testing.assert_close(out['position'][0],self.p0)
            self.assertEqual(out['position'].shape,self.p.shape)

    def test_physical_fit_reduces_noise(self):
        initial = self.p+torch.randn_like(self.p)*.7
        initial[0] = self.p0
        fit = physical_fit(initial,self.t,self.p0,controls=8,steps=60)
        self.assertLess(float((fit-self.p).square().mean()),float((initial-self.p).square().mean()))
        torch.testing.assert_close(fit[0],self.p0)

    def test_metrics_weighted_on_nonuniform_grid(self):
        t = torch.tensor([0.,1.,3.,6.])
        truth = torch.zeros(4,2)
        pred = torch.stack((t,torch.zeros_like(t)),-1)
        m = trajectory_metrics(pred,truth,t)
        self.assertAlmostEqual(m['ade_m'],3.,places=5)
        self.assertEqual(m['fde_m'],6.)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

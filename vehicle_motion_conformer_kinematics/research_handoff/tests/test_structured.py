import unittest
import torch
from kinematics.research.structured import anchored_projection,SmoothResidualHead,PolarOracleHead
from kinematics.research.batch3_audit import geometry_errors
from kinematics.research.geometry import radial_cues


class StructuredTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.t=torch.linspace(0,10,121)
        self.p=torch.stack((-40+8*self.t,10+.05*self.t.square()),-1)
        self.v=torch.stack((torch.ones_like(self.t)*8,.1*self.t),-1)
        self.p0=self.p[0]

    def test_projection_removes_jitter_and_does_not_copy_first_frame_bias(self):
        direct=self.p+torch.randn_like(self.p)*.2
        direct[0]+=torch.tensor([7.,-3.])
        direct.requires_grad_(True)
        smooth,velocity,coeff=anchored_projection(direct,self.t,self.p0,16)
        self.assertLess(float((smooth-self.p).detach().square().mean()),.05)
        torch.testing.assert_close(smooth[0],self.p0)
        (smooth-self.p).square().mean().backward()
        self.assertTrue(torch.isfinite(direct.grad).all())

    def test_smooth_head_initializes_to_projected_baseline_and_has_gradients(self):
        direct=self.p+torch.randn_like(self.p)
        head=SmoothResidualHead(8,controls=8,width=16,layers=1)
        z=torch.randn(len(self.t),8)
        out=head(z,direct,self.p,self.p0,self.t)
        smooth,velocity,_=anchored_projection(direct,self.t,self.p0,8)
        torch.testing.assert_close(out['position'],smooth)
        torch.testing.assert_close(out['velocity'],velocity)
        loss=(out['position']-self.p).norm(dim=-1).mean()
        loss.backward()
        self.assertGreater(float(head.correction.weight.grad.abs().sum()),0)
        torch.testing.assert_close(out['position'][0],self.p0)

    def test_polar_oracle_enforces_radius_and_radial_speed_with_arbitrary_angles(self):
        r,vr=radial_cues(self.p,self.v)
        head=PolarOracleHead(controls=8,width=16,layers=1)
        with torch.no_grad():head.angle.weight.normal_(std=.1)
        out=head(self.t,self.p0,r,vr)
        r_pred,vr_pred=radial_cues(out['position'],out['velocity'])
        torch.testing.assert_close(r_pred,r,atol=1e-5,rtol=1e-6)
        torch.testing.assert_close(vr_pred,vr,atol=1e-5,rtol=1e-6)
        torch.testing.assert_close(out['position'][0],self.p0)
        out['position'].square().mean().backward()
        self.assertIsNotNone(head.angle.weight.grad)

    def test_radius_error_and_radial_axis_error_are_not_synonyms(self):
        p=torch.stack((self.p[:,1],-self.p[:,0]),-1)
        target=dict(position=self.p,times=self.t,p0=self.p0)
        m=geometry_errors(p,target)
        self.assertLess(m['range_mae_m'],1e-5)
        self.assertGreater(m['radial_mae_m'],10)
        self.assertAlmostEqual(m['bearing_mae_deg'],90,places=3)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()

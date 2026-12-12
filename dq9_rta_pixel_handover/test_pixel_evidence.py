import unittest
import numpy as np
from pixel_evidence import P,MODEL,Runtime,templates,export,D
class TestPixel(unittest.TestCase):
    def test_gain_and_residual(self):
        a,u,ids=templates()
        rng=np.random.default_rng(33)
        b=rng.uniform(.1,.8,(3,D)).astype(np.float32)
        w=rng.uniform(.4,1,(3,D)).astype(np.float32)
        j=100
        x=b.copy();x[1]=b[1]*(1-a[j])+u[j];x[2]=b[2]*(1-a[j])+1.15*u[j]
        rt=Runtime(P/MODEL,2)
        try:y=rt.run(dict(x=x,b=b,w=w,screen=b),['scores','terrain_scores','gain','support','E0','E_other','weight_sum'])
        finally:rt.close()
        r=x[:,None]-b[:,None];q=r+b[:,None]*a[None]
        dot=(w[:,None]*q*u[None]).sum(2)
        en=(w[:,None]*u[None]**2).sum(2)
        g=np.clip((dot+.4)/(en+.4),.65,1.35)
        eh=(w[:,None]*(q-g[:,:,None]*u[None])**2).sum(2)+.4*(g-1)**2
        expected=((w[:,None]*r*r).sum(2)-eh)/w.sum(1)[:,None]
        np.testing.assert_allclose(y['gain'],g,atol=2e-5)
        np.testing.assert_allclose(y['terrain_scores'],expected,atol=2e-6)
        self.assertLessEqual(y['scores'][0].max(),1e-7)
        self.assertGreater(y['scores'][1,j],0)
        self.assertGreater(y['scores'][2,j],0)
    def test_absent_support(self):
        rt=Runtime(P/MODEL,2)
        z=np.zeros((1,D),np.float32)
        try:y=rt.run(dict(x=z,b=z,w=z,screen=z),['scores','support'])
        finally:rt.close()
        self.assertEqual(float(y['support'].max()),0)
        self.assertTrue(np.isfinite(y['scores']).all())
if __name__=='__main__':unittest.main()
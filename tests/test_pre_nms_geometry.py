import unittest
import numpy as np
from tools.pre_nms_geometry import pairwise_iou64,independent_iou64


class GeometryTest(unittest.TestCase):
    def test_identical_disjoint_vertical_and_partial(self):
        a=np.array([[0,0,0,2,2,2,0],[9,0,0,2,2,2,0],[0,0,3,2,2,2,0],[1,0,0,2,2,2,0]],float)
        x,r=pairwise_iou64(a,a[:1])
        np.testing.assert_allclose(x[:,0],[1,0,0,1/3],atol=1e-7)
        self.assertEqual(r['invalid_prediction_count'],0)

    def test_bad_raw_extreme_cannot_become_perfect_overlap(self):
        a=np.array([[8.6635265,16.24486,-109.3213,482.05475,3.0904574e-9,206.21056,-50.343937]])
        b=np.array([[9.6167984,3.067572,-.657118,.8697599,1.8078029,1.6411765,-1.5102803],
                    [42.29195,3.06897,-1.1265856,1.7877092,4.18318,1.540996,-1.5144478]])
        x,_=pairwise_iou64(a,b)
        self.assertTrue(np.isfinite(x).all());self.assertTrue((x<2e-6).all())
        for j in range(len(b)):self.assertAlmostEqual(x[0,j],independent_iou64(a[0],b[j]),places=7)

    def test_random_against_independent_geos(self):
        rng=np.random.RandomState(32)
        a=rng.normal(size=(170,7));b=rng.normal(size=(11,7))
        a[:,3:6]=np.exp(a[:,3:6]);b[:,3:6]=np.exp(b[:,3:6])
        x,_=pairwise_iou64(a,b,13)
        ref=np.array([[independent_iou64(p,t) for t in b] for p in a])
        np.testing.assert_allclose(x,ref,atol=2e-7,rtol=1e-5)

    def test_extreme_aspect_ratios(self):
        b=np.array([[0.,0.,0.,2.,4.,1.5,.3]])
        boxes=[]
        for w,l in [(1e-9,1e3),(1e3,1e-9),(1e-20,1e20),(1e20,1e-20),(1e4,1e4),(1e-6,2.)]:
            for angle in (0.,.3,1.5,-50.):boxes.append([0,0,0,w,l,1.5,angle])
        x,_=pairwise_iou64(np.array(boxes),b)
        ref=np.array([[independent_iou64(p,b[0])] for p in boxes])
        np.testing.assert_allclose(x,ref,atol=2e-7,rtol=1e-5)
        self.assertTrue((x<1e-4).all())

    def test_rotation_pi_translation_and_chunks(self):
        a=np.array([[0.,0.,0.,2.,4.,1.,.3],[.2,.1,.1,3.,2.,1.,-.2]])
        b=a.copy();x,_=pairwise_iou64(a,b,1)
        aa=a.copy();aa[:,6]+=np.pi
        xx,_=pairwise_iou64(aa,b,20);np.testing.assert_allclose(x,xx,atol=1e-7)
        a[:,:3]+=1000;b[:,:3]+=1000
        yy,_=pairwise_iou64(a,b);np.testing.assert_allclose(x,yy,atol=1e-7)

    def test_invalid_predictions_counted_gt_rejected_empty_supported(self):
        b=np.array([[0.,0.,0.,2.,4.,1.,0.]])
        a=np.repeat(b,3,axis=0);a[0,3]=0;a[1,0]=np.nan
        x,r=pairwise_iou64(a,b);np.testing.assert_equal(x[:,0],[0,0,1])
        self.assertEqual(r['invalid_prediction_count'],2)
        with self.assertRaises(ValueError):pairwise_iou64(b,a)
        self.assertEqual(pairwise_iou64(np.empty((0,7)),b)[0].shape,(0,1))
        self.assertEqual(pairwise_iou64(b,np.empty((0,7)))[0].shape,(1,0))
        with self.assertRaises(ValueError):pairwise_iou64(b,b,0)


if __name__=='__main__':unittest.main()

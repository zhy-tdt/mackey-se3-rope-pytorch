import math
import unittest
import torch
from mackey_se3 import (Layout, MackeyRoPE, T3, ORDERS, hemisphere, pose_from_matrix,
                        validate_pose, ray_rotation, patch_pose, pinhole_rays)
from mackey_se3.reference import kernel

torch.set_num_threads(1)
F = torch.float64


def poses(n):
    a = torch.randn(n, 3, 3, dtype=F)
    return torch.matrix_exp(a-a.mT), torch.randn(n, 3, dtype=F)


def pair_at(p, i):
    return tuple(x[i].tolist() for x in p)


def factorial2(n):
    return math.prod(range(n, 0, -2))


class MathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)

    def test_quadrature_moments(self):
        for rule, order in ORDERS.items():
            pts = [(tuple(s*x for x in w), a) for w, a in hemisphere(rule) for s in (1,-1)]
            for i in range(order+2):
                for j in range(order+2-i):
                    for k in range(order+2-i-j):
                        exact = 0 if any(n%2 for n in (i,j,k)) else (
                            factorial2(i-1)*factorial2(j-1)*factorial2(k-1)/factorial2(i+j+k+1))
                        actual = sum(a*x**i*y**j*z**k for (x,y,z), a in pts)
                        self.assertAlmostEqual(actual, exact, places=13)

    def test_full_sphere_reference_all_layouts(self):
        for layout in [Layout.preset(r, w) for w in (64,128,192)
                       for r in ("octa6","icosa12","adaptive")] + [
                           Layout(("lebedev26", "octa6", "lebedev26"), (.1,.3,.6), 2)]:
            codec = MackeyRoPE(layout)
            R, t = p = poses(4)
            x = torch.randn(2,3,4,layout.input_dim,dtype=F)
            z = codec(x,p)
            self.assertEqual(z.shape, (2,3,4,layout.output_dim))
            torch.testing.assert_close(codec.decode(z,p), x, rtol=0, atol=1e-12)
            torch.testing.assert_close(z.norm(dim=-1), x.norm(dim=-1), rtol=0, atol=1e-12)
            a, b = x[0,0,:2].tolist()
            expected = kernel(a,b,pair_at(p,0),pair_at(p,1),layout)
            self.assertAlmostEqual(z[0,0,0].dot(z[0,0,1]).item(), expected, places=11)
            u = torch.randn_like(z)
            self.assertAlmostEqual((z*u).sum().item(), (x*codec.decode(u,p)).sum().item(), places=10)
            shifted = codec(x,(R,t+torch.tensor([1000.,-400.,50.])))
            torch.testing.assert_close(z @ z.mT, shifted @ shifted.mT, atol=1e-10, rtol=0)

    def test_rotation_error_bound_and_orders(self):
        R, t = poses(2)
        t[0].zero_()
        t[1] /= t[1].norm()
        h = poses(1)[0]
        x = torch.randn(1,1,2,4,dtype=F)
        for name, order in ORDERS.items():
            enc = MackeyRoPE(Layout((name,), (1.,)))
            def drift(d):
                z = enc(x,(R,t*d))
                w = enc(x,(h@R,t@h[0].T*d))
                return abs(((z@z.mT)-(w@w.mT))[0,0,0,1].item())
            a, b = drift(.24), drift(.12)
            # Each quadrature approximates the same invariant integral (Eq. 8).
            bound = 4*math.e/(math.e-1)*x.norm(dim=-1).prod().item()*(math.e*.24/(2*order))**order
            self.assertLess(a, bound)
            self.assertAlmostEqual(math.log2(a/b), order, delta=.33)

    def test_first_order_translation(self):
        R, _ = poses(2)
        t = torch.zeros(2,3,dtype=F,requires_grad=True)
        x = torch.randn(1,1,2,4,dtype=F)
        q, k = x[0,0]
        for name in ORDERS:
            z = MackeyRoPE(Layout((name,),(.7,)))(x,(R,t))[0,0]
            grad, = torch.autograd.grad(z[0] @ z[1], t)
            expected = .7/math.sqrt(3)*(k[0]*(R[0]@q[1:])-q[0]*(R[1]@k[1:]))
            torch.testing.assert_close(grad[1], expected)
            torch.testing.assert_close(grad[0], -expected)

    def test_encoder_gradcheck(self):
        x = torch.randn(1,1,2,4,requires_grad=True,dtype=F)
        r,t = poses(2)
        codec = MackeyRoPE(Layout(("icosa12",),(.43,)))
        self.assertTrue(torch.autograd.gradcheck(lambda a,b,c: codec(a,(b,c)),
                                                 (x,r.requires_grad_(),t.requires_grad_())))

    def test_ray_poles_and_projection(self):
        d = torch.tensor([[0.,0.,1.],[0.,0.,-1.],[1e-9,0.,-1.],[3.,4.,2.]],dtype=F)
        R = ray_rotation(d)
        validate_pose((R,torch.zeros_like(d)), atol=1e-12)
        torch.testing.assert_close(R[...,2],torch.nn.functional.normalize(d,dim=-1))
        K = torch.tensor([[2.,0.,1.],[0.,2.,1.],[0.,0.,1.]])
        rays = pinhole_rays(K,torch.tensor([[1,1],[3,1]]))
        torch.testing.assert_close(rays[0],torch.tensor([0.,0.,1.]))
        p = poses(3)
        rp, tp = patch_pose(p,rays.double().expand(3,2,3))
        self.assertEqual(tp.shape,(6,3))
        torch.testing.assert_close(rp[::2],p[0])
        torch.testing.assert_close(tp[1::2],p[1])
        with self.assertRaises(ValueError):
            ray_rotation(torch.zeros(1,3))

    def test_pose_input_validation(self):
        R,t = poses(2)
        inv = torch.cat((R.mT, -R.mT@t.unsqueeze(-1)),-1)
        a,b = pose_from_matrix(inv,world_to_camera=True)
        torch.testing.assert_close(a,R)
        torch.testing.assert_close(b,t)
        with self.assertRaises(ValueError):
            validate_pose((-R,t))
        with self.assertRaises(ValueError):
            Layout(("octa6",),(-1.,))
        with self.assertRaises(ValueError):
            MackeyRoPE()(torch.randn(1,1,3,44),(R,t))

    def test_t3_pairwise_and_value(self):
        kappa = .13
        R,t = poses(2)
        A,B = (R[:1], t[:1]), (R[1:], t[1:])
        d = t[1]-t[0]
        ds = torch.sin(kappa*d)/kappa
        for mode in ("sin","octa6","adj"):
            codec = T3(mode, kappa, blocks=2, passthrough=3)
            v = torch.randn(1,2,1,codec.input_dim,dtype=F)
            q = torch.randn_like(v)
            k = codec.encode_kv(v,B)
            z = codec.decode(k,A)
            chunks = []
            for block in v[...,:-3].chunk(2,-1):
                xyz, w = block[...,:3] @ R[1].T, block[...,3:]
                if mode == "adj":
                    a = xyz @ R[0]
                    b = (w @ R[1].T + torch.linalg.cross(ds.expand_as(xyz),xyz)) @ R[0]
                elif mode == "sin":
                    a, b = (xyz+ds*w) @ R[0], w
                else:
                    c = torch.cos(kappa*d)
                    a = (c*xyz+ds*w) @ R[0]
                    b = c.mean()*w - (kappa/3)*(xyz*torch.sin(kappa*d)).sum(-1,keepdim=True)
                chunks.extend((a,b))
            expected = torch.cat(chunks+[v[...,-3:]],-1)
            torch.testing.assert_close(z,expected,atol=1e-12,rtol=0)
            torch.testing.assert_close((codec.encode_query(q,A)*k).sum(-1),(q*expected).sum(-1))
            moved = codec.decode(codec.encode_kv(v,(B[0],B[1]+1000)),(A[0],A[1]+1000))
            torch.testing.assert_close(moved, z, rtol=0, atol=1e-11)
            torch.testing.assert_close(codec.decode(k,B),v)

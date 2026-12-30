import math
import unittest
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as sdpa
from mackey_se3 import (Layout, MackeyRoPE, MackeyAttention, KVCache, RayMackey192,
                        patch_grid, T3, pinhole_rays, mha_mask, ray_rotation)
from examples.transfer import PoseEncoderLayer


def pose(n, shared=False):
    if shared:
        return ray_rotation(torch.randn(1,3)).expand(n,3,3), torch.randn(1,3).expand(n,3)
    return ray_rotation(torch.randn(2,n,3)), torch.randn(2,n,3)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        torch.set_num_threads(1)

    def test_pretrained_projection_copy(self):
        for bias in (False, True):
            source = nn.MultiheadAttention(128, 2, bias=bias, batch_first=True).double().eval()
            x = torch.randn(2, 7, 128, dtype=torch.float64, requires_grad=True)
            p = tuple(a.double() for a in pose(7, True))
            p = (torch.eye(3,dtype=x.dtype).expand(7,3,3), p[1])
            m = MackeyAttention.from_mha(source)
            self.assertEqual((m.codec.input_dim,m.codec.output_dim),(64,96))
            block = torch.ones(7,7,dtype=torch.bool).triu(1)
            pad = torch.zeros(2,7,dtype=torch.bool)
            pad[0,-3:] = True
            ref = source(x,x,x,key_padding_mask=pad,attn_mask=block,need_weights=False)[0]
            actual = m(x,p,mask=mha_mask(block,pad))
            torch.testing.assert_close(actual,ref,atol=1e-12,rtol=0)
            probe = torch.randn_like(actual)
            a = torch.autograd.grad(actual,(x,m.q_proj.weight),probe)
            b = torch.autograd.grad(ref,(x,source.in_proj_weight),probe)
            torch.testing.assert_close(a[0],b[0],atol=1e-11,rtol=0)
            torch.testing.assert_close(a[1],b[1][:128],atol=1e-11,rtol=0)

    def test_external_encoder_training_and_masks(self):
        for pre in (True,False):
            source = nn.TransformerEncoderLayer(48, 3, 72, dropout=0, activation="gelu",
                                                norm_first=pre, batch_first=True).eval()
            model = PoseEncoderLayer(source)
            x = torch.randn(2, 9, 48)
            pad = torch.zeros(2,9,dtype=torch.bool)
            pad[0,-1] = True
            block = torch.triu(torch.ones(6,9,9,dtype=torch.bool),1)
            ref = source(x,src_mask=block,src_key_padding_mask=pad)
            same = model(x,pose(9,True),attn_mask=block,padding=pad)
            torch.testing.assert_close(same,ref,atol=2e-6,rtol=1e-5)
            y = model.train()(x,pose(9),attn_mask=block,padding=pad)
            self.assertGreater((y-same).abs().max().item(),1e-3)
            y[...,0].mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                for p in model.parameters()))

    def test_attn_cache_cross_and_additive_mask(self):
        base = nn.MultiheadAttention(30, 3, batch_first=True).eval()
        m = MackeyAttention.from_mha(base)
        x,mem = torch.randn(2,3,30),torch.randn(2,8,30)
        p = pose(8,True)
        q = tuple(z[:3] for z in p)
        a = torch.randn(3,8)
        b = torch.zeros(2,8)
        b[0,-2:] = -torch.inf
        ref = base(x,mem,mem,need_weights=False,attn_mask=a,key_padding_mask=b)[0]
        with torch.inference_mode():
            cache = m.write(KVCache(8),mem,p)
            y = m.read(cache,x,q,mask=mha_mask(a,b))
        torch.testing.assert_close(y,ref,atol=1e-6,rtol=1e-5)
        self.assertEqual(m.codec.output_dim,14)

    def test_bad_transfers(self):
        for src in (nn.MultiheadAttention(64,1),
                    nn.MultiheadAttention(64,1,batch_first=True,add_bias_kv=True),
                    nn.MultiheadAttention(64,1,batch_first=True,kdim=32)):
            with self.assertRaises(ValueError):
                MackeyAttention.from_mha(src)
        with self.assertRaises(ValueError):
            MackeyAttention.from_mha(nn.MultiheadAttention(64,1,batch_first=True),
                                     MackeyRoPE.preset("octa6",64))

    def test_geometry_checkpoint_and_cache(self):
        m = MackeyAttention(12,1,MackeyRoPE.preset(kappa_max=.8))
        n = MackeyAttention(12,1,MackeyRoPE.preset(kappa_max=3.))
        with self.assertRaisesRegex(RuntimeError,"geometry"):
            n.load_state_dict(m.state_dict(),strict=False)
        with self.assertRaisesRegex(RuntimeError,"geometry"):
            T3("sin",.1).load_state_dict(T3("sin",.2).state_dict())
        a = MackeyAttention(12,1,T3("sin",.1)).eval()
        x,p = torch.randn(2,4,12),pose(4)
        c = a.write(KVCache(4),x,p)
        with self.assertRaises(AttributeError):
            a.codec.kappa = .2
        a.codec = T3("sin",.2)
        with self.assertRaisesRegex(ValueError,"Stale"):
            a.read(c,x,p)

    def test_layout_and_packing(self):
        self.assertEqual(MackeyRoPE.preset("adaptive6o2i").input_dim,36)
        self.assertEqual(MackeyRoPE.preset("adaptive").input_dim,32)
        self.assertEqual(MackeyRoPE.preset("adaptive",192).input_dim,96)
        self.assertAlmostEqual(MackeyRoPE().layout.frequencies[-1],3.,places=5)
        x = torch.tensor([[[[0.,1.,0.,0.]]]])
        p = (torch.eye(3)[None],torch.zeros(1,3))
        z = MackeyRoPE(Layout(("icosa12",),(1.,)))(x,p)
        a = 1/math.sqrt(5+math.sqrt(5))
        b = (1+math.sqrt(5))/2*a
        torch.testing.assert_close(z[0,0,0,6:],torch.tensor([0.,0.,a,-a,b,b]))
        t = T3("sin",1.)
        k = t.encode_kv(torch.ones_like(x),p)
        torch.testing.assert_close(k[...,7:],torch.ones_like(k[...,7:]))

    def test_camera_branch(self):
        model = MackeyAttention(32,1,RayMackey192()).eval()
        x = torch.randn(2,12,32,requires_grad=True)
        p = (*pose(12),patch_grid(2,3,2))
        q,k,v = (model.codec(layer(x)[:,None],p)
                 for layer in (model.q_proj,model.k_proj,model.v_proj))
        self.assertEqual(q.shape[-1],192)
        torch.testing.assert_close(model.codec.decode(q,p),model.q_proj(x)[:,None])
        expected = model.out_proj(model.codec.decode(sdpa(q,k,v),p)[:,0])
        y = model(x,p)
        torch.testing.assert_close(y,expected)
        y.square().mean().backward()
        self.assertGreater(x.grad.norm().item(),0)
        cache = KVCache(12)
        for s in (slice(0,5),slice(5,None)):
            model.write(cache,x[:,s],(p[0][:,s],p[1][:,s],p[2][s]))
        torch.testing.assert_close(model.read(cache,x,p),y)
        with self.assertRaises(ValueError):
            model(x,p[:2])

    def test_pinhole_precision(self):
        for dt in (torch.bfloat16,torch.float16):
            rays = pinhole_rays(torch.eye(3,dtype=dt),torch.zeros(7,2,dtype=dt))
            self.assertEqual(rays.dtype,torch.float32)
            torch.testing.assert_close(rays,torch.tensor([0.,0.,1.]).expand(7,3))

    def test_camera_projection_import(self):
        layer = MackeyAttention(32,1,RayMackey192(frequencies=list(range(1,10))))
        raw = {k:v for k,v in layer.state_dict().items() if not k.startswith("codec.")}
        raw.update(kappas_octa=torch.arange(1.,7),kappas_icosa=torch.arange(7.,10))
        restored = MackeyAttention.from_ray192(raw)
        p = (*pose(12),patch_grid(3,4))
        x = torch.randn(2,12,32)
        torch.testing.assert_close(layer(x,p),restored(x,p))
        del raw["kappas_octa"]
        with self.assertRaises(ValueError):
            MackeyAttention.from_ray192(raw)

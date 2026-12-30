import io
import math
import unittest
import torch
from mackey_se3 import KVCache, MackeyAttention, MackeyRoPE, T3, patch_pose
from tests.test_math import poses


def part(pose, sl):
    return tuple(x[sl] for x in pose)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.q = torch.randn(2, 3, 12)
        self.x = torch.randn(2, 9, 12)
        self.qp = tuple(z.float() for z in poses(3))
        self.mp = tuple(z.float() for z in poses(9))
        self.model = MackeyAttention(12, 2, MackeyRoPE.preset("adaptive")).eval()

    def test_sdpa_against_explicit_attention(self):
        model = self.model
        for codec in [MackeyRoPE.preset("adaptive"), T3("octa6", .2, 3, 4)]:
            model = MackeyAttention(12, 2, codec).double()
            mask = torch.tensor([[True, True, True, True, False, False, True, False, False]]*3)
            inputs = self.q.double(), self.qp, self.x.double(), self.mp
            actual = model(*inputs, mask=mask)
            def split(a):
                return a.unflatten(-1,(2,codec.input_dim)).transpose(1,2)
            q = codec.encode_query(split(model.q_proj(inputs[0])), self.qp)
            k = codec.encode_kv(split(model.k_proj(inputs[2])), self.mp)
            v = codec.encode_kv(split(model.v_proj(inputs[2])), self.mp)
            logits = (q @ k.mT)/math.sqrt(codec.input_dim)
            weights = logits.masked_fill(~mask,-torch.inf).softmax(-1)
            expected = model.out_proj(codec.decode(weights@v,self.qp).transpose(1,2).flatten(-2))
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-12)

    def test_offline_and_append_only_equivalence(self):
        m = self.model
        for storage in ("native","int8","fp8"):
            if storage == "fp8" and not hasattr(torch,"float8_e4m3fn"):
                continue
            c = KVCache(9, storage)
            with torch.inference_mode():
                m.write(c,self.x[:,:4],part(self.mp,slice(0,4)))
            snapshot = [z[:,:,:4].clone().view(torch.uint8) for z in c._buffers]
            addresses = [z.data_ptr() for z in c._buffers]
            m.write(c,self.x[:,4:],part(self.mp,slice(4,9)))
            result = torch.cat([m.read(c,self.q[:,i:i+1],part(self.qp,slice(i,i+1)))
                                for i in range(3)],1)
            self.assertEqual(addresses,[z.data_ptr() for z in c._buffers])
            self.assertEqual(c.length,9)
            for old, new in zip(snapshot,c._buffers):
                self.assertTrue(torch.equal(old,new[:,:,:4].view(torch.uint8)))
            ref = m(self.q,self.qp,self.x,self.mp)
            tolerance = {"native":1e-6,"int8":.01,"fp8":.04}[storage]
            torch.testing.assert_close(result,ref,rtol=0,atol=tolerance)
            expected = 2*2*9*2*(64*4 if storage=="native" else 64+4)
            self.assertEqual(c.nbytes,expected)
            self.assertFalse(result.requires_grad)
            c.clear()
            self.assertEqual(c.nbytes,0)

    def test_causal_prefix(self):
        m = self.model
        full = m(self.x,self.mp,causal=True)
        c = KVCache(9)
        for i in range(9):
            span = slice(i,i+1)
            x, p = self.x[:,span], part(self.mp,span)
            m.write(c,x,p)
            torch.testing.assert_close(m.read(c,x,p),full[:,span],atol=1e-6,rtol=0)

    def test_cache_guards(self):
        m, c = self.model, KVCache(9)
        with self.assertRaises(ValueError):
            m.read(c,self.q,self.qp)
        with self.assertRaises(RuntimeError):
            m.train().write(c,self.x,self.mp)
        m.eval().write(c,self.x,self.mp)
        with self.assertRaises(ValueError):
            m.write(c,self.x,self.mp)
        self.assertEqual(c.length,9)
        with self.assertRaises(ValueError):
            MackeyAttention(12,2).eval().read(c,self.q,self.qp)
        with torch.no_grad():
            m.k_proj.weight.add_(.1)
        with self.assertRaises(ValueError):
            m.read(c,self.q,self.qp)
        with self.assertRaises(ValueError):
            m(self.q,self.qp,self.x)
        with self.assertRaises(ValueError):
            m(self.q,self.qp,self.x,self.mp,causal=True)

    def test_train_with_rays_and_checkpoint(self):
        m = self.model.train()
        rays = torch.randn(2,3,3,3,requires_grad=True)
        p = patch_pose(tuple(z.expand(2,*z.shape) for z in self.qp),rays)
        m(self.x,p).square().mean().backward()
        for x in (rays,*m.parameters()):
            self.assertTrue(x.grad.isfinite().all() and x.grad.norm()>0)
        data = io.BytesIO()
        torch.save(m.state_dict(),data)
        data.seek(0)
        restored = MackeyAttention(12,2,MackeyRoPE.preset("adaptive"))
        restored.load_state_dict(torch.load(data,weights_only=True))
        torch.testing.assert_close(restored(self.x,p),m(self.x,p))

    def test_low_precision_codec_and_zeros(self):
        codec = self.model.codec
        x = torch.randn(2,2,3,codec.input_dim)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            y = codec(x,self.qp)
        torch.testing.assert_close(y,codec(x,self.qp))
        for dtype in (torch.float16,torch.bfloat16):
            u = codec(x.to(dtype),self.qp)
            self.assertEqual(u.dtype,dtype)
            self.assertTrue(codec.decode(u,self.qp).isfinite().all())
        m = MackeyAttention(12,2,bias=False).eval()
        c = m.write(KVCache(9,"int8"),self.x*0,self.mp)
        self.assertEqual(m.read(c,self.q,self.qp).abs().max().item(),0.)

    def test_batched_shifts(self):
        m = self.model
        x = self.x
        R, t = self.mp
        shift = torch.tensor([[1000., 2., -50.], [-130., 17., -80.]])
        moved = (R.expand(2,-1,-1,-1), t[None,:,:] + shift[:,None,:])
        torch.testing.assert_close(m(x,moved),m(x,(R,t)),atol=4e-5,rtol=0)

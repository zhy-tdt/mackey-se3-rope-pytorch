"""Transfer a stock batch-first Transformer layer without changing projections."""
import torch
from torch import nn
from mackey_se3 import MackeyAttention, mha_mask


class PoseEncoderLayer(nn.Module):
    """Explicit pose input, compatible with the two stock residual orderings."""
    def __init__(self, source):
        super().__init__()
        self.attn = MackeyAttention.from_mha(source.self_attn)
        self.norm_first = source.norm_first
        self.norm1, self.norm2 = source.norm1, source.norm2
        self.dropout1, self.dropout2 = source.dropout1, source.dropout2
        self.ffn = nn.Sequential(source.linear1, source.dropout, source.linear2)
        self.activation = source.activation
        self.train(source.training)

    def forward(self, x, pose, *, attn_mask=None, padding=None):
        mask = mha_mask(attn_mask, padding, num_heads=self.attn.num_heads)
        a = self.norm1(x) if self.norm_first else x
        x = x + self.dropout1(self.attn(a, pose, mask=mask))
        if not self.norm_first:
            x = self.norm1(x)
        b = self.norm2(x) if self.norm_first else x
        b = self.ffn[2](self.ffn[1](self.activation(self.ffn[0](b))))
        x = x + self.dropout2(b)
        return x if self.norm_first else self.norm2(x)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    layer = nn.TransformerEncoderLayer(128, 2, 256, batch_first=True,
                                       dropout=0., norm_first=True).eval()
    x = torch.randn(2, 16, 128)
    R = torch.eye(3).expand(2, 16, 3, 3)
    t = torch.zeros(2, 16, 3)
    baseline = layer(x)
    model = PoseEncoderLayer(layer)
    aligned = model(x, (R, t))
    torch.testing.assert_close(aligned, baseline, atol=2e-6, rtol=1e-5)
    print("Shared pose, max error:", (aligned - baseline).detach().abs().max().item())
    y = model.train()(x, (R, torch.randn_like(t)))
    print("Different poses, max change:", (y - aligned).detach().abs().max().item())
    y.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    print("Gradients OK. Input width 64, stored width 96 per head.")


if __name__ == "__main__":
    main()

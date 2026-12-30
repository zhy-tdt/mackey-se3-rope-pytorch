"""Optional full-network transfer check on timm's non-distilled DeiT-Tiny checkpoint."""
import argparse
import io
import json
from pathlib import Path
import torch
from torch import nn
from mackey_se3 import MackeyAttention, patch_grid, ray_rotation


def load_model(file):
    from safetensors.torch import load_file
    from torchvision.models.vision_transformer import VisionTransformer
    model = VisionTransformer(image_size=224, patch_size=16, num_layers=12, num_heads=3,
                              hidden_dim=192, mlp_dim=768, num_classes=1000)
    source = load_file(str(file), device="cpu")
    names = {"cls_token":"class_token", "pos_embed":"encoder.pos_embedding"}
    for suffix in ("weight", "bias"):
        for a, b in (("patch_embed.proj", "conv_proj"), ("norm", "encoder.ln"),
                     ("head", "heads.head")):
            names[a+"."+suffix] = b+"."+suffix
        for i in range(12):
            for a, b in (("norm1.", "ln_1."), ("norm2.", "ln_2."),
                         ("attn.qkv.", "self_attention.in_proj_"),
                         ("attn.proj.", "self_attention.out_proj."),
                         ("mlp.fc1.", "mlp.0."), ("mlp.fc2.", "mlp.3.")):
                names[f"blocks.{i}.{a}{suffix}"] = f"encoder.layers.encoder_layer_{i}.{b}{suffix}"
    if set(source) != set(names):
        raise ValueError("Expected the 152 tensors of timm/deit_tiny_patch16_224.fb_in1k")
    model.load_state_dict({names[k]:v for k,v in source.items()}, strict=True)
    return model.eval()


class GeometricBlock(nn.Module):
    """Keep the original pre-norm, MLP and residual paths. Thread pose explicitly."""
    def __init__(self, block):
        super().__init__()
        self.norm1, self.norm2 = block.ln_1, block.ln_2
        self.attn = MackeyAttention.from_mha(block.self_attention)
        self.drop, self.mlp = block.dropout, block.mlp

    def forward(self, x, pose):
        x = x + self.drop(self.attn(self.norm1(x), pose))
        return x + self.mlp(self.norm2(x))


class GeometricViT(nn.Module):
    def __init__(self, vit):
        super().__init__()
        self.patch, self.cls = vit.conv_proj, vit.class_token
        self.pos, self.drop = vit.encoder.pos_embedding, vit.encoder.dropout
        self.layers = nn.ModuleList(GeometricBlock(b) for b in vit.encoder.layers)
        self.norm, self.head = vit.encoder.ln, vit.heads

    def forward(self, images, pose):
        x = self.patch(images).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(x.size(0), -1, -1), x), 1)
        x = self.drop(x + self.pos)
        for block in self.layers:
            x = block(x, pose)
        return self.head(self.norm(x)[:, 0])


def main(file):
    torch.set_num_threads(2)
    torch.manual_seed(180)
    model = load_model(file)
    # Deterministic test patterns. These are not an ImageNet accuracy evaluation.
    images = torch.randn(2, 3, 224, 224)
    fixed = (torch.eye(3).expand(197,3,3), torch.zeros(197,3))
    xy = (patch_grid(14,14).float() - 6.5)/14
    rays = torch.cat((xy, torch.ones(196,1)), 1)
    # Choose the camera frame for CLS, then give each patch a local ray frame.
    varied = (torch.cat((torch.eye(3)[None], ray_rotation(rays))), fixed[1])
    with torch.no_grad():
        baseline = model(images)
    converted = GeometricViT(model).eval()
    with torch.no_grad():
        aligned = converted(images, fixed)
        changed = converted(images, varied)
        torch.testing.assert_close(aligned, baseline, atol=3e-4, rtol=1e-4)
        assert torch.equal(aligned.argmax(-1), baseline.argmax(-1))
        assert (changed - aligned).abs().max() > 1e-3
    converted.train()
    opt = torch.optim.SGD(converted.parameters(), lr=1e-5)
    loss = nn.functional.cross_entropy(converted(images, varied), torch.tensor([0,1]))
    loss.backward()
    grads = [p.grad for p in converted.parameters() if p.requires_grad]
    assert all(g is not None and g.isfinite().all() for g in grads)
    first = converted.layers[0].attn.q_proj.weight
    assert first.grad.norm() > 0
    before = first.detach().clone()
    opt.step()
    assert not torch.equal(first, before)
    buf = io.BytesIO()
    torch.save(converted.state_dict(), buf)
    buf.seek(0)
    restored = GeometricViT(load_model(file)).eval()
    restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
    with torch.no_grad():
        current = converted.eval()(images, varied)
        reloaded = restored(images, varied)
        torch.testing.assert_close(reloaded, current)
    print(json.dumps(dict(layers=len(converted.layers), parameters=sum(
        p.numel() for p in converted.parameters()), original_top1=baseline.argmax(-1).tolist(),
        transferred_top1=aligned.argmax(-1).tolist(),
        max_logit_error=(baseline-aligned).abs().max().item(),
        changed_ray_max_delta=(aligned-changed).abs().max().item(),
        finite_gradient_tensors=len(grads), first_q_grad_norm=first.grad.norm().item(),
        first_q_update=(first.detach()-before).abs().max().item(),
        reload_max_error=(reloaded-current).abs().max().item()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Local DeiT-Tiny model.safetensors")
    main(parser.parse_args().file)

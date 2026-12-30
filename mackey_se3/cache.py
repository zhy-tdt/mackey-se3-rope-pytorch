"""Preallocated, append-only inference storage. Compression is at rest only."""
import torch


class KVCache:
    """One cache per attention layer, sequence batch and fixed world frame."""
    def __init__(self, capacity, storage="native"):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("capacity must be a positive number of tokens")
        if storage not in ("native", "int8", "fp8"):
            raise ValueError("storage must be native, int8 or fp8")
        if storage == "fp8" and not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("This PyTorch build has no float8_e4m3fn storage")
        self.capacity = capacity
        self.storage = storage
        self.clear()

    def clear(self):
        self.length = 0
        self._buffers = ()
        self._owner = None
        self._version = None
        self._signature = None

    @property
    def nbytes(self):
        """Total allocated bytes, including unused capacity and per-token scales."""
        return sum(b.numel()*b.element_size() for b in self._buffers)

    def _pack(self, x):
        if self.storage == "native":
            return (x,)
        xf = x.float()
        limit = 127. if self.storage == "int8" else 448.
        scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12)/limit
        z = (xf/scale).clamp(-limit, limit)
        data = z.round().to(torch.int8) if self.storage == "int8" else z.to(torch.float8_e4m3fn)
        return data, scale

    def _check(self, owner, version, x):
        sig = (x.shape[:2], x.shape[-1], x.device, x.dtype)
        if self.length and (self._owner is not owner or self._version != version or self._signature != sig):
            raise ValueError("Stale or incompatible KV cache: clear it and rebuild from the same layer")
        return sig

    @torch.no_grad()
    def _append(self, owner, version, k, v):
        sig = self._check(owner, version, k)
        end = self.length + k.size(-2)
        if k.size(-2) == 0 or end > self.capacity:
            raise ValueError(f"Write would exceed capacity {self.capacity} or append zero tokens")
        if k.shape != v.shape or k.device != v.device or k.dtype != v.dtype:
            raise ValueError("K and V must match")
        packed = self._pack(k) + self._pack(v)
        if not self.length:
            # Allocate normal buffers even when called under torch.inference_mode().
            with torch.inference_mode(False):
                self._buffers = tuple(x.new_empty(*x.shape[:2], self.capacity, x.size(-1))
                                      for x in packed)
            self._owner, self._version, self._signature = owner, version, sig
        for buf, src in zip(self._buffers, packed):
            buf[:, :, self.length:end].copy_(src)
        self.length = end

    def _read(self, owner, version, q):
        if not self.length:
            raise ValueError("Cache is empty: write memory first")
        self._check(owner, version, q)
        data = tuple(b[:, :, :self.length] for b in self._buffers)
        if self.storage == "native":
            return data
        k, sk, v, sv = data
        return (k.float()*sk).to(q.dtype), (v.float()*sv).to(q.dtype)

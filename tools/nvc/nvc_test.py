#!/usr/bin/env python3
"""Run DCVC-UF (HT-S / HT-L) in plain PyTorch on a 1080p y4m clip, on cpu / mps, without the CUDA extensions.
rd:    code the clip, write the decoded y4m, print the size. The size is the entropy of the coded symbols under the
       model's own probabilities (what the range coder approaches), not the length of a written file.
speed: time the encoder-side and decoder-side network passes (no entropy coding, no file I/O)."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["rd", "speed"]); ap.add_argument("--clip"); ap.add_argument("--model", default="hts")
ap.add_argument("--qp", type=int, default=32); ap.add_argument("--frames", type=int, default=129)
ap.add_argument("--device", default="cpu"); ap.add_argument("--half", action="store_true"); ap.add_argument("--out")
ap.add_argument("--dcvc", default="dcvc"); ap.add_argument("--weights", default="dl"); ap.add_argument("--reset", type=int, default=32)
a = ap.parse_args(); sys.path.insert(0, a.dcvc)
from src.models.image_model import DMCI
from src.models.video_model_ht import DMC
from src.layers.layers import QuantFunc
from src.utils.common import ModelStructure
dev = torch.device(a.device); dt = torch.float16 if a.half else torch.float32
def load(net, f):
    sd = torch.load(os.path.join(a.weights, f), map_location="cpu", weights_only=True)
    for k in ("state_dict", "net"):
        if k in sd and isinstance(sd[k], dict): sd = sd[k]
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}); return net.eval().to(dev, dt)
P = load(DMC(ModelStructure.HTS if a.model == "hts" else ModelStructure.HTL), f"cvpr2026_video_{a.model}.pth.tar")
sync = {"mps": getattr(torch, "mps", None) and torch.mps.synchronize}.get(dev.type, lambda: None)

def bits(net, y_q, sc, z, qp): return float(net.get_y_bits(y_q.float(), sc.float()).sum() + net.get_z_bits(z.float(), qp).sum())
def prior4(n, y, qe, qd, p, has): return n.forward_prior_4x(y, qe, qd, p, n.y_spatial_prior_reduction, n.y_spatial_prior_adaptor_1,
    n.y_spatial_prior_adaptor_2, n.y_spatial_prior_adaptor_3, n.y_spatial_prior, spatial_prior_has_scales=has)
def intra(n, x, qp):
    s = lambda t: n.index_select_dim0(t, qp)
    y = n.enc(x, s(n.q_scale_enc)); z = torch.round(n.hyper_enc(y))
    p = n.y_prior_fusion(n.hyper_dec(z))[:, :, :y.shape[2], :y.shape[3]]
    _, yq, yh, sc = prior4(n, y, s(n.q_scale_y_enc), s(n.q_scale_y_dec), p, True)
    return n.dec(yh, s(n.q_scale_dec)), bits(n, yq, sc, z, qp)
class Side:  # encoder- or decoder-side state
    def chunk(self, x, qp, reset, recon, y_given=None):
        n = P; s = lambda t: n.index_select_dim0(t, qp)
        n.ref_feature, n.memory = self.ref, self.mem
        n.apply_feature_adaptor(); self.mem = n.memory
        if x is not None: y = n.encoder(x, n.ctx, s(n.q_encoder)); z = torch.round(n.hyper_encoder(y))
        else: y, z = y_given
        p = n.res_prior_param_decoder(z, n.memory, s(n.q_feature))
        _, yq, yh, sc = prior4(n, y, None, None, p, not n.is_hts)
        feat = n.decoder(yh, n.ctx, s(n.q_decoder))
        out = n.recon_head(feat) if recon else None
        self.ref = feat
        if reset: self.ref = n.recon_head(feat, for_reset=True); self.mem = None
        return out, yq, sc, z, y

W, H, HP = 1920, 1080, 1088
@torch.inference_mode()
def rd():
    I = load(DMCI(), "cvpr2026_image.pth.tar"); f = open(a.clip, "rb"); hdr = f.readline(); out = open(a.out, "wb") if a.out else None
    if out: out.write(hdr)
    def rdf():
        assert f.readline().startswith(b"FRAME"); b = np.frombuffer(f.read(W*H*3//2), np.uint8)
        y = torch.from_numpy(b[:W*H].copy()).view(1, 1, H, W).float(); uv = torch.from_numpy(b[W*H:].copy()).view(1, 2, H//2, W//2).float()
        x = torch.cat((y, F.interpolate(uv, scale_factor=2, mode="nearest")), 1) / 255 - 0.5
        return F.pad(x, (0, 0, 0, HP - H), mode="replicate")
    sse = [0.0]; n = [0]; fr = []
    def put(x, ref):
        x = (x[:, :, :H].float().cpu() + 0.5); y = (x[:, :1]*255).clamp(0, 255).round(); uv = (F.avg_pool2d(x[:, 1:], 2)*255).clamp(0, 255).round()
        o = ((ref[:, :1, :H] + 0.5)*255).round(); mse = float(((o - y)**2).mean()); v = 10*np.log10(65025/max(mse, 1e-9)); sse[0] += v; n[0] += 1; fr.append(round(v, 2))
        if out: out.write(b"FRAME\n" + y.byte().numpy().tobytes() + uv.byte().numpy().tobytes())
    qp = torch.tensor([a.qp], device=dev); t0 = time.time(); x = rdf()
    xh, tot = intra(I, x.to(dev, dt), qp); ib = tot; put(xh, x); S = Side(); S.ref = F.pixel_unshuffle(xh, 8); S.mem = None; del I
    i = 1
    while i + 8 <= a.frames:
        xs = [rdf() for _ in range(8)]
        o, yq, sc, z, _ = S.chunk(torch.cat(xs, 1).to(dev, dt), qp, a.reset > 0 and (i + 8) % a.reset == 1, True)
        tot += bits(P, yq, sc, z, qp)
        for r, s in zip(o, xs): put(r, s)
        i += 8
    print(json.dumps(dict(clip=os.path.basename(a.clip or ""), model=a.model, qp=a.qp, frames=i, bytes=round(tot/8), intra_bytes=round(ib/8),
                          psnr_y=round(sse[0]/n[0], 4), sec=round(time.time()-t0, 1), device=a.device, half=a.half, reset=a.reset, frame_psnr=fr)), flush=True)
@torch.inference_mode()
def speed():
    qp = torch.tensor([a.qp], device=dev); x = torch.rand(1, 24, HP, W, device=dev, dtype=dt) - 0.5
    E, D = Side(), Side(); r = torch.rand(1, 192, HP//8, W//8, device=dev, dtype=dt) - 0.5
    E.ref = D.ref = r; E.mem = D.mem = None; te, td = [], []
    for i in range(24):
        sync(); t = time.perf_counter(); _, _, _, z, y = E.chunk(x, qp, False, False); sync(); te.append(time.perf_counter() - t)
        t = time.perf_counter(); D.chunk(None, qp, False, True, (y, z)); sync(); td.append(time.perf_counter() - t)
        if dev.type == "cpu" and i == 2: break
    m = lambda v: 8/float(np.median(v[len(v)//4:]))
    print(json.dumps(dict(model=a.model, device=a.device, half=a.half, enc_fps=round(m(te), 2), dec_fps=round(m(td), 2))), flush=True)
rd() if a.mode == "rd" else speed()

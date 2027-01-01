"""Multi-step training stability on a multi-layer model covering every optimizer family and composition."""

import argparse
import sys
import time
import traceback

import torch
from torch import nn
from torch._dynamo.utils import counters

import heavyball

RESULTS = []
DEVICE = "cuda"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    suffix = f" ({detail})" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'} {name}{suffix}", flush=True)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.norm1 = nn.RMSNorm(8)
        self.conv = nn.Conv1d(8, 8, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(8)
        self.fc1 = nn.Linear(8, 12)
        self.fc2 = nn.Linear(12, 4)

    def forward(self, tokens):
        x = self.norm1(self.embed(tokens))
        x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm2(x)
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.RMSNorm(width)
        self.norm2 = nn.RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.out(torch.nn.functional.scaled_dot_product_attention(self.q(h), self.k(h), self.v(h)))
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm2(x))))


class TransformerNet(nn.Module):
    def __init__(self, layers=2, width=256, vocab=256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(TransformerBlock(width) for _ in range(layers))
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def train_case(
    name,
    make_opt,
    *,
    dtype=torch.float32,
    steps=25,
    observe_kw=None,
    sam=False,
    model_fn=TinyNet,
    token_shape=(4, 6),
    vocab=16,
    out_dim=4,
):
    torch.manual_seed(0)
    model = model_fn().to(DEVICE, dtype=dtype)
    tokens = torch.randint(0, vocab, token_shape, device=DEVICE)
    target = torch.randn(*token_shape, out_dim, device=DEVICE, dtype=dtype)
    handle = heavyball.observe(model, **observe_kw) if observe_kw else None
    opt = make_opt(model)
    if sam:
        opt = heavyball.SAM(opt, ball=0.01, adaptive=True)
    counters.clear()
    losses = []
    for _ in range(steps):
        if sam:

            def closure():
                opt.zero_grad(set_to_none=True)
                loss = (model(tokens) - target).float().square().mean()
                loss.backward()
                return loss

            loss = opt.step(closure)
        else:
            opt.zero_grad(set_to_none=True)
            loss = (model(tokens) - target).float().square().mean()
            loss.backward()
            opt.step()
        losses.append(loss.item())
    if handle is not None:
        handle.remove()
    finite = all(torch.isfinite(torch.tensor(v)).item() for v in losses) and all(
        torch.isfinite(p).all().item() for p in model.parameters()
    )
    breaks = len(counters["graph_break"])
    decreased = finite and losses[-1] < losses[0]
    check(
        f"train {name}",
        finite and decreased and breaks == 0,
        f"loss {losses[0]:.4f}->{losses[-1]:.4f} breaks={breaks}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite", choices=("all", "tiny", "transformer", "transformer_a", "transformer_b"), default="all"
    )
    args = parser.parse_args()
    started = time.monotonic()
    assert torch.cuda.is_available()
    tiny_cases = [
        ("AdamW", lambda m: heavyball.AdamW(m.parameters(), lr=3e-2)),
        (
            "AdamW_bf16+8",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, storage_dtype="bfloat16+8"),
            {"dtype": torch.bfloat16},
        ),
        (
            "AdamW_bf16_master",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, storage_dtype="bfloat16+8", master_weights=True),
            {"dtype": torch.bfloat16},
        ),
        (
            "AdamW_fp16",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, storage_dtype="float16"),
            {"dtype": torch.float16},
        ),
        (
            "AdamW_caution_mars_palm",
            lambda m: heavyball.AdamW(
                m.parameters(), lr=3e-2, caution=True, mars=True, palm=True, update_clipping="l2_clip"
            ),
        ),
        ("SGD", lambda m: heavyball.SGD(m.parameters(), lr=5e-2)),
        ("LaProp", lambda m: heavyball.LaProp(m.parameters(), lr=3e-2)),
        ("AdEMAMix", lambda m: heavyball.AdEMAMix(m.parameters(), lr=3e-2)),
        ("ADOPT", lambda m: heavyball.ADOPT(m.parameters(), lr=3e-2)),
        ("Lion", lambda m: heavyball.Lion(m.parameters(), lr=1e-2)),
        ("SignSGD", lambda m: heavyball.SignSGD(m.parameters(), lr=1e-2)),
        ("HyperBallAdamW", lambda m: heavyball.HyperBallAdamW(m.parameters(), lr=3e-2)),
        ("SFAdamW", lambda m: heavyball.SFAdamW(m.parameters(), lr=5e-2)),
        ("MSAM", lambda m: heavyball.MSAM(m.parameters(), lr=5e-2, sam_step_size=0.01)),
        ("MSAMLaProp", lambda m: heavyball.MSAMLaProp(m.parameters(), lr=3e-2, sam_step_size=0.01)),
        ("MuonAdamW", lambda m: heavyball.MuonAdamW(m.parameters(), lr=2e-2)),
        ("SOAP", lambda m: heavyball.SOAP(m.parameters(), lr=2e-2, precondition_frequency=5)),
        (
            "SOAP_kl_trms_pinv",
            lambda m: heavyball.SOAP(
                m.parameters(), lr=2e-2, precondition_frequency=5, kl=True, transport_rms=True, kl_pinv=True
            ),
        ),
        ("KLShampoo", lambda m: heavyball.KLShampoo(m.parameters(), lr=2e-2, precondition_frequency=5)),
        ("Shampoo", lambda m: heavyball.Shampoo(m.parameters(), lr=2e-2, precondition_frequency=5)),
        ("PSGDKron", lambda m: heavyball.PSGDKron(m.parameters(), lr=3e-2)),
        ("PSGDPRO", lambda m: heavyball.PSGDPRO(m.parameters(), lr=3e-2)),
        ("QSGD", lambda m: heavyball.QSGD(m.parameters(), lr=3e-2)),
        ("PSGDLRA", lambda m: heavyball.PSGDLRA(m.parameters(), lr=3e-2)),
        ("LATHER", lambda m: heavyball.LATHER(m.parameters(), lr=3e-2)),
        ("SUDSAdamW", lambda m: heavyball.SUDSAdamW(m.parameters(), lr=3e-2)),
        ("Scion", lambda m: heavyball.Scion(m.parameters(), lr=2e-2)),
        ("AdaMuon", lambda m: heavyball.AdaMuon(m.parameters(), lr=2e-2)),
        ("NorMuon", lambda m: heavyball.NorMuon(m.parameters(), lr=2e-2)),
        ("PolarGrad", lambda m: heavyball.PolarGrad(m.parameters(), lr=2e-2)),
        ("Aurora", lambda m: heavyball.Aurora(m.parameters(), lr=2e-2)),
        ("Oblique", lambda m: heavyball.Oblique(m.parameters(), lr=3e-2)),
        ("SpEL", lambda m: heavyball.SpEL(m.parameters(), lr=2e-2)),
        ("MuonH", lambda m: heavyball.MuonH(m.parameters(), lr=2e-2)),
        ("Mano", lambda m: heavyball.Mano(m.parameters(), lr=1e-2)),
        ("AdamW_frob_ball", lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, post=(heavyball.frob_ball(),))),
        (
            "Muon_spectral_ball",
            lambda m: heavyball.Muon(m.parameters(), lr=2e-2, post=(heavyball.spectral_ball(),)),
        ),
        (
            "ADana_hyperball",
            lambda m: heavyball.ADana(
                m.parameters(), lr=2e-2, kappa=0.85, clipsnr=2.0, weight_decay=0.0, post=(heavyball.hyperball,)
            ),
        ),
        ("SophiaG", lambda m: heavyball.SophiaG(m.parameters(), lr=1e-2, hessian_update_every=5)),
        ("PSGDNS4", lambda m: heavyball.PSGDNS4(m.parameters(), lr=1e-2)),
        ("PSGDNS4_bf16q", lambda m: heavyball.PSGDNS4(m.parameters(), lr=1e-2, precond_dtype=torch.bfloat16)),
        ("PSGDQuad", lambda m: heavyball.PSGDQuad(m.parameters(), lr=1e-2)),
        ("OnlineKLShampoo", lambda m: heavyball.OnlineKLShampoo(m.parameters(), lr=3e-2)),
        ("SPlus", lambda m: heavyball.SPlus(m.parameters(), lr=5e-2, inverse_every=5)),
        ("Dion", lambda m: heavyball.Dion(m.parameters(), lr=2e-2)),
        ("Dion2", lambda m: heavyball.Dion2(m.parameters(), lr=2e-2)),
        ("Dion3", lambda m: heavyball.Dion3(m.parameters(), lr=2e-2)),
        ("ADana", lambda m: heavyball.ADana(m.parameters(), lr=2e-2, kappa=0.85, clipsnr=2.0)),
        ("DanaStarMK4", lambda m: heavyball.DanaStarMK4(m.parameters(), lr=2e-2, kappa=0.85, clipsnr=1.0)),
        ("Adan", lambda m: heavyball.Adan(m.parameters(), lr=2e-2)),
        ("SinkGD", lambda m: heavyball.SinkGD(m.parameters(), lr=2e-2)),
        ("APOLLO", lambda m: heavyball.APOLLO(m.parameters(), lr=2e-2, rank=4)),
        ("AdamW_cwd", lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, weight_decay=0.1, cautious_weight_decay=True)),
        (
            "TrueGrad_AdamW",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-2, second_moment=heavyball.TRUEGRAD),
            {"observe_kw": {"truegrad": True, "snat": None}},
        ),
        (
            "SNAT_SGD",
            lambda m: heavyball.SGD(heavyball.snat_param_groups(m), lr=1e-3, beta=0.0),
            {"observe_kw": {"truegrad": False, "snat": 0.1}},
        ),
        ("SAM_MuonAdamW", lambda m: heavyball.MuonAdamW(m.parameters(), lr=2e-2), {"sam": True}),
        (
            "SplitOpt",
            lambda m: heavyball.SplitOpt(
                [
                    {
                        "params": [p for p in m.parameters() if p.ndim >= 2],
                        "optimizer": heavyball.MuonAdamW,
                        "lr": 2e-2,
                    },
                    {"params": [p for p in m.parameters() if p.ndim < 2], "optimizer": heavyball.AdamW, "lr": 3e-2},
                ]
            ),
        ),
    ]
    tf_kw = {
        "dtype": torch.bfloat16,
        "steps": 20,
        "model_fn": TransformerNet,
        "token_shape": (4, 16),
        "vocab": 256,
        "out_dim": 256,
    }
    transformer_a = [
        ("Transformer_AdamW", lambda m: heavyball.AdamW(m.parameters(), lr=3e-3), tf_kw),
        (
            "Transformer_AdamW_bf16+8",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-3, storage_dtype="bfloat16+8"),
            tf_kw,
        ),
        (
            "Transformer_AdamW_master",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-3, storage_dtype="bfloat16+8", master_weights=True),
            tf_kw,
        ),
        ("Transformer_MuonAdamW", lambda m: heavyball.MuonAdamW(m.parameters(), lr=3e-3), tf_kw),
        ("Transformer_PSGDKron", lambda m: heavyball.PSGDKron(m.parameters(), lr=3e-3), tf_kw),
        (
            "Transformer_TrueGrad_AdamW",
            lambda m: heavyball.AdamW(m.parameters(), lr=3e-3, second_moment=heavyball.TRUEGRAD),
            {**tf_kw, "observe_kw": {"truegrad": True, "snat": None}},
        ),
        (
            "Transformer_SNAT_SGD",
            lambda m: heavyball.SGD(heavyball.snat_param_groups(m), lr=1e-3, beta=0.0),
            {**tf_kw, "observe_kw": {"truegrad": False, "snat": 0.1}},
        ),
    ]
    transformer_b = [
        ("Transformer_SOAP", lambda m: heavyball.SOAP(m.parameters(), lr=3e-3, precondition_frequency=5), tf_kw),
        ("Transformer_LATHER", lambda m: heavyball.LATHER(m.parameters(), lr=3e-3), tf_kw),
        (
            "Transformer_PSGDNS4_bf16q",
            lambda m: heavyball.PSGDNS4(m.parameters(), lr=1e-3, precond_dtype=torch.bfloat16),
            tf_kw,
        ),
        ("Transformer_PSGDQuad", lambda m: heavyball.PSGDQuad(m.parameters(), lr=1e-3), tf_kw),
        ("Transformer_OnlineKLShampoo", lambda m: heavyball.OnlineKLShampoo(m.parameters(), lr=5e-3), tf_kw),
        ("Transformer_SPlus", lambda m: heavyball.SPlus(m.parameters(), lr=2e-2, inverse_every=5), tf_kw),
        ("Transformer_Dion3", lambda m: heavyball.Dion3(m.parameters(), lr=5e-3), tf_kw),
        (
            "Transformer_DanaStarMK4",
            lambda m: heavyball.DanaStarMK4(m.parameters(), lr=1e-3, kappa=0.85, clipsnr=1.0),
            tf_kw,
        ),
        ("Transformer_SinkGD", lambda m: heavyball.SinkGD(m.parameters(), lr=3e-3), tf_kw),
        ("Transformer_APOLLO", lambda m: heavyball.APOLLO(m.parameters(), lr=3e-3, rank=16), tf_kw),
        ("Transformer_MuonH", lambda m: heavyball.MuonH(m.parameters(), lr=2e-2), tf_kw),
        ("Transformer_Mano", lambda m: heavyball.Mano(m.parameters(), lr=5e-3), tf_kw),
    ]
    cases = []
    if args.suite in ("all", "tiny"):
        cases.extend(tiny_cases)
    if args.suite in ("all", "transformer", "transformer_a"):
        cases.extend(transformer_a)
    if args.suite in ("all", "transformer", "transformer_b"):
        cases.extend(transformer_b)
    for entry in cases:
        name, make_opt = entry[0], entry[1]
        extra = entry[2] if len(entry) > 2 else {}
        try:
            train_case(name, make_opt, **extra)
        except Exception as error:
            RESULTS.append(False)
            print(f"FAIL train {name}: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
    torch.cuda.synchronize()
    passed = sum(RESULTS)
    total = len(RESULTS)
    print(
        f"SUMMARY passed={passed} failed={total - passed} total={total} skipped=0 "
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} mode={heavyball.MODE} "
        f"wall_s={time.monotonic() - started:.3f}",
        flush=True,
    )
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()

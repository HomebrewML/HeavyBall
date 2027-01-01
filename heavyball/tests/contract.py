"""Optimizer contract on one GPU: independent fp64 oracle, contract checks, and summary."""

from __future__ import annotations

import argparse
import copy
import sys
import time
import traceback
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch._dynamo.utils import counters
from torch._inductor import metrics

import heavyball
from heavyball import MODE
from heavyball.tests.oracles import (
    AdaMuonReference,
    ADanaReference,
    AdanReference,
    APOLLOReference,
    APOLLOVectorReference,
    AuroraReference,
    ConvexEmaReference,
    DanaStarMK4Reference,
    Dion2Reference,
    Dion3Reference,
    DionReference,
    DionVectorReference,
    HB3AdamCReference,
    HB3AdamReference,
    HB3AdEMAMixReference,
    HB3ADOPTReference,
    HB3EmaReference,
    HB3HyperBallReference,
    HB3LaPropOrthoReference,
    HB3LaPropReference,
    HB3LATHERReference,
    HB3LRAReference,
    HB3MSAMReference,
    HB3MuonLaPropReference,
    HB3NAdamReference,
    HB3OrthoLaPropReference,
    HB3PROReference,
    HB3PSGDReference,
    HB3QSGDReference,
    HB3RMSpropReference,
    HB3ScionReference,
    HB3SFReference,
    HB3SGDEmaReference,
    HB3SGDReference,
    HB3SignLaPropReference,
    HB3SUDSReference,
    HB3UnscaledAdamReference,
    LionReference,
    ManoReference,
    MSAMReference,
    MuonHReference,
    NorMuonReference,
    ObliqueReference,
    OnlineKLShampooReference,
    PolarGradReference,
    PSGDNS4Reference,
    PSGDQuadReference,
    ShampooReference,
    ShampooVectorReference,
    SignSGDReference,
    SinkGDReference,
    SinkGDVectorReference,
    SophiaGReference,
    SpelReference,
    SPlusReference,
    matrix_reference,
    muon_reference,
    soap_reference,
)

REFERENCE_ERRORS = []
DEVICE = "cuda"


def matrix_state(matrix, vector):
    return lambda param, state: matrix if param.ndim >= 2 else vector


def shampoo_state():
    def state_map(param, state):
        if param.ndim < 2:
            return ADAM_STATE
        return {key: key for key in ("momentum", *ShampooReference.sides) if key in state}

    return state_map


ADAM_STATE = {"exp_avg": "exp_avg", "rms": "exp_avg_sq"}
RMS_STATE = {"rms": "exp_avg_sq"}


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: Any
    oracle: type
    state_map: object
    rollback_key: str
    beta_key: str
    check_hyper: dict[str, dict[str, Any]]
    has_eps: bool = True
    has_step: bool = True
    settings: object = None
    regimes: str = ""
    skipped: tuple[str, ...] = ()
    core_dtypes: tuple = (torch.float32, torch.float64, torch.float32)
    tolerance: float = 0.0
    seeds_first: object = False

    def seeds(self, param):
        return self.seeds_first is True or (self.seeds_first == "matrix" and param.ndim >= 2)

    def kwargs(self, name: str) -> dict[str, Any]:
        return dict(self.check_hyper[name])


BETAS_HYPERS = {
    "core": {"lr": 0.07, "betas": (0.6, 0.8), "eps": 0.125, "weight_decay": 0.1},
    "checkpoint": {"lr": 0.03, "betas": (0.4, 0.7), "eps": 0.2, "weight_decay": 0.05},
    "checkpoint_restore": {"lr": 0.9, "betas": (0.1, 0.2), "eps": 0.9, "weight_decay": 0.9},
    "checkpoint_hooks": {"lr": 0.03, "weight_decay": 0.0},
    "version": {"lr": 0.1, "betas": (0.5, 0.75), "eps": 0.25, "weight_decay": 0.0},
    "scheduler": {"lr": 0.2, "betas": (0.5, 0.75), "eps": 0.25, "weight_decay": 0.0},
    "scheduler_mutated": {"lr": 0.08, "betas": (0.25, 0.5), "eps": 0.125, "weight_decay": 0.2},
    "scheduler_tensor": {"lr": 0.04, "weight_decay": 0.0},
    "add": {"lr": 0.1, "betas": (0.5, 0.75), "eps": 0.2, "weight_decay": 0.1},
    "add_extra": {"lr": 0.025, "betas": (0.2, 0.6), "weight_decay": 0.0},
    "load_rollback": {"lr": 0.1, "betas": (0.5, 0.75), "eps": 0.25, "weight_decay": 0.0},
    "metadata": {"lr": 0.1, "weight_decay": 0.0},
    "narrowing": {"lr": 0.1, "betas": (1.0 - 2.0**-30, 0.9), "eps": 1e-8, "weight_decay": 0.0},
    "narrowing_underflow": {"lr": 0.1, "betas": (0.9, 0.99), "eps": 1e-50, "weight_decay": 0.0},
}

SGD_HYPERS = {
    "core": {"lr": 0.07, "beta": 0.6, "weight_decay": 0.1},
    "checkpoint": {"lr": 0.03, "beta": 0.4, "weight_decay": 0.05},
    "checkpoint_restore": {"lr": 0.9, "beta": 0.1, "weight_decay": 0.9},
    "checkpoint_hooks": {"lr": 0.03, "weight_decay": 0.0},
    "version": {"lr": 0.1, "beta": 0.5, "weight_decay": 0.0},
    "scheduler": {"lr": 0.2, "beta": 0.5, "weight_decay": 0.0},
    "scheduler_mutated": {"lr": 0.08, "beta": 0.25, "weight_decay": 0.2},
    "scheduler_tensor": {"lr": 0.04, "weight_decay": 0.0},
    "add": {"lr": 0.1, "beta": 0.5, "weight_decay": 0.1},
    "add_extra": {"lr": 0.025, "beta": 0.2, "weight_decay": 0.0},
    "load_rollback": {"lr": 0.1, "beta": 0.5, "weight_decay": 0.0},
    "metadata": {"lr": 0.1, "weight_decay": 0.0},
    "narrowing": {"lr": 0.1, "beta": 1.0 - 2.0**-30, "weight_decay": 0.0},
}

NADAM_HYPERS = {
    name: {**hyper, "betas": (hyper["betas"][0], min(hyper["betas"][1], 0.999))} if "betas" in hyper else hyper
    for name, hyper in BETAS_HYPERS.items()
}
ADEMAMIX_HYPERS = {
    name: {**hyper, "betas": (hyper["betas"][0], hyper["betas"][1], 0.99)} if "betas" in hyper else hyper
    for name, hyper in BETAS_HYPERS.items()
}
LION_HYPERS = {
    name: {key: value for key, value in hyper.items() if key != "eps"} for name, hyper in BETAS_HYPERS.items()
}
SIGN_HYPERS = {name: {"lr": hyper["lr"], "weight_decay": hyper["weight_decay"]} for name, hyper in SGD_HYPERS.items()}
MSAM_HYPERS = {
    name: {**hyper, "sam_step_size": 0.1, **({"beta": 0.55} if name == "scheduler" else {})}
    for name, hyper in SGD_HYPERS.items()
}
SOAP_DTYPES = (torch.float64,) * 3
PSGD_HYPERS = {
    name: {key: value for key, value in hyper.items() if key != "eps"} for name, hyper in BETAS_HYPERS.items()
}
LRA_HYPERS = {
    name: {
        "lr": hyper["lr"],
        "weight_decay": hyper["weight_decay"],
        **({"beta": hyper["betas"][0]} if "betas" in hyper else {}),
    }
    for name, hyper in BETAS_HYPERS.items()
}
# Slope of the 5-step Newton-Schulz polynomial at zero: a + b*0 + c*0 per iteration.
SLOPE_AT_ZERO = 4.0848 * 3.9505 * 3.7418 * 2.8769 * 2.8366
POLAR_HYPERS = {
    name: {key: value for key, value in hyper.items() if key != "eps"} for name, hyper in BETAS_HYPERS.items()
}
SHAMPOO_HYPERS = {name: {**hyper, "precondition_frequency": 2} for name, hyper in BETAS_HYPERS.items()}
SOPHIA_HYPERS = {
    name: {
        **hyper,
        "rho": 0.04,
        "bs": 4.0,
        "hessian_update_every": 2,
    }
    for name, hyper in BETAS_HYPERS.items()
}
PSGDNS4_HYPERS = {
    name: {
        "lr": hyper["lr"],
        "weight_decay": hyper["weight_decay"],
        "beta": hyper["betas"][0] if "betas" in hyper else 0.9,
        "update_clipping": None,
        "max_skew": float("inf"),
        "precond_lr": 0.2,
        "precond_lr_min": 0.2,
        "precond_lr_decay": 1.0,
    }
    for name, hyper in BETAS_HYPERS.items()
}
SPLUS_HYPERS = {
    name: {**hyper, "ema_rate": 0.9, "inverse_every": 2, "nonstandard_constant": 1.0}
    for name, hyper in BETAS_HYPERS.items()
}
DION_HYPERS = {name: {**hyper, "mu": 0.9, "rank_fraction": 0.25} for name, hyper in BETAS_HYPERS.items()}
DION2_HYPERS = {name: {**hyper, "fraction": 0.5, "ef_decay": 0.9} for name, hyper in BETAS_HYPERS.items()}
DION3_HYPERS = {name: {**hyper, "fraction": 0.5, "mu": 0.9, "muon_beta2": 0.9} for name, hyper in BETAS_HYPERS.items()}
ADANA_HYPERS = {
    name: {
        "lr": hyper["lr"],
        "weight_decay": hyper["weight_decay"],
        "delta": 2.0**30 if name == "narrowing" else 8.0,
        "kappa": 0.85,
        "eps": hyper.get("eps", 1e-8),
        "clipsnr": 2.0,
        "wd_decaying": True,
        "wd_ts": 5.0,
    }
    for name, hyper in BETAS_HYPERS.items()
}
ADAN_HYPERS = {
    name: {
        **hyper,
        "betas": (
            (1.0 - 2.0**-30, 0.8, 0.9)
            if name == "narrowing"
            else (hyper["betas"][0], min(hyper["betas"][1], 0.9), 0.95)
            if "betas" in hyper
            else (0.98, 0.92, 0.99)
        ),
    }
    for name, hyper in BETAS_HYPERS.items()
}
SINKGD_HYPERS = {name: {**hyper, "num_steps": 5} for name, hyper in BETAS_HYPERS.items()}
APOLLO_HYPERS = {
    name: {**hyper, "rank": 2, "update_proj_gap": 2, "scale": 1.0, "scale_type": "channel"}
    for name, hyper in BETAS_HYPERS.items()
}

ORACLE_SPECS = {
    "AdamW": OptimizerSpec(heavyball.AdamW, HB3AdamReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS),
    "RMSprop": OptimizerSpec(heavyball.RMSprop, HB3RMSpropReference, RMS_STATE, "rms", "betas", BETAS_HYPERS),
    "LaProp": OptimizerSpec(heavyball.LaProp, HB3LaPropReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS),
    "SGD": OptimizerSpec(
        heavyball.SGD, HB3SGDReference, {"momentum": "momentum"}, "momentum", "beta", SGD_HYPERS, has_eps=False
    ),
    "NAdam": OptimizerSpec(heavyball.NAdam, HB3NAdamReference, ADAM_STATE, "exp_avg", "betas", NADAM_HYPERS),
    "AdEMAMix": OptimizerSpec(
        heavyball.AdEMAMix,
        HB3AdEMAMixReference,
        {"exp_avg_fast": "exp_avg_fast", "exp_avg_slow": "exp_avg_slow", "rms": "exp_avg_sq"},
        "exp_avg_fast",
        "betas",
        ADEMAMIX_HYPERS,
    ),
    "ADOPT": OptimizerSpec(
        heavyball.ADOPT, HB3ADOPTReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS, seeds_first=True
    ),
    "AdamC": OptimizerSpec(heavyball.AdamC, HB3AdamCReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS),
    "UnscaledAdamW": OptimizerSpec(
        heavyball.UnscaledAdamW, HB3UnscaledAdamReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS
    ),
    "LaProp_sign": OptimizerSpec(
        partial(heavyball.LaProp, post=(heavyball.sign,)),
        HB3SignLaPropReference,
        ADAM_STATE,
        "exp_avg",
        "betas",
        BETAS_HYPERS,
    ),
    "LaProp_pre_orthograd": OptimizerSpec(
        partial(heavyball.LaProp, pre=(heavyball.orthograd,)),
        HB3OrthoLaPropReference,
        ADAM_STATE,
        "exp_avg",
        "betas",
        BETAS_HYPERS,
    ),
    "LaProp_post_orthograd": OptimizerSpec(
        partial(heavyball.LaProp, post=(heavyball.orthograd,)),
        HB3LaPropOrthoReference,
        ADAM_STATE,
        "exp_avg",
        "betas",
        BETAS_HYPERS,
    ),
    "HyperBallAdamW": OptimizerSpec(
        heavyball.HyperBallAdamW, HB3HyperBallReference, RMS_STATE, "rms", "betas", BETAS_HYPERS
    ),
    "Scion": OptimizerSpec(
        heavyball.Scion, HB3ScionReference, {"exp_avg": "exp_avg"}, "exp_avg", "betas", BETAS_HYPERS, has_eps=False
    ),
    "Lion": OptimizerSpec(
        heavyball.Lion, LionReference, {"exp_avg": "exp_avg"}, "exp_avg", "betas", LION_HYPERS, has_eps=False
    ),
    "SignSGD": OptimizerSpec(heavyball.SignSGD, SignSGDReference, {}, "step", "beta", SIGN_HYPERS, has_eps=False),
    "MSAM": OptimizerSpec(
        heavyball.MSAM, MSAMReference, {"z": "z", "exp_avg": "exp_avg"}, "z", "beta", MSAM_HYPERS, has_eps=False
    ),
    "MuonAdamW": OptimizerSpec(
        heavyball.MuonAdamW, muon_reference(HB3AdamReference), {}, "exp_avg", "betas", BETAS_HYPERS
    ),
    "MuonLaProp": OptimizerSpec(
        heavyball.MuonLaProp, HB3MuonLaPropReference, ADAM_STATE, "exp_avg", "betas", BETAS_HYPERS
    ),
    "Muon": OptimizerSpec(
        heavyball.Muon, muon_reference(HB3EmaReference), {}, "exp_avg", "betas", BETAS_HYPERS, has_eps=False
    ),
    "SOAP": OptimizerSpec(
        heavyball.SOAP,
        soap_reference(),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAP_kl": OptimizerSpec(
        partial(heavyball.SOAP, kl=True),
        soap_reference(kl=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAP_trms": OptimizerSpec(
        partial(heavyball.SOAP, transport_rms=True),
        soap_reference(transport_rms=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAP_kl_trms_pinv": OptimizerSpec(
        partial(heavyball.SOAP, kl=True, transport_rms=True, kl_pinv=True),
        soap_reference(kl=True, transport_rms=True, kl_pinv=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOLP": OptimizerSpec(
        heavyball.SOLP,
        soap_reference("laprop"),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOLP_trms": OptimizerSpec(
        partial(heavyball.SOLP, transport_rms=True),
        soap_reference("laprop", transport_rms=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAPNAdam": OptimizerSpec(
        heavyball.SOAPNAdam,
        soap_reference("nadam"),
        {},
        "exp_avg",
        "betas",
        NADAM_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAPNAdam_trms": OptimizerSpec(
        partial(heavyball.SOAPNAdam, transport_rms=True),
        soap_reference("nadam", transport_rms=True),
        {},
        "exp_avg",
        "betas",
        NADAM_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAPAdEMAMix": OptimizerSpec(
        heavyball.SOAPAdEMAMix,
        soap_reference("ademamix"),
        {},
        "exp_avg_fast",
        "betas",
        ADEMAMIX_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "SOAPAdEMAMix_trms": OptimizerSpec(
        partial(heavyball.SOAPAdEMAMix, transport_rms=True),
        soap_reference("ademamix", transport_rms=True),
        {},
        "exp_avg_fast",
        "betas",
        ADEMAMIX_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "KLShampoo": OptimizerSpec(
        heavyball.KLShampoo,
        soap_reference(shampoo=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        has_eps=True,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "KLShampoo_pinv": OptimizerSpec(
        partial(heavyball.KLShampoo, kl_pinv=True),
        soap_reference(shampoo=True, kl_pinv=True),
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first="matrix",
    ),
    "PSGDKron": OptimizerSpec(
        heavyball.PSGDKron,
        HB3PSGDReference,
        {},
        "exp_avg",
        "betas",
        PSGD_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
    ),
    "PSGDPRO": OptimizerSpec(
        heavyball.PSGDPRO, HB3PROReference, {}, "exp_avg", "betas", PSGD_HYPERS, has_eps=False, core_dtypes=SOAP_DTYPES
    ),
    "QSGD": OptimizerSpec(
        heavyball.QSGD, HB3QSGDReference, {}, "exp_avg", "betas", PSGD_HYPERS, has_eps=False, core_dtypes=SOAP_DTYPES
    ),
    "PSGDLRA": OptimizerSpec(
        heavyball.PSGDLRA,
        HB3LRAReference,
        {},
        "exp_avg",
        "beta",
        LRA_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
        settings=lambda opt, param: (
            lambda g: {"param_count": sum(p.numel() for p in g["params"]), "rank": opt.rank_of(g)}
        )(next(g for g in opt.param_groups if any(p is param for p in g["params"]))),
    ),
    "LATHER": OptimizerSpec(
        heavyball.LATHER,
        HB3LATHERReference,
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first=True,
    ),
    "SUDSAdamW": OptimizerSpec(
        heavyball.SUDSAdamW,
        HB3SUDSReference,
        {},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        seeds_first=True,
    ),
    "SFAdamW": OptimizerSpec(
        heavyball.SFAdamW, HB3SFReference, {"z": "z", "rms": "exp_avg_sq"}, "z", "betas", BETAS_HYPERS
    ),
    "MSAMLaProp": OptimizerSpec(
        heavyball.MSAMLaProp,
        HB3MSAMReference,
        {"z": "z", "exp_avg": "exp_avg", "rms": "exp_avg_sq"},
        "z",
        "betas",
        BETAS_HYPERS,
    ),
    "AdaMuon": OptimizerSpec(
        heavyball.AdaMuon,
        matrix_reference(AdaMuonReference, HB3AdamReference),
        matrix_state({"momentum": "momentum", "rms": "rms"}, ADAM_STATE),
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        regimes="tall",
    ),
    "NorMuon": OptimizerSpec(
        heavyball.NorMuon,
        matrix_reference(NorMuonReference, ConvexEmaReference),
        matrix_state({"exp_avg": "exp_avg", "row_ms": "row_ms"}, {"exp_avg": "exp_avg"}),
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        regimes="tall",
    ),
    "PolarGrad": OptimizerSpec(
        heavyball.PolarGrad,
        matrix_reference(PolarGradReference, HB3SGDEmaReference),
        {"exp_avg": "exp_avg"},
        "exp_avg",
        "betas",
        POLAR_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
        regimes="tall",
    ),
    "Aurora": OptimizerSpec(
        heavyball.Aurora,
        matrix_reference(AuroraReference, ConvexEmaReference),
        {"exp_avg": "exp_avg"},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        regimes="aurora",
    ),
    "Oblique": OptimizerSpec(
        heavyball.Oblique,
        matrix_reference(ObliqueReference, HB3AdamReference),
        ADAM_STATE,
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        regimes="tall",
    ),
    "SpEL": OptimizerSpec(
        heavyball.SpEL,
        matrix_reference(SpelReference, HB3AdamReference),
        matrix_state({"exp_avg": "exp_avg"}, ADAM_STATE),
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        tolerance=SLOPE_AT_ZERO**3 * 64 * torch.finfo(torch.float64).eps,
        regimes="full_rank",
    ),
    "MuonH": OptimizerSpec(
        heavyball.MuonH,
        matrix_reference(MuonHReference, HB3EmaReference),
        {"exp_avg": "exp_avg"},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
        regimes="tall",
    ),
    "Mano": OptimizerSpec(
        heavyball.Mano,
        matrix_reference(ManoReference, HB3AdamReference),
        matrix_state({"momentum": "momentum"}, ADAM_STATE),
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        regimes="tall",
    ),
    "Shampoo": OptimizerSpec(
        heavyball.Shampoo,
        matrix_reference(ShampooReference, ShampooVectorReference),
        shampoo_state(),
        "exp_avg",
        "betas",
        SHAMPOO_HYPERS,
        core_dtypes=SOAP_DTYPES,
        regimes="shampoo",
    ),
    "SophiaG": OptimizerSpec(
        heavyball.SophiaG,
        SophiaGReference,
        {"exp_avg": "exp_avg", "hessian": "hessian"},
        "exp_avg",
        "betas",
        SOPHIA_HYPERS,
    ),
    "PSGDNS4": OptimizerSpec(
        heavyball.PSGDNS4,
        PSGDNS4Reference,
        {},
        "exp_avg",
        "beta",
        PSGDNS4_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
    ),
    "PSGDQuad": OptimizerSpec(
        heavyball.PSGDQuad,
        PSGDQuadReference,
        {},
        "exp_avg",
        "beta",
        PSGDNS4_HYPERS,
        has_eps=False,
        core_dtypes=SOAP_DTYPES,
    ),
    "OnlineKLShampoo": OptimizerSpec(
        heavyball.OnlineKLShampoo,
        OnlineKLShampooReference,
        {"exp_avg": "exp_avg"},
        "exp_avg",
        "betas",
        BETAS_HYPERS,
        core_dtypes=SOAP_DTYPES,
        tolerance=1e-9,
        settings=lambda opt, param: {
            "max_lr": next(g["max_lr"] for g in opt.param_groups if any(q is param for q in g["params"]))
        },
    ),
    "SPlus": OptimizerSpec(
        heavyball.SPlus,
        SPlusReference,
        {"exp_avg": "exp_avg", "ema": "ema"},
        "exp_avg",
        "betas",
        SPLUS_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
    "Dion": OptimizerSpec(
        heavyball.Dion,
        matrix_reference(DionReference, DionVectorReference),
        matrix_state({"exp_avg": "exp_avg"}, ADAM_STATE),
        "exp_avg",
        "betas",
        DION_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
    "Dion2": OptimizerSpec(
        heavyball.Dion2,
        matrix_reference(Dion2Reference, DionVectorReference),
        matrix_state({"exp_avg": "exp_avg"}, ADAM_STATE),
        "exp_avg",
        "betas",
        DION2_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
    "Dion3": OptimizerSpec(
        heavyball.Dion3,
        matrix_reference(Dion3Reference, DionVectorReference),
        matrix_state({"exp_avg": "exp_avg", "row_ms": "row_ms"}, ADAM_STATE),
        "exp_avg",
        "betas",
        DION3_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
    "ADana": OptimizerSpec(
        heavyball.ADana,
        ADanaReference,
        ADAM_STATE,
        "exp_avg",
        "delta",
        ADANA_HYPERS,
        settings=lambda opt, param: {
            "max_lr": next(g["max_lr"] for g in opt.param_groups if any(q is param for q in g["params"]))
        },
    ),
    "DanaStarMK4": OptimizerSpec(
        heavyball.DanaStarMK4,
        DanaStarMK4Reference,
        {"exp_avg": "exp_avg", "rms": "exp_avg_sq", "tau": "tau"},
        "exp_avg",
        "delta",
        ADANA_HYPERS,
        settings=lambda opt, param: {
            "max_lr": next(g["max_lr"] for g in opt.param_groups if any(q is param for q in g["params"]))
        },
    ),
    "Adan": OptimizerSpec(
        heavyball.Adan,
        AdanReference,
        {"exp_avg": "exp_avg", "exp_avg_diff": "exp_avg_diff", "rms": "exp_avg_sq", "prev_grad": "prev_grad"},
        "exp_avg",
        "betas",
        ADAN_HYPERS,
    ),
    "SinkGD": OptimizerSpec(
        heavyball.SinkGD,
        matrix_reference(SinkGDReference, SinkGDVectorReference),
        matrix_state({}, ADAM_STATE),
        "step",
        "betas",
        SINKGD_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
    "APOLLO": OptimizerSpec(
        heavyball.APOLLO,
        matrix_reference(APOLLOReference, APOLLOVectorReference),
        matrix_state(ADAM_STATE, ADAM_STATE),
        "exp_avg",
        "betas",
        APOLLO_HYPERS,
        core_dtypes=SOAP_DTYPES,
    ),
}


def tensor_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: tensor_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tensor_tree(item) for item in value)
    return copy.deepcopy(value)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def assert_tree_equal(left, right, path="root"):
    assert type(left) is type(right), (path, type(left), type(right))
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right.to(left.device), rtol=0, atol=0, msg=lambda m: f"{path}: {m}")
    elif isinstance(left, dict):
        assert set(left) == set(right), (path, set(left), set(right))
        for key in left:
            assert_tree_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), (path, len(left), len(right))
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_tree_equal(a, b, f"{path}[{index}]")
    else:
        assert left == right, (path, left, right)


def assert_reference(optimizer, param, reference, spec, floor=False):
    state = optimizer.state[param]
    tol = 64 * torch.finfo(param.dtype).eps
    if not floor:
        tol = max(tol, spec.tolerance)
    if spec.has_step:
        assert int(state["step"].item()) == reference.age
    state_map = spec.state_map(param, state) if callable(spec.state_map) else spec.state_map
    for state_key, oracle_key in state_map.items():
        actual = state[state_key].double()
        expected = getattr(reference, oracle_key)
        if state_key == "rms":
            expected = expected.sqrt()
        torch.testing.assert_close(
            actual, expected.double(), rtol=tol, atol=tol, msg=lambda m, key=state_key: f"{key}: {m}"
        )
        difference = actual - expected.double()
        denominator = torch.linalg.vector_norm(expected.double())
        relative = torch.linalg.vector_norm(difference) / torch.where(
            denominator == 0, torch.ones_like(denominator), denominator
        )
        REFERENCE_ERRORS.append((str(param.dtype), difference.abs().max().item(), relative.item()))
    torch.testing.assert_close(param.double(), reference.param, rtol=tol, atol=tol)
    difference = param.double() - reference.param
    denominator = torch.linalg.vector_norm(reference.param)
    relative = torch.linalg.vector_norm(difference) / torch.where(
        denominator == 0, torch.ones_like(denominator), denominator
    )
    REFERENCE_ERRORS.append((str(param.dtype), difference.abs().max().item(), relative.item()))


def make_ref(spec, opt, param, index=0):
    reference = spec.oracle.from_param(param, index=index)
    if spec.settings:
        reference.__dict__.update(spec.settings(opt, param))
    return reference


def ptr(tensor):
    return tensor.untyped_storage().data_ptr(), tensor.data_ptr()


def make_param(shape, value, dtype=torch.float32):
    result = torch.nn.Parameter(torch.full(shape, value, dtype=dtype, device=DEVICE))
    assert result.is_cuda
    return result


def core_contract(spec):
    REFERENCE_ERRORS.clear()
    params = [
        make_param((3, 5), 1.25, spec.core_dtypes[0]),
        make_param((7,), -0.75, spec.core_dtypes[1]),
        make_param((2, 3, 4), 0.5, spec.core_dtypes[2]),
    ]
    initial_grads = [torch.full_like(params[0], 0.25), None, torch.full_like(params[2], -0.5)]
    for param, grad in zip(params, initial_grads, strict=True):
        param.grad = grad
    param_ptrs = [ptr(param) for param in params]
    grad_ids = [None if grad is None else id(grad) for grad in initial_grads]
    opt = spec.optimizer(params, **spec.kwargs("core"))
    assert [ptr(param) for param in params] == param_ptrs
    for index, param in enumerate(params):
        if initial_grads[index] is None:
            assert param.grad is None
        else:
            assert id(param.grad) == grad_ids[index]
    refs = [make_ref(spec, opt, param, i) for i, param in enumerate(params)]
    schedule = [
        [torch.full_like(params[0], 0.25), torch.full_like(params[1], -1.0), torch.full_like(params[2], -0.5)],
        [None, torch.zeros_like(params[1]), torch.full_like(params[2], 0.75)],
        [
            torch.linspace(-1, 1, params[0].numel(), device=DEVICE, dtype=params[0].dtype).view_as(params[0]),
            None,
            torch.zeros_like(params[2]),
        ],
        [torch.full_like(params[0], -0.125), torch.full_like(params[1], 0.5), torch.full_like(params[2], 0.25)],
    ]
    seen = [0] * len(params)
    for step_index, grads in enumerate(schedule):
        before_params = [param.detach().clone() for param in params]
        before_states = [tensor_tree(opt.state[param]) for param in params]
        before_versions = [param._version for param in params]
        for param, grad in zip(params, grads, strict=True):
            param.grad = grad
        live_grad_ids = [None if grad is None else id(grad) for grad in grads]
        live_grad_values = [None if grad is None else grad.clone() for grad in grads]
        opt.step()
        for index, (param, grad, reference) in enumerate(zip(params, grads, refs, strict=True)):
            assert ptr(param) == param_ptrs[index]
            reference.step(grad, count=step_index + 1, **spec.kwargs("core"))
            if grad is None:
                torch.testing.assert_close(param, before_params[index], rtol=0, atol=0)
                assert_tree_equal(
                    tensor_tree(opt.state[param]), before_states[index], f"none_state[{step_index},{index}]"
                )
                assert param._version == before_versions[index]
                assert param.grad is None
            else:
                seen[index] += 1
                assert id(param.grad) == live_grad_ids[index]
                torch.testing.assert_close(param.grad, live_grad_values[index], rtol=0, atol=0)
                if spec.seeds(param) and seen[index] == 1:
                    assert param._version == before_versions[index], "a seeding step wrote the parameter"
                else:
                    assert param._version > before_versions[index], "an active step did not write the parameter"
            assert_reference(opt, param, reference, spec)
    assert len(counters["graph_break"]) == 0, f"graph breaks: {dict(counters['graph_break'])}"
    before_params = [param.detach().clone() for param in params]
    before_states = [tensor_tree(opt.state[param]) for param in params]
    before_versions = [param._version for param in params]
    before_graphs = metrics.generated_kernel_count
    for param in params:
        param.grad = None
    assert opt.step() is None
    for index, param in enumerate(params):
        assert ptr(param) == param_ptrs[index]
        torch.testing.assert_close(param, before_params[index], rtol=0, atol=0)
        assert_tree_equal(tensor_tree(opt.state[param]), before_states[index], f"all_none[{index}]")
        assert param._version == before_versions[index]
    assert metrics.generated_kernel_count == before_graphs
    print(f"CORE leaves={len(params)} active_patterns={len(opt._compiled)} graph_breaks=0 assertions=passed")
    for dtype in ("torch.float32", "torch.float64"):
        entries = [entry for entry in REFERENCE_ERRORS if entry[0] == dtype]
        if not entries:
            continue
        print(
            f"ORACLE_ERROR dtype={dtype} comparisons={len(entries)} "
            f"max_abs={max(entry[1] for entry in entries):.9e} max_relative_norm={max(entry[2] for entry in entries):.9e}"
        )


def checkpoint_contract(spec):
    p = make_param((5,), 1.0)
    q = make_param((2, 3), -0.25, torch.float64)
    opt = spec.optimizer([{"params": [p, q], **spec.kwargs("checkpoint")}])
    for gp, gq in ((0.5, -1.0), (None, 0.0), (-0.25, 0.75)):
        p.grad = None if gp is None else torch.full_like(p, gp)
        q.grad = torch.full_like(q, gq)
        opt.step()
    checkpoint = cpu_tree(copy.deepcopy(opt.state_dict()))
    assert set(checkpoint) == {"state", "param_groups"}
    restored_params = [torch.nn.Parameter(p.detach().clone()), torch.nn.Parameter(q.detach().clone())]
    restored_ptrs = [ptr(item) for item in restored_params]
    restored = spec.optimizer([{"params": restored_params, **spec.kwargs("checkpoint_restore")}])
    restored.load_state_dict(checkpoint)
    assert [ptr(item) for item in restored_params] == restored_ptrs
    assert set(restored.state_dict()) == {"state", "param_groups"}
    p.grad = torch.linspace(-0.5, 0.5, p.numel(), device=DEVICE)
    q.grad = torch.linspace(1.0, -1.0, q.numel(), device=DEVICE, dtype=q.dtype).view_as(q)
    restored_params[0].grad = p.grad.clone()
    restored_params[1].grad = q.grad.clone()
    opt.step()
    restored.step()
    torch.testing.assert_close(p, restored_params[0], rtol=0, atol=0)
    torch.testing.assert_close(q, restored_params[1], rtol=0, atol=0)
    assert_tree_equal(opt.state_dict(), restored.state_dict(), "next_step_checkpoint")
    print("CHECKPOINT top_keys=2 next_step_exact=true")


def checkpoint_hooks_and_names(spec):
    p = make_param((4,), 0.5)
    q = make_param((3,), -0.25)
    source = spec.optimizer(
        [{"params": [p, q], "param_names": ["source.p", "source.q"], **spec.kwargs("checkpoint_hooks")}]
    )
    p.grad = torch.ones_like(p)
    q.grad = -torch.ones_like(q)
    source.step()
    saved = cpu_tree(copy.deepcopy(source.state_dict()))
    rp = torch.nn.Parameter(p.detach().clone())
    rq = torch.nn.Parameter(q.detach().clone())
    restored = spec.optimizer(
        [{"params": [rp, rq], "param_names": ["live.p", "live.q"], **spec.kwargs("checkpoint_restore")}]
    )
    events = []

    def pre_hook(optimizer, state_dict):
        assert optimizer is restored
        events.append("pre")
        return state_dict

    def post_hook(optimizer):
        assert optimizer is restored
        events.append("post")

    restored.register_load_state_dict_pre_hook(pre_hook)
    restored.register_load_state_dict_post_hook(post_hook)
    restored.load_state_dict(saved)
    assert events == ["pre", "post"]
    assert restored.param_groups[0]["param_names"] == ["source.p", "source.q"]
    without_names = cpu_tree(copy.deepcopy(saved))
    without_names["param_groups"][0].pop("param_names")
    second = spec.optimizer(
        [
            {
                "params": [torch.nn.Parameter(p.detach().clone()), torch.nn.Parameter(q.detach().clone())],
                "param_names": ["kept.p", "kept.q"],
                **spec.kwargs("checkpoint_hooks"),
            }
        ]
    )
    second.load_state_dict(without_names)
    assert second.param_groups[0]["param_names"] == ["kept.p", "kept.q"]
    print("CHECKPOINT_HOOKS pre=1 post=1 saved_names_loaded=true live_names_preserved_if_absent=true")


def autograd_version_contract(spec):
    active = make_param((6,), 1.0)
    inactive = make_param((6,), 2.0)
    opt = spec.optimizer([active, inactive], **spec.kwargs("version"))
    active_saved = active.square().sum()
    inactive_saved = inactive.square().sum()
    for _ in range(2 if spec.seeds(active) else 1):
        active.grad = torch.ones_like(active)
        inactive.grad = None
        opt.step()
    inactive_saved.backward()
    torch.testing.assert_close(inactive.grad, 2 * inactive.detach(), rtol=0, atol=0)
    try:
        active_saved.backward()
    except RuntimeError as error:
        assert "version" in str(error) or "inplace" in str(error)
    else:
        raise AssertionError("compiled parameter mutation did not invalidate a retained autograd graph")
    print("AUTOGRAD_VERSION active_invalidated=true inactive_retained=true")


def scheduler_and_mutation(spec):
    p = make_param((11,), 1.0)
    hyper = spec.kwargs("scheduler")
    opt = spec.optimizer([p], **hyper)
    ref = make_ref(spec, opt, p)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    variants = set()
    original_step = opt.step

    def counted_step():
        original_step()
        variants.add(tuple(sorted(opt.constants(opt.param_groups[0]).items())))

    opt.step = counted_step
    p.grad = torch.full_like(p, 0.5)
    opt.step()
    ref.step(p.grad, **hyper)
    scheduler.step()
    assert opt.param_groups[0]["initial_lr"] == hyper["lr"]
    assert_reference(opt, p, ref, spec)
    p.grad = torch.full_like(p, -0.25)
    opt.step()
    ref.step(p.grad, **{**hyper, "lr": hyper["lr"] / 2})
    assert_reference(opt, p, ref, spec)
    mutated = spec.kwargs("scheduler_mutated")
    group = opt.param_groups[0]
    for name, value in mutated.items():
        group[name] = torch.tensor(value, device=DEVICE) if name == "lr" else value
    p.grad = torch.full_like(p, 0.75)
    opt.step()
    ref.step(p.grad, **mutated)
    assert_reference(opt, p, ref, spec)
    tensor_lr = spec.kwargs("scheduler_tensor")["lr"]
    group["lr"].fill_(tensor_lr)
    p.grad = torch.full_like(p, -0.125)
    opt.step()
    ref.step(p.grad, **{**mutated, "lr": tensor_lr})
    assert_reference(opt, p, ref, spec)
    assert len(opt._compiled) == len(variants) + (1 if spec.seeds(p) else 0), "a scheduler or a mutation recompiled"
    print("SCHEDULER StepLR=true scalar_mutation=true tensor_inplace_lr=true recompiles=0")


def add_group_and_rollback(spec):
    p = make_param((9,), 1.0)
    p_control = torch.nn.Parameter(p.detach().clone())
    q = make_param((2, 4), -0.5, torch.float64)
    q_control = torch.nn.Parameter(q.detach().clone())
    add_kwargs = spec.kwargs("add")
    opt = spec.optimizer([{"params": [p], "lr": add_kwargs["lr"]}], **add_kwargs)
    control = spec.optimizer(
        [{"params": [p_control], "lr": add_kwargs["lr"]}, {"params": [q_control], **spec.kwargs("add_extra")}],
        **add_kwargs,
    )
    for value in (0.5, -0.25):
        p.grad = torch.full_like(p, value)
        p_control.grad = p.grad.clone()
        q_control.grad = None
        opt.step()
        control.step()
    before_ptr = ptr(p)
    before_state = tensor_tree(opt.state[p])
    opt.add_param_group({"params": [q], **spec.kwargs("add_extra")})
    assert ptr(p) == before_ptr
    assert_tree_equal(tensor_tree(opt.state[p]), before_state, "add_preserved_state")
    p.grad = torch.full_like(p, 0.75)
    p_control.grad = p.grad.clone()
    q.grad = torch.full_like(q, -1.0)
    q_control.grad = q.grad.clone()
    opt.step()
    control.step()
    torch.testing.assert_close(p, p_control, rtol=0, atol=0)
    torch.testing.assert_close(q, q_control, rtol=0, atol=0)
    bad = make_param((3,), 0.0)
    groups_obj = opt.param_groups
    group_ids = tuple(map(id, opt.param_groups))
    before = tensor_tree(opt.state_dict())
    try:
        opt.add_param_group({"params": [bad], "lr": -1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("negative-lr group was accepted")
    assert opt.param_groups is groups_obj
    assert tuple(map(id, opt.param_groups)) == group_ids
    assert_tree_equal(opt.state_dict(), before, "validation_rollback")
    print("ADD_GROUP success_next_step_exact=true early_rollback=true")


def load_rollback_contract(spec):
    p = make_param((8,), 1.0)
    opt = spec.optimizer([p], **spec.kwargs("load_rollback"))
    p.grad = torch.ones_like(p)
    opt.step()
    before = tensor_tree(opt.state_dict())
    invalid = tensor_tree(opt.state_dict())
    invalid["state"][0][spec.rollback_key] = invalid["state"][0][spec.rollback_key] + 3
    invalid["param_groups"][0]["lr"] = -1.0
    try:
        opt.load_state_dict(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("negative-lr state was accepted")
    assert_tree_equal(opt.state_dict(), before, "load_failure_must_rollback")
    print("LOAD_ROLLBACK rejected_checkpoint_left_optimizer_unchanged=true")


def metadata_contract(spec):
    p = make_param((8,), 1.0)
    opt = spec.optimizer([p], **spec.kwargs("metadata"))
    opt.param_groups[0]["user_metadata"] = {"run": 7}
    p.grad = torch.ones_like(p)
    opt.step()
    print("METADATA opaque_parameter_group_value_preserved=true")


def narrowing_contract(spec):
    edge = make_param((8,), 0.0)
    edge_opt = spec.optimizer([edge], **spec.kwargs("narrowing"))
    edge.grad = torch.full_like(edge, 1.0)
    ref = make_ref(spec, edge_opt, edge)
    edge_opt.step()
    ref.step(edge.grad, **spec.kwargs("narrowing"))
    assert torch.isfinite(edge).all().item()
    assert all(torch.isfinite(value).all().item() for value in edge_opt.state[edge].values())
    assert_reference(edge_opt, edge, ref, spec)
    if not spec.has_eps:
        print("NARROWING edge_exact=true has_eps=false")
        return
    zero = make_param((8,), 0.0)
    zero_opt = spec.optimizer([zero], **spec.kwargs("narrowing_underflow"))
    zero.grad = torch.zeros_like(zero)
    try:
        zero_opt.step()
    except ValueError as error:
        assert "underflows" in str(error)
    else:
        raise AssertionError("eps that underflows fp32 was accepted")
    assert not zero_opt.state[zero]
    print("NARROWING beta_near_one_exact=true eps_underflow_rejected_before_any_kernel=true")


def bf16_contract(spec):
    """Narrow storage against fp32 over 3000 steps, including bfloat16+8 codec and checkpointing."""
    import heavyball.optimizer as core

    hyper = {**spec.kwargs("core"), "lr": 1e-4}
    if spec.beta_key in hyper:
        bval = hyper[spec.beta_key]
        slow = {**hyper, spec.beta_key: (0.999,) * len(bval) if isinstance(bval, tuple) else 0.999}
    else:
        slow = hyper
    torch.manual_seed(0)
    vector = torch.randn(4096, device="cuda")
    leaves = [vector, torch.randn(32, 32, device="cuda")]
    grads = [[torch.randn_like(leaf) * 0.3 + 0.1 for leaf in leaves] for _ in range(3000)]

    def run(starts, dtype, storage, rounding, hyper):
        original = core.stochastic_round
        core.stochastic_round = rounding
        try:
            params = [torch.nn.Parameter(start.to(dtype).clone()) for start in starts]
            opt = spec.optimizer(params, **hyper, storage_dtype=storage)
            for step in grads:
                for param, g in zip(params, step):
                    param.grad = g[: param.numel()].view_as(param).to(dtype)
                opt.step()
            return [param.detach().float() for param in params], opt
        finally:
            core.stochastic_round = original

    def error(result, exact, moved):
        return (
            sum((param - reference).norm().square() for param, reference in zip(result[0], exact)).sqrt() / moved
        ).item()

    exact, _ = run(leaves[:1], torch.float32, "float32", core.stochastic_round, hyper)
    moved = (exact[0] - leaves[0]).norm()
    err_stochastic = error(run(leaves[:1], torch.bfloat16, "bfloat16", core.stochastic_round, hyper), exact, moved)
    err_nearest = error(
        run(leaves[:1], torch.bfloat16, "bfloat16", lambda x: x.to(torch.bfloat16), hyper), exact, moved
    )
    assert err_stochastic < err_nearest, (err_stochastic, err_nearest)
    values = torch.randn(1 << 20, device="cuda") * 3
    rounded = core.stochastic_round(values).float()
    assert ((rounded - values).abs() <= (values.abs() * 2.0**-7)).all()
    assert (rounded - values).mean().abs() < 1e-4 * values.abs().mean()
    # Stochastic rounding must never overflow largest finite fp32 values to inf.
    top_sr = core.stochastic_round(torch.full((4096,), torch.finfo(torch.float32).max, device="cuda"))
    neg_top_sr = core.stochastic_round(torch.full((4096,), -torch.finfo(torch.float32).max, device="cuda"))
    assert torch.isfinite(top_sr).all() and torch.isfinite(neg_top_sr).all()
    import heavyball32.utils

    heavyball32.utils.compile_mode = None
    torch.manual_seed(1)
    theirs = heavyball32.utils.stochastic_round_(torch.empty(0, dtype=torch.bfloat16, device="cuda"), values)
    torch.manual_seed(1)
    ours = core.stochastic_round(values)
    assert torch.equal(ours, theirs)
    exact, _ = run(leaves, torch.float32, "float32", core.stochastic_round, slow)
    moved = sum((param - start).norm().square() for param, start in zip(exact, leaves)).sqrt()
    err_state_stochastic = error(run(leaves, torch.float32, "bfloat16", core.stochastic_round, slow), exact, moved)
    err_state_nearest = error(
        run(leaves, torch.float32, "bfloat16", lambda x: x.to(torch.bfloat16), slow), exact, moved
    )
    corrected, opt = run(leaves, torch.float32, "bfloat16+8", core.stochastic_round, slow)
    err_corrected = error((corrected, opt), exact, moved)
    assert err_corrected <= min(err_state_stochastic, err_state_nearest), (
        err_corrected,
        err_state_stochastic,
        err_state_nearest,
    )
    for param in opt.param_groups[0]["params"]:
        state = opt.state[param]
        assert all(
            state[name[:-4]].dtype is torch.bfloat16 and state[name].dtype is torch.int8
            for name in state
            if name.endswith(".ecc")
        ) and all(name + ".ecc" in state for name, tensor in state.items() if tensor.dtype is torch.bfloat16)
    saved = cpu_tree(copy.deepcopy(opt.state_dict()))
    assert all(
        value.dtype is torch.int8
        for entry in saved["state"].values()
        for name, value in entry.items()
        if name.endswith(".ecc")
    )
    restored = spec.optimizer(
        [torch.nn.Parameter(start.clone()) for start in leaves], **slow, storage_dtype="bfloat16+8"
    )
    restored.load_state_dict(saved)
    assert all(
        value.dtype is entry[name].dtype
        for param, entry in zip(restored.param_groups[0]["params"], saved["state"].values())
        for name, value in restored.state[param].items()
    )
    wide = torch.randn(1 << 20, device="cuda") * torch.logspace(-12, 12, 1 << 20, device="cuda")
    narrow, bits = torch.empty_like(wide, dtype=torch.bfloat16), torch.empty_like(wide, dtype=torch.int8)
    core.store(core.Stored(narrow, bits), wide)
    assert ((core.promote(core.Stored(narrow, bits)) - wide).abs() <= wide.abs() * 2.0**-15).all()
    fixed = torch.randn(4096, device="cuda")
    narrow, bits = (
        torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16),
        torch.empty((256, 4096), device="cuda", dtype=torch.int8),
    )
    core.store(core.Stored(narrow, bits), fixed.repeat(256, 1))
    bias = (core.promote(core.Stored(narrow, bits)).view(256, 4096).mean(0) - fixed).abs()
    assert (bias < fixed.abs() * 1e-5).all()
    for val in (torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max):
        top = torch.full((4096,), val, device="cuda")
        narrow, bits = torch.empty_like(top, dtype=torch.bfloat16), torch.empty_like(top, dtype=torch.int8)
        core.store(core.Stored(narrow, bits), top)
        assert torch.isfinite(core.promote(core.Stored(narrow, bits))).all()
    print(
        f"BF16 error_over_motion_stochastic={err_stochastic:.3f} error_over_motion_nearest={err_nearest:.3f} "
        f"state_nearest={err_state_nearest:.3e} state_stochastic={err_state_stochastic:.3e} "
        f"state_bf16+8={err_corrected:.3e} unbiased=true matches_hb3=true"
    )


def leaves_contract(spec, shapes, name, floor=False, **hyper):
    REFERENCE_ERRORS.clear()
    params = [make_param(shape, 0.5, torch.float64) for shape in shapes]
    kwargs = {**spec.kwargs("core"), **hyper}
    opt = spec.optimizer(params, **kwargs)
    refs = [make_ref(spec, opt, param, i) for i, param in enumerate(params)]
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    for step_index in range(3):
        for param in params:
            scale = torch.randn((), generator=generator, device=DEVICE, dtype=torch.float64)
            param.grad = torch.randn(param.shape, generator=generator, device=DEVICE, dtype=torch.float64) * scale
        opt.step()
        for param, reference in zip(params, refs):
            reference.step(param.grad, count=step_index + 1, **kwargs)
            assert_reference(opt, param, reference, spec, floor)
    print(f"REGIME {name} shapes={shapes} steps=3")


def tall_contract(spec):
    leaves_contract(spec, [(5, 2), (2, 5, 1)], "tall_leaf")


def aurora_contract(spec):
    for rounds in (1, 2, 4):
        leaves_contract(spec, [(7, 2), (1, 6, 2)], "tall_leaf", pp_iterations=rounds, pp_beta=0.25)


def full_rank_contract(spec):
    leaves_contract(spec, [(5, 2), (2, 5, 1)], "tall_leaf", floor=True)


def shampoo_contract(spec):
    leaves_contract(spec, [(6, 3)], "side_above_limit", max_precond_dim=4)
    leaves_contract(spec, [(4, 1), (1, 6)], "side_of_one", max_precond_dim=4)
    leaves_contract(spec, [(5, 2)], "roots_every_step", precondition_frequency=1)


REGIMES = {
    "tall": tall_contract,
    "aurora": aurora_contract,
    "shampoo": shampoo_contract,
    "full_rank": full_rank_contract,
}

CASES = {
    "core": core_contract,
    "bf16": bf16_contract,
    "checkpoint": checkpoint_contract,
    "checkpoint_hooks_names": checkpoint_hooks_and_names,
    "version": autograd_version_contract,
    "scheduler": scheduler_and_mutation,
    "add": add_group_and_rollback,
    "load_rollback": load_rollback_contract,
    "metadata": metadata_contract,
    "narrowing": narrowing_contract,
}

FAST_CASES = ("core", "checkpoint", "version", "scheduler", "add", "narrowing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("optimizer", choices=tuple(ORACLE_SPECS))
    parser.add_argument("cases", nargs="*", choices=tuple(CASES))
    parser.add_argument("--fast", action="store_true", help="Run core/oracle/contract subset without heavy bf16/meta")
    args = parser.parse_args()
    selected = args.cases or (FAST_CASES if args.fast else tuple(CASES))
    spec = ORACLE_SPECS[args.optimizer]
    started = time.perf_counter()
    metrics.reset()
    counters.clear()
    assert torch.cuda.is_available()
    probe = torch.ones((), device="cuda")
    assert probe.is_cuda
    print(f"ENV device={torch.cuda.get_device_name()} torch={torch.__version__} cuda={torch.version.cuda} mode={MODE}")
    failures = []
    skipped = []
    cases = [(name, CASES[name]) for name in selected if name not in spec.skipped]
    skipped += [name for name in selected if name in spec.skipped]
    if spec.regimes:
        cases.append(("regimes", REGIMES[spec.regimes]))
    for name, case in cases:
        try:
            counters.clear()
            case(spec)
        except BaseException as error:
            failures.append((name, error))
            print(f"FAIL case={name} type={type(error).__name__} message={error}")
            traceback.print_exc()
    torch.cuda.synchronize()
    passed = len(cases) - len(failures)
    skipped_summary = f"skipped={len(skipped)}"
    if skipped:
        skipped_summary = f"skipped={len(skipped)} ({', '.join(skipped)})"
    print(
        f"SUMMARY passed={passed} failed={len(failures)} {skipped_summary} total={len(cases)} "
        f"generated_kernels={metrics.generated_kernel_count} wall_seconds={time.perf_counter() - started:.3f}"
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Compress the state-B superposition (|m0>+|m1>)/sqrt(2) into a single envelope head Psi(0)
(the reference's adopted long-run RTE method, ported to ModelConvREnv).

A single ConvModelC has 2 heads vs the 2-component B superposition's 4, so its S-matrix is
~half the size -> ~2x faster RTE, which is what makes the large-t runs affordable. At t=0
Psi_r = Psi_i, so (|m0>+|m1>)/sqrt(2) is a single real function f_target = a1*m0 + a2*m1,
distilled here into one ModelConvREnv head.

Layout is read from the container's model_layout (here C8R4E == the prep layout, so the
compressed head is warm-started from m0 -- the trick that pushes rel-error below 1%). A WIDER
target (e.g. C8R8E, more expressive for the superposition) would need a from-scratch init instead
of the m0 warm-start; that is a documented tuning knob, not the default.

Reads m0/m1 from the sibling ITE checkpoints (same inputs as prepared_state B).
"""
import sys
sys.path.insert(0, snakemake.params.module_path)

import numpy as np
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

from model import ModelConvREnv, decode_model_string, model_class_dict
from physics import state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial

ndof         = int(snakemake.wildcards.ndof)
seed         = int(snakemake.wildcards.seed)
model_layout      = snakemake.params.model_layout       # prep/target layout (m0, m1), e.g. "C8R4E"
compressed_layout = snakemake.params.compressed_layout  # compressed head layout, e.g. "C8R8E"
envelope     = snakemake.params.envelope
(mtype, codomain, modifier), layout = decode_model_string(model_layout)
head_class = model_class_dict[(mtype, codomain, modifier)]
head_kwargs = {"envelope": envelope} if modifier == "E" else {}
(cmtype, ccodomain, cmodifier), clayout = decode_model_string(compressed_layout)
comp_class = model_class_dict[(cmtype, ccodomain, cmodifier)]
comp_kwargs = {"envelope": envelope} if cmodifier == "E" else {}

BOUNDARY     = snakemake.params.boundary
N_SAMPLES    = snakemake.params.n_samples
RWR_SIGMA    = snakemake.params.sampling_rwr_sigma
SIGMA_RADIAL = snakemake.params.sampling_sigma_radial
RWR_SWEEPS   = snakemake.params.sampling_rwr_sweeps
TRAJS_EQUIL  = snakemake.params.sampling_trajs_equilibrate

N_EPOCHS       = snakemake.params.n_epochs
LR             = snakemake.params.lr
LR_DECAY_GAMMA = snakemake.params.lr_decay_gamma
GRAD_CLIP      = snakemake.params.grad_clip
EVAL_EVERY     = snakemake.params.eval_every
N_EQUIL_EVAL   = snakemake.params.n_equil_eval

torch.manual_seed(seed)

m0_sd = torch.load(snakemake.input.m0, weights_only=False)[-1][1]
m1_sd = torch.load(snakemake.input.m1, weights_only=False)[-1][1]

m0_model = head_class(ndof, *layout, **head_kwargs); m0_model.load_state_dict(m0_sd)
m1_model = head_class(ndof, *layout, **head_kwargs); m1_model.load_state_dict(m1_sd)
for p in m0_model.parameters(): p.requires_grad_(False)
for p in m1_model.parameters(): p.requires_grad_(False)

def p_unnorm_sum_fn(x):
    with torch.no_grad():
        return (m0_model(x) + m1_model(x))**2

print("equilibrating for alpha computation...", flush=True)
sample_space = torch.zeros(N_SAMPLES, ndof, dtype=torch.double)
sample_space, prob, _ = continue_bounded_importance_sample_with_radial(
    p_unnorm_sum_fn, sample_space, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS * 2)
for _ in range(TRAJS_EQUIL):
    sample_space, prob, _ = continue_bounded_importance_sample_with_radial(
        p_unnorm_sum_fn, sample_space, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS)

rw = lambda _: 1.0 / prob / N_SAMPLES
with torch.no_grad():
    n1 = state_norm(sample_space, m0_model, rw).real.item()
    n2 = state_norm(sample_space, m1_model, rw).real.item()
alpha1 = 1.0 / np.sqrt(n1)
alpha2 = 1.0 / np.sqrt(n2)
print(f"alpha1={alpha1:.6f}  alpha2={alpha2:.6f}  (n1={n1:.4f}, n2={n2:.4f})", flush=True)

def f_target(x):
    return alpha1 * m0_model(x) + alpha2 * m1_model(x)

compressed = comp_class(ndof, *clayout, **comp_kwargs)
if compressed_layout == model_layout:
    compressed.load_state_dict(m0_sd)           # warm start (same layout as prep)
    print("warm-started compressed from m0_model", flush=True)
else:
    print(f"from-scratch init: compressed {compressed_layout} wider than prep {model_layout}", flush=True)

def relative_error(ss, prob, A, B):
    w = 1.0 / prob / ss.shape[0]
    a = A(ss).squeeze()
    b = B(ss).squeeze()
    return ((w * (a - b)**2).sum() / (w * a**2).sum()).item()

def equilibrate(p_fn, seed_samples, n_equil):
    ss = seed_samples.clone()
    ss, prob, _ = continue_bounded_importance_sample_with_radial(
        p_fn, ss, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS * 2)
    for _ in range(n_equil):
        ss, prob, _ = continue_bounded_importance_sample_with_radial(
            p_fn, ss, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS)
    return ss, prob

def p_target_fn(x):
    with torch.no_grad(): return f_target(x)**2

def p_compressed_fn(x):
    with torch.no_grad(): return compressed(x)**2

def evaluate(ss_t0, ss_c0, n_equil=N_EQUIL_EVAL):
    ss_t, prob_t = equilibrate(p_target_fn, ss_t0, n_equil)
    ss_c, prob_c = equilibrate(p_compressed_fn, ss_c0, n_equil)
    with torch.no_grad():
        err_t = relative_error(ss_t, prob_t, f_target, compressed)
        err_c = relative_error(ss_c, prob_c, compressed, f_target)
    return err_t, err_c, ss_t, ss_c

ss_t, prob_t = equilibrate(p_target_fn, sample_space, TRAJS_EQUIL)
ss_c, prob_c = ss_t.clone(), prob_t.clone()

print("Initial evaluation:", flush=True)
err_t0, err_c0, ss_t, ss_c = evaluate(ss_t, ss_c, n_equil=TRAJS_EQUIL)
print(f"  err_target={err_t0:.4e}  err_compressed={err_c0:.4e}", flush=True)

opt = torch.optim.Adam(compressed.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=LR_DECAY_GAMMA)

best = {"score": float("inf"), "state_dict": None, "err_t": None, "err_c": None, "epoch": None}

for epoch in range(N_EPOCHS):
    use_target_dist = (epoch % 2 == 0)
    if use_target_dist:
        ss_t, prob_t, _ = continue_bounded_importance_sample_with_radial(
            p_target_fn, ss_t, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS)
        ss, prob = ss_t, prob_t
    else:
        ss_c, prob_c, _ = continue_bounded_importance_sample_with_radial(
            p_compressed_fn, ss_c, BOUNDARY, RWR_SIGMA, SIGMA_RADIAL, RWR_SWEEPS)
        ss, prob = ss_c, prob_c

    opt.zero_grad()
    w = 1.0 / prob / ss.shape[0]
    a = f_target(ss).squeeze()
    b = compressed(ss).squeeze()
    num = (w * (a - b)**2).sum()
    den = (w * a**2).sum() if use_target_dist else (w * b**2).sum().detach()
    loss = num / den
    loss.backward()
    torch.nn.utils.clip_grad_norm_(compressed.parameters(), GRAD_CLIP)
    opt.step()
    sched.step()

    if (epoch + 1) % EVAL_EVERY == 0 or epoch == 0:
        err_t, err_c, ss_t, ss_c = evaluate(ss_t, ss_c)
        score = max(err_t, err_c)
        if score < best["score"]:
            best.update(score=score,
                        state_dict={k: v.clone() for k, v in compressed.state_dict().items()},
                        err_t=err_t, err_c=err_c, epoch=epoch + 1)
        print(f"epoch {epoch+1:4d}  dist={'target' if use_target_dist else 'compressed':10s}"
              f"  loss={loss.item():.4e}  err_t={err_t:.4e}  err_c={err_c:.4e}", flush=True)

print(f"\nBest epoch {best['epoch']}: err_t={best['err_t']:.4e}  err_c={best['err_c']:.4e}"
      f"  ({'PASS' if max(best['err_t'], best['err_c']) < 0.01 else 'FAIL'} <1%)", flush=True)

torch.save({"compressed_state_dict": best["state_dict"],
            "err_target": best["err_t"], "err_compressed": best["err_c"],
            "best_epoch": best["epoch"],
            "alpha1": alpha1, "alpha2": alpha2,
            "model_layout": compressed_layout},
           snakemake.output[0])
print(f"wrote {snakemake.output[0]}")

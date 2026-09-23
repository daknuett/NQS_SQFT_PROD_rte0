import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
import numpy as np

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import ConvModelC, GenericSuperpositionModel, decode_model_string, model_class_dict
from physics import state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial

ndof         = int(snakemake.wildcards.ndof)
seed         = int(snakemake.wildcards.seed)
model_layout = snakemake.params.model_layout
envelope     = snakemake.params.envelope
n_trials     = snakemake.params.n_trials
n_samples    = snakemake.params.n_samples
boundary     = snakemake.params.boundary
rwr_sigma    = snakemake.params.sampling_rwr_sigma
rwr_sweeps   = snakemake.params.sampling_rwr_sweeps
sigma_radial = snakemake.params.sampling_sigma_radial
trajs_equil  = snakemake.params.sampling_trajs_equilibrate

(mtype, codomain, modifier), layout = decode_model_string(model_layout)
head_class = model_class_dict[(mtype, codomain, modifier)]
head_kwargs = {"envelope": envelope} if modifier == "E" else {}

model_log = torch.load(snakemake.input[0], weights_only=False)

def build_skeleton():
    return GenericSuperpositionModel([ConvModelC(ndof, *layout, head_class=head_class, **head_kwargs)])

def load_model(state_dict):
    m = build_skeleton()
    m.load_state_dict(state_dict)
    return m

psi0 = load_model(model_log[0][1])

def sample_set(model):
    def p_born(x):
        return torch.abs(model(x)) ** 2
    ss = torch.zeros(n_samples, ndof, dtype=torch.double)
    ss, prob, _ = continue_bounded_importance_sample_with_radial(
        p_born, ss, boundary, rwr_sigma, sigma_radial, rwr_sweeps * 2)
    for _ in range(trajs_equil):
        ss, prob, _ = continue_bounded_importance_sample_with_radial(
            p_born, ss, boundary, rwr_sigma, sigma_radial, rwr_sweeps)
    return ss, prob

def G_estimate(model, ss, prob):
    rw = 1.0 / prob / n_samples
    a = psi0(ss).squeeze(); b = model(ss).squeeze()
    o  = (a.conj() * rw * b).sum()
    n0 = (a.conj() * rw * a).sum().real
    nt = state_norm(ss, model, lambda _: rw).real
    return (o / torch.sqrt(n0 * nt)).item()

times = np.array([t for t, _ in model_log])
gt_trials = np.zeros((len(model_log), n_trials), dtype=complex)

torch.manual_seed(seed)
for j, (t, sd) in enumerate(model_log):
    model = load_model(sd)
    with torch.no_grad():
        for k in range(n_trials):
            ss, prob = sample_set(model)
            gt_trials[j, k] = G_estimate(model, ss, prob)
    print(f"[{t:5.2f}] |G|={abs(gt_trials[j].mean()):.3f} "
          f"+/- {gt_trials[j].std()/np.sqrt(n_trials):.3f}", flush=True)

np.savez(snakemake.output[0], times=times, gt_trials=gt_trials)

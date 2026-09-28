import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
import numpy as np
import copy
from types import SimpleNamespace

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import (ConvModelC, GenericSuperpositionModel, get_params, reshape_params,
                   decode_model_string, model_class_dict)
from integrator import SSPRK3
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial, HMC_step, predecorrelate_low_prob
from symplectic import LeapFrog
from diffeq import F_realt
from util import TimingLogger, get_svd_inverse_cut

ndof        = int(snakemake.wildcards.ndof)
bare_mass   = float(snakemake.wildcards.bare_mass)
ainvsquared = float(snakemake.wildcards.ainvsquared)
lbd         = float(snakemake.wildcards.lbd)
seed        = int(snakemake.wildcards.seed)
E_subtract  = float(snakemake.wildcards.E_subtract)
t_stop      = float(snakemake.wildcards.t_stop)
steps       = int(snakemake.wildcards.steps)
delta       = t_stop / steps

regulator    = snakemake.params.regulator
svd_cut      = snakemake.params.svd_cut
n_samples    = snakemake.params.n_samples
boundary     = snakemake.params.boundary
envelope     = snakemake.params.envelope
rwr_sigma    = snakemake.params.sampling_rwr_sigma
sigma_radial = snakemake.params.sampling_sigma_radial
n_rwr_prime  = snakemake.params.n_rwr_prime
trajs_equil  = snakemake.params.sampling_trajs_equilibrate
trajs_decorr = snakemake.params.sampling_trajs_decorr
n_hmc        = snakemake.params.n_hmc
hmc_eps      = snakemake.params.hmc_eps
hmc_n_lf     = snakemake.params.hmc_n_lf
low_p_factor = snakemake.params.low_p_factor
low_p_max_sweeps = snakemake.params.low_p_max_sweeps
save_every_t = snakemake.params.save_every_t
save_every_n = max(1, int(save_every_t / delta))

torch.manual_seed(seed)

ck = torch.load(snakemake.input[0], weights_only=False)
(mtype, codomain, modifier), layout = decode_model_string(ck["model_layout"])
head_class = model_class_dict[(mtype, codomain, modifier)]
head_kwargs = {"envelope": envelope} if modifier == "E" else {}

compressed_head = head_class(ndof, *layout, **head_kwargs)
compressed_head.load_state_dict(ck["compressed_state_dict"])
head = ConvModelC(ndof, *layout, head_class=head_class, **head_kwargs)
head.load_real(compressed_head.state_dict())
model = GenericSuperpositionModel([ConvModelC(ndof, *layout, head_class=head_class, **head_kwargs)])
model.load_state_dict(GenericSuperpositionModel([head]).state_dict())

lf = LeapFrog()

def p_born(x):
    return torch.abs(model(x)) ** 2

def S_action(x):
    return -torch.log(p_born(x) + 1e-30)

def sweep(ss):
    ss, _, _ = continue_bounded_importance_sample_with_radial(
        p_born, ss, boundary, rwr_sigma, sigma_radial, n_rwr_prime)
    ss, _, _, _ = predecorrelate_low_prob(
        p_born, ss, boundary, rwr_sigma, low_p_factor, low_p_max_sweeps)
    model.zero_grad()
    for _ in range(n_hmc):
        ss, _ = HMC_step(S_action, ss, hmc_eps, hmc_n_lf, lf, boundary)
        model.zero_grad()
    with torch.no_grad():
        prob = p_born(ss)
    return ss, prob

sample_space = torch.zeros(n_samples, ndof, dtype=torch.double)
sample_space, prob, _ = continue_bounded_importance_sample_with_radial(
    p_born, sample_space, boundary, rwr_sigma, sigma_radial, n_rwr_prime * 2)
for _ in range(trajs_equil):
    sample_space, prob = sweep(sample_space)
psi0 = copy.deepcopy(model)

def overlap_G(ss, rw):
    a = psi0(ss).squeeze(); b = model(ss).squeeze(); w = rw(ss)
    o  = (a.conj() * w * b).sum()
    n0 = (a.conj() * w * a).sum().real
    nt = state_norm(ss, model, rw).real
    return (o / torch.sqrt(n0 * nt)).item()

integrator = SSPRK3()
store = SimpleNamespace()
model_log = []
gt  = np.zeros(steps, dtype=complex)
mfe = np.zeros((steps, 4))

tl = TimingLogger("RTE"); tl.start()
for i in range(steps):
    for _ in range(trajs_decorr):
        sample_space, prob = sweep(sample_space)
    rw = lambda _: 1.0 / prob / n_samples
    weights = 1.0 / prob / n_samples

    with torch.no_grad():
        E = (operator_expect(sample_space, model,
             lambda s, ps: H(s, ps, bare_mass, ainvsquared, lbd), rw)
             / state_norm(sample_space, model, rw)).item()
        gt[i] = overlap_G(sample_space, rw)

    if i % save_every_n == 0:
        model_log.append((i * delta, copy.deepcopy(model.state_dict())))

    y = get_params(model)
    yd = integrator(y, i * delta, delta, F_realt,
                    (model, sample_space, bare_mass, ainvsquared, lbd, 0.0, E_subtract,
                     regulator, svd_cut, store, weights))

    with torch.no_grad():
        MR, MI, ELR, ELI = store.M_R, store.M_I, store.E_L_R, store.E_L_I
        sR = get_svd_inverse_cut(MR.adjoint() @ MR + torch.eye(MR.shape[1]) * regulator, svd_cut) @ (MR.adjoint() @ ELI)
        sI = get_svd_inverse_cut(MI.adjoint() @ MI + torch.eye(MI.shape[1]) * regulator, svd_cut) @ (-(MI.adjoint() @ ELR))
        rR = MR @ sR - ELI
        rI = MI @ sI + ELR
        mfe[i, 0] = ((torch.sum(torch.abs(rR)) + torch.sum(torch.abs(rI))) ** 2
                     / (torch.sum(torch.abs(ELI)) + torch.sum(torch.abs(ELR))) ** 2).item()
        mfe[i, 1] = ((torch.sum(torch.abs(rR) ** 2) + torch.sum(torch.abs(rI) ** 2))
                     / state_norm(sample_space, model, rw).real).item()
        mfe[i, 2] = (torch.sum(torch.abs(rR) ** 2 ) + torch.sum(torch.abs(rI) ** 2)).item()
        mfe[i, 3] = ((torch.sum(torch.abs(ELI) ** 2) + torch.sum(torch.abs(ELR) ** 2))).item()

    for pp, pdn in zip(model.parameters(), reshape_params(yd, model)):
        pp.data = pdn; pp.grad = None

    print(f"[{i*delta:6.2f}] {(i+1)/steps*100:5.1f}%  <E>={E - E_subtract:7.3f}  |G|={abs(gt[i]):.3f}  "
          f"MFE={mfe[i,0]:.2e}/{mfe[i,1]:.2e}  T:{tl.get_formatted_eta(i+1, steps)}", flush=True)

model_log.append((t_stop, copy.deepcopy(model.state_dict())))

np.save(snakemake.output[0], gt)
np.save(snakemake.output[1], mfe)
torch.save(model_log, snakemake.output[2])

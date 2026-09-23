import math

import torch


def P2(sample_space, psi, dof, eps=1e-5):
    # -1 because of (-i)**2
    spp = sample_space.clone()
    spp[:, dof] += eps
    spm = sample_space.clone()
    spm[:, dof] -= eps
    P2_psi = -(psi(spp) + psi(spm) - 2*psi(sample_space)) / (eps**2)
    return P2_psi.squeeze()


def diagonal_term(sample_space, psi, bare_mass, lbd, E_subtract):
     return (bare_mass * torch.sum(sample_space**2, dim=1) / 2 
             + lbd * torch.sum(sample_space**4, dim=1) / 24 
             - E_subtract) * psi(sample_space).squeeze()


def interaction_term(sample_space, psi, ainvsquared):
    prefactor = - 1/2 * ainvsquared
    off_site = (torch.roll(sample_space, 1, dims=1) 
                + torch.roll(sample_space, -1, dims=1)  
                - 2 * sample_space)
    return prefactor * torch.sum(sample_space * off_site, dim=1) * psi(sample_space).squeeze()


def momentum_term(sample_space, psi, momentum_alpha, momentum_k):
    # Real (cosine) momentum projector Re P(p) = (1/L) sum_n cos(p n) T_n,
    # with T_n = roll by n sites and p = 2 pi k / L. Real because psi is real;
    # the sine part of the full P(p) = (1/L) sum_n e^{ipn} T_n cancels in <psi|P|psi>.
    ndof = sample_space.shape[1]
    p = 2 * math.pi * momentum_k / ndof
    Pp_psi = sum(math.cos(p * n) * psi(torch.roll(sample_space, n, dims=1)).squeeze()
                 for n in range(ndof)) / ndof
    return momentum_alpha * Pp_psi


def H(sample_space, psi, bare_mass, ainvsquared, lbd, E_subtract=0.0,
      siteparity_alpha=0.0, momentum_alpha=0.0, momentum_k=0):
    ndof = sample_space.shape[1]
    P2psi = sum(P2(sample_space, psi, dof) for dof in range(ndof))

    result = (P2psi / 2
              + diagonal_term(sample_space, psi, bare_mass, lbd, E_subtract)
              + interaction_term(sample_space, psi, ainvsquared))

    if siteparity_alpha != 0.0:
        sample_space_parity = torch.clone(sample_space)
        sample_space_parity *= -1
        Parity_psi = (psi(sample_space) + psi(sample_space_parity)).squeeze()
        result = result + siteparity_alpha * Parity_psi

    if momentum_alpha != 0.0:
        result = result + momentum_term(sample_space, psi, momentum_alpha, momentum_k)

    return result


def operator_expect(sample_space, psi, OP, p):
    psi_n = psi(sample_space)
    p_n = p(sample_space)
    Op_psi = OP(sample_space, psi)
    return (psi_n.conj().squeeze() * p_n * Op_psi).sum()

def operatorDG_expect(sample_space, psi, OP, p):
    psi_n = psi(sample_space)
    p_n = p(sample_space)
    Op_psi = OP(sample_space, psi)
    return (psi_n.squeeze() * p_n * Op_psi.conj()).sum()

def state_norm(sample_space, psi, p):
    psi_n = psi(sample_space)
    p_n = p(sample_space)
    return (psi_n.squeeze() * p_n * psi_n.conj().squeeze()).sum()

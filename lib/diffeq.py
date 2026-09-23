from model import get_M, reshape_params
from physics import H
from util import get_svd_inverse_cut
import torch


def F_imagt(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha, E_subtract, regulator, svd_cut, elmr_store, momentum_alpha=0.0, momentum_k=0):
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    M_R = get_M(sample_space, model)
    with torch.no_grad():
        E_L_R = H(sample_space, model, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha, momentum_alpha=momentum_alpha, momentum_k=momentum_k).flatten()

    S_R = M_R.adjoint() @ M_R

    S_R_regulated = S_R + torch.eye(S_R.shape[0]) * regulator

    S_R_inv = get_svd_inverse_cut(S_R_regulated, threshold=svd_cut)

    rhs_R = -M_R.adjoint() @ E_L_R
    sol_R = S_R_inv @ rhs_R
    elmr_store.M_R = M_R
    elmr_store.E_L_R = E_L_R

    return sol_R


def F_imagt_reweighted(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha, E_subtract, regulator, svd_cut, reweighting_prob, elmr_store, momentum_alpha=0.0, momentum_k=0, el_clip=0.0):
    # Born-sampling reweighted RHS: the main ITE samples p_born = |psi|^2, so M / E_L are
    # reweighted by sqrt(p) (vs. F_imagt, which assumes the |H psi|^2 sampling of the initial ITE).
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    p = reweighting_prob(sample_space)

    M_R = get_M(sample_space, model)
    with torch.no_grad():
        E_L_R = H(sample_space, model, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha, momentum_alpha=momentum_alpha, momentum_k=momentum_k).flatten()

    sqrt_p = torch.sqrt(p)
    M_R = torch.einsum("ij,i->ij", M_R, sqrt_p)
    E_L_R = E_L_R * sqrt_p

    # Optional Umrigar-style local-energy clipping (el_clip=0.0 -> off, the default, so every
    # existing caller is bit-identical). E_L_R,i is the local energy of walker i up to a sign and
    # 1/sqrt(N); it enters the normal equations QUADRATICALLY, so a single walker landing near a
    # node of psi (where E_loc = H psi / psi diverges) can dominate the fit outright and send
    # |sol| to ~40x its usual size, which an explicit Euler step turns into a destroyed state.
    # Capping |E_L| at el_clip * median(|E_L|), sign preserved, removes that failure mode.
    if el_clip > 0:
        cap = el_clip * torch.abs(E_L_R).median()
        E_L_R = torch.clamp(E_L_R, min=-cap, max=cap)

    S_R = M_R.adjoint() @ M_R
    S_R_regulated = S_R + torch.eye(S_R.shape[0]) * regulator
    S_R_inv = get_svd_inverse_cut(S_R_regulated, threshold=svd_cut)

    rhs_R = -M_R.adjoint() @ E_L_R
    sol_R = S_R_inv @ rhs_R
    elmr_store.M_R = M_R
    elmr_store.E_L_R = E_L_R

    return sol_R


def F_realt(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha, E_subtract, regulator, svd_cut, elmr_store, weights=None, center=False):
    r"""Dirac-Frenkel real-time TDVP step for the two-head ansatz

        |Psi> = |Psi_r> + i|Psi_i>

    with *real* parameters split into a real-head block theta^R and an imag-head
    block theta^I (model.re_view()/im_view()). With independent heads the
    equations of motion block-diagonalise to

        S^R \dot{\theta}^R =  (M^R)^T \vec{E}^{loc,I}
        S^I \dot{\theta}^I = -(M^I)^T \vec{E}^{loc,R}

    where M^R = d Psi_r / d theta^R, M^I = d Psi_i / d theta^I,
    E^{loc,R} = H Psi_r, E^{loc,I} = H Psi_i. (Imaginary time, F_imagt, solves
    S \dot\theta = -M^T E^{loc} on a single real head; real time differs only by
    the cross-coupling of the heads and the signs above -- the i in d_t Psi = -i H Psi.)

    Returns \dot\theta = concat(\dot\theta^R, \dot\theta^I), aligned with
    get_params(model) (real-head block first, then imag-head block).

    Importance reweighting: pass weights = the per-sample MC weights w_i = 1/(N p(x_i));
    sqrt(w_i) is folded into the rows of M and into E^{loc} so S = M^T M and the force
    M^T E reproduce the reweighted estimators. weights=None recovers the unweighted baseline.

    center selects the S/F centering scheme:
    - center=False: historical uncentered behaviour (F pseudo-centered by the FIXED E_subtract).
    - center="block" (or True): per-block rank-1 centering. TESTED: destabilizes. Kept for record.
    - center="joint": gauge-correct centering; global phase/norm gauged away (spectral lines
      then shift by the running <E> instead of E_subtract).
    """
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    re_view = model.re_view()
    im_view = model.im_view()

    M_R = get_M(sample_space, re_view)
    M_I = get_M(sample_space, im_view)

    with torch.no_grad():
        E_L_R = H(sample_space, re_view, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha).flatten()
        E_L_I = H(sample_space, im_view, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha).flatten()

    if weights is not None:
        sw = torch.sqrt(weights).reshape(-1, 1)
        M_R = M_R * sw
        M_I = M_I * sw
        E_L_R = E_L_R * sw.flatten()
        E_L_I = E_L_I * sw.flatten()

    if center:
        with torch.no_grad():
            psi_r = re_view(sample_space).flatten()
            psi_i = im_view(sample_space).flatten()
        if weights is not None:
            psi_r = psi_r * sw.flatten()
            psi_i = psi_i * sw.flatten()

    if center == "joint":
        n = sample_space.shape[0]
        M = torch.zeros(2 * n, M_R.shape[1] + M_I.shape[1], dtype=M_R.dtype)
        M[:n, :M_R.shape[1]] = M_R
        M[n:, M_R.shape[1]:] = M_I
        b = torch.cat([E_L_I, -E_L_R])
        u1 = torch.cat([psi_r, psi_i]); u1 = u1 / u1.norm()
        u2 = torch.cat([-psi_i, psi_r]); u2 = u2 / u2.norm()
        for u in (u1, u2):
            M = M - u.reshape(-1, 1) @ (u.reshape(1, -1) @ M)
            b = b - u * (u @ b)
        S = M.adjoint() @ M + torch.eye(M.shape[1]) * regulator
        sol = get_svd_inverse_cut(S, threshold=svd_cut) @ (M.adjoint() @ b)
        sol_R, sol_I = sol[:M_R.shape[1]], sol[M_R.shape[1]:]
        elmr_store.M_R = M[:n, :M_R.shape[1]]
        elmr_store.M_I = M[n:, M_R.shape[1]:]
        elmr_store.E_L_R = -b[n:]
        elmr_store.E_L_I = b[:n]
        velocity = {}
        offset = 0
        for p in re_view.parameters():
            nn = p.numel(); velocity[id(p)] = sol_R[offset:offset + nn]; offset += nn
        offset = 0
        for p in im_view.parameters():
            nn = p.numel(); velocity[id(p)] = sol_I[offset:offset + nn]; offset += nn
        return torch.cat([velocity[id(p)] for p in model.parameters()])

    if center:   # "block" / True: per-block rank-1 centering (destabilizes; kept for record)
        psi_r = psi_r.reshape(-1, 1)
        psi_i = psi_i.reshape(-1, 1)
        M_R   = M_R   - psi_r @ (psi_r.adjoint() @ M_R)   / (psi_r.adjoint() @ psi_r)
        E_L_I = E_L_I - (psi_r.flatten() * (psi_r.flatten() @ E_L_I) / (psi_r.flatten() @ psi_r.flatten()))
        M_I   = M_I   - psi_i @ (psi_i.adjoint() @ M_I)   / (psi_i.adjoint() @ psi_i)
        E_L_R = E_L_R - (psi_i.flatten() * (psi_i.flatten() @ E_L_R) / (psi_i.flatten() @ psi_i.flatten()))

    S_R = M_R.adjoint() @ M_R + torch.eye(M_R.shape[1]) * regulator
    S_I = M_I.adjoint() @ M_I + torch.eye(M_I.shape[1]) * regulator

    sol_R = get_svd_inverse_cut(S_R, threshold=svd_cut) @ (M_R.adjoint() @ E_L_I)
    sol_I = get_svd_inverse_cut(S_I, threshold=svd_cut) @ (-(M_I.adjoint() @ E_L_R))

    elmr_store.M_R = M_R
    elmr_store.M_I = M_I
    elmr_store.E_L_R = E_L_R
    elmr_store.E_L_I = E_L_I

    velocity = {}
    offset = 0
    for p in re_view.parameters():
        n = p.numel(); velocity[id(p)] = sol_R[offset:offset + n]; offset += n
    offset = 0
    for p in im_view.parameters():
        n = p.numel(); velocity[id(p)] = sol_I[offset:offset + n]; offset += n
    return torch.cat([velocity[id(p)] for p in model.parameters()])

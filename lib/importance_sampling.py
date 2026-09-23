import torch
import numpy as np


def continue_bounded_importance_sample_with_radial(probability, sample, boundary, proposal_sigma, radial_proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(2*ndecorr)

    for k in range(ndecorr):
        # Do a radial update first
        gamma = torch.randn_like(sample) * radial_proposal_sigma
        gamma[:, 1:] = gamma[:, :1]
        update = torch.exp(gamma)
        updated_sample = sample * update 

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)

        alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

        sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
        acceptance_rate[2*k] = np.mean((alpha >= accept_p).numpy())
        p_old = prob(sample)
        
        
        # Now a random walk MCMC
        update = torch.randn_like(sample) * proposal_sigma
        updated_sample = sample + update

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)
        update[torch.where(p / p_old < accept_p)] = 0
        acceptance_rate[2*k + 1] = np.mean((p / p_old >= accept_p).numpy())

        sample += update
        p_old = prob(sample)
    return sample, p_old, acceptance_rate


def continue_bounded_importance_sample_radial(probability, sample, boundary, radial_proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(ndecorr)

    for k in range(ndecorr):
        # Do a radial update
        gamma = torch.randn_like(sample) * radial_proposal_sigma
        gamma[:, 1:] = gamma[:, :1]
        update = torch.exp(gamma)
        updated_sample = sample * update 

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)

        alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

        sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
        acceptance_rate[k] = np.mean((alpha >= accept_p).numpy())
        p_old = prob(sample)

    return sample, p_old, acceptance_rate


def radial_step(probability, sample, boundary, radial_proposal_sigma):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    p_old = prob(sample)
    n_samples = sample.shape[0]

    gamma = torch.randn_like(sample) * radial_proposal_sigma
    gamma[:, 1:] = gamma[:, :1]
    update = torch.exp(gamma)
    updated_sample = sample * update 

    p = prob(updated_sample)
    accept_p = torch.rand(n_samples).to(torch.double)

    alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

    sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
    acceptance_rate = np.mean((alpha >= accept_p).numpy())

    return sample, acceptance_rate


def HMC_step(S, X_current, eps, n_steps, integrator, boundary=None):
    X_current = X_current.detach()
    X_current.requires_grad = False
    P_current = torch.randn_like(X_current)
    H_before = .5 * (P_current**2).sum(dim=1) + S(X_current)
    X_before = torch.clone(X_current)
    
    def F_hmc(y):
        y_agrad = torch.clone(y)
        y_agrad.requires_grad = True
        y_agrad.grad = None
        Sy = S(y_agrad)
        Sy.sum().backward()
        return -y_agrad.grad

    for _ in range(n_steps):
        X_current, P_current = integrator(X_current, P_current, eps, F_hmc, ())

    H_after = .5 * (P_current**2).sum(dim=1) + S(X_current)
    accept_probability = torch.minimum(
        torch.ones_like(H_before),
        torch.exp(-(H_after - H_before))
    )

    if boundary is not None:
        accept_probability[torch.where( torch.sqrt((X_current**2).sum(axis=-1)) > boundary)] = 0

    accept = accept_probability > torch.rand_like(accept_probability)
    X_current[~accept] = X_before[~accept]
    return X_current, torch.mean(accept.to(torch.float)).item()


def continue_bounded_importance_sample(probability, sample, boundary, proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(ndecorr)

    for k in range(ndecorr):
        update = torch.randn_like(sample) * proposal_sigma
        updated_sample = sample + update

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)
        update[torch.where(p / p_old < accept_p)] = 0
        acceptance_rate[k] = np.mean((p / p_old >= accept_p).numpy())

        sample += update
        p_old = prob(sample)
    return sample, p_old, acceptance_rate


def replace_inverse_prob_outliers(p, sample, boundary, factor=10.0):
    """Remove importance-weight tail outliers (rejuvenation).

    When the state moves quickly, configs drawn from the previous state can land in a low-p region
    where 1/p (and the HMC action S=-log p) blows up. Flag configs with 1/p(x) > factor*median(1/p)
    (and any with p=0) and replace each with a randomly chosen non-outlier config. Follow with
    HMC/RWM sweeps to decorrelate the duplicates. Returns (sample, n_replaced).
    """
    with torch.no_grad():
        prob = p(sample).squeeze().clone()
        prob[torch.sqrt((sample ** 2).sum(axis=-1)) > boundary] = 0.0
        inv = 1.0 / prob                         # +inf where p == 0
        finite = inv[torch.isfinite(inv)]
        m = finite.median() if finite.numel() > 0 else torch.tensor(1.0, dtype=inv.dtype)
        outlier = ~(inv <= factor * m)           # True for >threshold, +inf or nan
        n_out = int(outlier.sum())
        if 0 < n_out < sample.shape[0]:
            good = (~outlier).nonzero(as_tuple=True)[0]
            repl = good[torch.randint(len(good), (n_out,))]
            sample = sample.clone()
            sample[outlier] = sample[repl]
    return sample, n_out


def predecorrelate_low_prob(p, sample, boundary, proposal_sigma, factor=10.0, max_sweeps=50):
    """Extra random-walk updates that walk low-probability samples uphill.

    When the state moves quickly, configs drawn from the previous state can be left in a low-p region
    where 1/p (importance weight) and the HMC force -grad log p blow up. Rather than replacing such
    configs (which biases the ensemble), give the flagged configs extra random-walk Metropolis
    updates until they are no longer outliers, so the subsequent HMC step starts from well-supported
    configs with high acceptance.

    A config is flagged while 1/p(x) > factor*median(1/p) (including p=0). The proposal sigma doubles
    every 10 sweeps for the still-flagged subset (capped at 8x). Configs still flagged after
    max_sweeps sit in isolated stale pockets and are replaced by copies of random non-flagged configs
    (a last resort touching ~0.1% of the ensemble at the ~1000x-median threshold).

    Returns (sample, n_flagged_initially, n_sweeps_used, n_replaced).
    """
    with torch.no_grad():
        def prob(x):
            raw = p(x).reshape(-1)
            raw[torch.sqrt((x ** 2).sum(axis=-1)) > boundary] = 0.0
            return raw

        p_all = prob(sample)
        inv = 1.0 / p_all                        # +inf where p == 0
        finite = inv[torch.isfinite(inv)]
        m = finite.median() if finite.numel() > 0 else torch.tensor(1.0, dtype=inv.dtype)
        threshold = 1.0 / (factor * m)           # flagged while p < threshold
        flagged = ~(p_all >= threshold)          # True for low p, p=0, nan
        n0 = int(flagged.sum())

        n_sweeps = 0
        while int(flagged.sum()) > 0 and n_sweeps < max_sweeps:
            sigma = proposal_sigma * min(2 ** (n_sweeps // 10), 8)
            idx = flagged.nonzero(as_tuple=True)[0]
            sub = sample[idx]
            proposed = sub + torch.randn_like(sub) * sigma
            p_new = prob(proposed)
            accept = p_new / p_all[idx] >= torch.rand(len(idx), dtype=sample.dtype)
            inb = torch.sqrt((proposed ** 2).sum(axis=-1)) <= boundary
            accept |= (p_all[idx] == 0) & inb
            acc_idx = idx[accept]
            sample[acc_idx] = proposed[accept]
            p_all[acc_idx] = p_new[accept]
            flagged[acc_idx] = ~(p_all[acc_idx] >= threshold)
            n_sweeps += 1

        n_replaced = int(flagged.sum())
        if 0 < n_replaced < sample.shape[0]:
            stuck = flagged.nonzero(as_tuple=True)[0]
            good = (~flagged).nonzero(as_tuple=True)[0]
            sample[stuck] = sample[good[torch.randint(len(good), (n_replaced,))]]
    return sample, n0, n_sweeps, n_replaced

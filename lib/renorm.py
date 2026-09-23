"""Renormalization to lattice units (a_{I,b} = 1).

The lattice scalar-field Hamiltonian is

    H = sum_n  1/2 Pi^2(n)
             + 1/2 m_b^2 Phi^2(n)
             - 1/2 a_Ib^2 Phi(n) (Phi(n-1) + Phi(n+1) - 2 Phi(n))
             + lbd_b/24 Phi^4(n).

Code-parameter convention (quadratic couplings are passed already squared):

    bare_mass   = m_b^2
    ainvsquared = a_Ib^2
    lbd         = lbd_b      (enters linearly)

We rescale the fields Phi = c*Phi~, Pi = Pi~/c (preserving [Phi, Pi] = i) and the
whole Hamiltonian H~ = s*H, requiring the hopping coefficient to become 1 and the
kinetic coefficient to stay 1/2. This gives

    c^2 = a_Ib^-1 ,    s = a_Ib^-1 = 1 / sqrt(ainvsquared) .

Energies are then measured in units of the lattice constant: E~ = E / sqrt(ainvsquared).
The additive, energy-scale symmetry knobs (site-parity ``alpha`` and momentum ``malpha``)
rescale the same way as the energy.
"""

# --- Old reference theory (pre-renormalization), in code-parameter convention ----------
# "Free theory" that, in the old definition, is a_Ib^2 = 18, m_b = 1, lbd_b = 0.
A2_FREE = 18.0          # old ainvsquared of the unified free theory

# --- Renormalized parameter sets (new units, ainvsquared = 1) ---------------------------
# bare_mass~ = m_b^2 / a_Ib^2 = 1 / 18. Rounded to a fixed precision so that the value used
# as a Snakemake wildcard string is identical everywhere it appears.
BARE_MASS = round(1.0 / A2_FREE, 7)   # 0.0555556
AINVSQUARED = 1.0
LBD_FREE = 0.0
LBD_WEAK = 0.1                        # weak branch, specified directly in new units
LBD_STRONG = 0.9                     # strong branch, specified directly in new units
# Strong branch has its own bare mass (strong, m_b^2 < 0); free/weak share BARE_MASS.
BARE_MASS_STRONG = -0.2

# Rescaling factor for energies and for the energy-scale knobs alpha / malpha.
SCALE = A2_FREE ** -0.5               # 1 / sqrt(18)


def to_renorm(bare_mass, lbd, ainvsquared):
    """Old -> new: absorb a_Ib (set ainvsquared = 1).

    Returns (bare_mass_new, lbd_new, 1.0).
    """
    return bare_mass / ainvsquared, lbd / ainvsquared ** 1.5, 1.0


def to_old(bare_mass_new, lbd_new, ainvsquared):
    """New -> old at a chosen ainvsquared (= a_Ib^2).

    The new Hamiltonian does not know a_Ib; pick one to recover the old couplings.
    Returns (bare_mass_old, lbd_old).
    """
    return bare_mass_new * ainvsquared, lbd_new * ainvsquared ** 1.5


def energy_to_new(E_old, ainvsquared):
    """Old energy -> new (lattice) units."""
    return E_old / ainvsquared ** 0.5


def energy_to_old(E_new, ainvsquared):
    """New (lattice) energy -> old units."""
    return E_new * ainvsquared ** 0.5


def coupling_to_new(c_old, ainvsquared):
    """Energy-scale symmetry knob (alpha / malpha): old -> new units."""
    return c_old / ainvsquared ** 0.5


def coupling_to_old(c_new, ainvsquared):
    """Energy-scale symmetry knob (alpha / malpha): new -> old units."""
    return c_new * ainvsquared ** 0.5

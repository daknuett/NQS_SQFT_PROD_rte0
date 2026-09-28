import os
import sys

sys.path.insert(0, os.path.abspath("lib"))
from renorm import BARE_MASS, AINVSQUARED, LBD_FREE

MODULE_PATH = os.path.abspath("lib")
MPLSTYLE    = os.path.abspath("assets/notes.mplstyle")

NDOF          = 8
BARE_MASS_HERE   = BARE_MASS
AINVSQUARED_HERE = AINVSQUARED
LBD_HERE      = LBD_FREE
MODEL_LAYOUT      = "C8R4E"
COMPRESSED_LAYOUT = "C8R4E"
ENVELOPE_INIT = 0.1
E_VAC  = 5.22206                    # vacuum energy subtracted during the evolution
SEED   = 2

UPSTREAM = os.path.abspath(
    "../../ref-workspace-A/01_01_spectrum_free/data/8_0.0555556_1.0_0.0/C8R4E")
M0_SELECTOR = "0.942809_0.0_0_500_10.0"
M1_SELECTOR = "0.0_-8.1687_1_500_10.0"
PREP_STAMP  = "20.0_2000"

COMPRESS_HYPER = dict(
    module_path = MODULE_PATH, envelope = ENVELOPE_INIT, model_layout = MODEL_LAYOUT,
    compressed_layout = COMPRESSED_LAYOUT,
    boundary = 10.0, n_samples = 1000, sampling_rwr_sigma = 0.4, sampling_rwr_sweeps = 7,
    sampling_sigma_radial = 1.6, sampling_trajs_equilibrate = 20,
    n_epochs = 4000, lr = 1e-3, lr_decay_gamma = 0.9995, grad_clip = 1.0,
    eval_every = 50, n_equil_eval = 10,
)
RTE_ENGINE = dict(
    module_path = MODULE_PATH, envelope = ENVELOPE_INIT,
    regulator = 1e-4, svd_cut = 1e-4, n_samples = 1300, boundary = 10.0, save_every_t = 0.2,
    sampling_rwr_sigma = 0.4, sampling_sigma_radial = 1.6, n_rwr_prime = 2,
    sampling_trajs_equilibrate = 10, sampling_trajs_decorr = 4,
    n_hmc = 1, hmc_eps = 0.1, hmc_n_lf = 5,
    low_p_factor = 1000, low_p_max_sweeps = 100,
)
GT_OFFLINE = dict(
    module_path = MODULE_PATH, envelope = ENVELOPE_INIT, model_layout = COMPRESSED_LAYOUT,
    n_trials = 20, n_samples = 1000, boundary = 10.0,
    sampling_rwr_sigma = 0.4, sampling_rwr_sweeps = 7,
    sampling_sigma_radial = 1.6, sampling_trajs_equilibrate = 10,
)

PARAMS = "{ndof}_{bare_mass}_{ainvsquared}_{lbd}"
RTE    = "data/rte/" + PARAMS + "/{E_subtract}"
PLOTS  = "plots/rte/" + PARAMS + "/{E_subtract}"
STAMP  = "{t_stop}_{steps}_{seed}"

wildcard_constraints:
    ndof = r"\d+", bare_mass = r"-?\d+\.?\d*", ainvsquared = r"\d+\.?\d*",
    lbd = r"\d+\.?\d*", E_subtract = r"-?\d+\.?\d*",
    t_stop = r"\d+\.?\d*", steps = r"\d+", seed = r"\d+",


rule compress_state_B:
    input:
        m0 = f"{UPSTREAM}/{M0_SELECTOR}/models/model_{PREP_STAMP}_{{seed}}.pt",
        m1 = f"{UPSTREAM}/{M1_SELECTOR}/models/model_{PREP_STAMP}_{{seed}}.pt",
    output:
        "data/compressed_input_states/{ndof}/B/model_{seed}.pt"
    params:
        **COMPRESS_HYPER
    script:
        "scripts/03_prepare_states/02_compress_B.py"


rule real_time_evolution:
    input:
        "data/compressed_input_states/{ndof}/B/model_{seed}.pt"
    output:
        RTE + "/gt/gt_" + STAMP + ".npy",
        RTE + "/mfe/mfe_" + STAMP + ".npy",
        RTE + "/models/model_" + STAMP + ".pt",
    params:
        **RTE_ENGINE
    script:
        "scripts/04_RTE/01_rte_gt.py"


rule gt_offline:
    input:
        RTE + "/models/model_" + STAMP + ".pt",
    output:
        RTE + "/gt_offline/gt_" + STAMP + ".npz",
    params:
        **GT_OFFLINE
    script:
        "scripts/04_RTE/02_gt_offline.py"


rule plot_gt:
    input:
        RTE + "/gt/gt_" + STAMP + ".npy",
    output:
        PLOTS + "/gt_" + STAMP + ".pdf",
    params:
        mplstyle = MPLSTYLE,
    script:
        "scripts/04_RTE/03_plot_gt.py"

rule plot_gt_with_errors:
    input:
        RTE + "/gt/gt_" + STAMP + ".npy",
        RTE + "/mfe/mfe_" + STAMP + ".npy",
        RTE + "/gt_offline/gt_" + STAMP + ".npz",
    output:
        PLOTS + "/gtwitherror_" + STAMP + ".pdf",
        PLOTS + "/gterror_" + STAMP + ".pdf",
    params:
        mplstyle = MPLSTYLE,
    notebook:
        "scripts/04_RTE/03_plot_gt_with_errors.py.ipynb"

PARAMS_F = f"{NDOF}_{BARE_MASS_HERE}_{AINVSQUARED_HERE}_{LBD_HERE}"
PARAMS_S = f"{NDOF}_{-0.2}_{AINVSQUARED_HERE}_{0.9}"

rule all:
    default_target: True
    input:
        f"plots/rte/{PARAMS_F}/{E_VAC}/gtwitherror_1.0_100_{SEED}.pdf",   # delta = 1e-2
        f"plots/rte/{PARAMS_F}/{E_VAC}/gtwitherror_25.0_2500_{SEED}.pdf",   # delta = 1e-2
        #f"plots/rte/{PARAMS_C}/{E_VAC}/gt_25.0_5000_{SEED}.pdf",   # delta = 0.5e-2
        f"plots/rte/{PARAMS_F}/{E_VAC}/gtwitherror_25.0_1250_{SEED}.pdf",   # delta = 2e-2
        #f"plots/rte/{PARAMS_S}/{4.9198}/gtwitherror_5.0_250_{SEED}.pdf",
        f"plots/rte/{PARAMS_S}/{4.9198}/gtwitherror_5.0_500_{SEED}.pdf",
        f"plots/rte/{PARAMS_S}/{4.9198}/gtwitherror_5.0_1000_{SEED}.pdf",
        f"plots/rte/{PARAMS_S}/{4.9198}/gtwitherror_5.0_2000_{SEED}.pdf",

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
plt.style.use(snakemake.params.mplstyle)

plt.rc('text.latex', preamble=r"\usepackage{braket}")

t_stop = float(snakemake.wildcards.t_stop)
steps  = int(snakemake.wildcards.steps)

gt = np.load(snakemake.input[0])
t  = np.linspace(0, t_stop, steps, endpoint=False)


E0 = 0.2358
E1 = 0.801
gt_analytical = lambda t: 1 / 2 * (np.exp(-1j * E0 * t) + np.exp(-1j * E1 * t))

fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
for ax, (lab, y, ref) in zip(axes, [
        (r"$|G(t)|$",            np.abs(gt), np.abs(gt_analytical(t))),
        (r"$\mathrm{Re}\,G(t)$", gt.real, gt_analytical(t).real),
        (r"$\mathrm{Im}\,G(t)$", gt.imag, gt_analytical(t).imag)]):
    ax.plot(t, y)
    ax.plot(t, ref, "k")

    ax.set_ylabel(lab)

axes[0].set_title("$G(t) = \\braket{\\Psi(0)|\\Psi(t)}$")
axes[-1].set_xlabel("real time $t$")
fig.tight_layout()
fig.savefig(snakemake.output[0])

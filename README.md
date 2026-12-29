# Loop1

Code for the paper *Realizability and state sensitivity of looped Transformers under repeated final-target supervision*.

The paper characterizes when a weight-shared update trained against the final target at every loop can meet the targets of all loops, and proves lower bounds on its excess risk and on its one-step response to state perturbations when it cannot. The scripts here recompute the exact quantities in the paper, build the Transformer constructions used in the proofs, and run the training experiments behind Tables 2 and 3 and Figures 1 to 3. Symbols and equation numbers follow the paper.

## Requirements

- Python 3.10 or later
- PyTorch (float64 is used throughout), NumPy, SciPy, Matplotlib; see `requirements.txt`

`verify_exact.py` needs only the Python standard library. The software versions used for the reported numbers are listed in Section 5 of the paper. The verification scripts and `exp1`, `exp2` and `exp4` run on a CPU in a few minutes. `exp3` trains 60 small models for the scalar task and 90 for the copying task, `exp5` trains 192 and 90, `exp6` trains 576 for the scalar task, and all three use a GPU when one is available.

## Usage

Each script is run from the repository root without arguments, checks its results with assertions, and stops at the first failed assertion.

```bash
python verify_exact.py
python verify_network.py

python exp1_exact_and_bounds.py
python exp2_perturbation_and_network.py
python exp3_gpu_training_dynamics.py
python exp4_ring_reset_and_threshold.py
python exp5_controls_and_same_length.py
python exp6_sum_initial_state_and_depth.py
python generate_figures.py
```

`exp1`–`exp6` each write a file `<script name>_results.json` to the working directory. `generate_figures.py` reads the files of `exp1`–`exp4` and `exp6` and writes the figures to `figures/`. The result files of the runs reported in the paper are included in the repository; running a script again overwrites its file.

## Scripts

| Script | Content | Results in the paper |
|---|---|---|
| `verify_exact.py` | Exact rational enumeration: $A_3 = 1/15$, $\Pr(E) = 1/4$, the 28-row table of Eq. (18) with secant gain $L$ and excess risk $\Phi(L)$, and the copying rules $f_\pm$ for $r = 1,\dots,5$ | Proposition 2, Theorems 2 and 3 |
| `verify_network.py` | Width-32 looped Transformer realizing the table of Eq. (18), and width-$16(r+1)$ copying blocks, in float64 | Proposition 3, Theorem 3, Table 2 |
| `exp1_exact_and_bounds.py` | $A_2 = 0$; third-loop error $1/4$; $A_4 = 1/12$ for three-term summation; first-loop indicator; constants $\alpha_K(G)$, $\beta_K(G)$; numerical minimization below the threshold; McShane extension | Proposition 2, Remark 2, Corollary 1, Eq. (19), Subsection 4.1 |
| `exp2_perturbation_and_network.py` | Table 2 with $L = 64$ added; ring lengths $n \in \{4,6,8,10\}$; responses to the reference pullback and to Gaussian noise of equal RMS norm; copying blocks unrolled to depth 20 | Table 2, Theorems 1 and 3 |
| `exp3_gpu_training_dynamics.py` | AdamW training on scalar summation (48 runs, 84 evaluation records, and two controls) and on copying with supervised prefix $K = 1,\dots,r+2$ | Figures 1 and 2 |
| `exp4_ring_reset_and_threshold.py` | Threshold $3L(L-1)^2 = 5$, $L_* \approx 1.92941823$; exact check at $L = 2$; $A_4$ for several constant initial states; whole-ring reset perturbation against random directions of equal norm | Theorem 2, Remarks 1 and 2 |
| `exp5_controls_and_same_length.py` | Scalar summation under one training protocol for four variants: the baseline, a first-loop indicator, the initial state $z^0 = 1/2$, and one unsupervised state coordinate; copying models unrolled to depth 15 on the training ring and on a ring of length 9 | Section 5 (copying; the scalar runs are repeated in `exp6`) |
| `exp6_sum_initial_state_and_depth.py` | Scalar summation with the initial states $z^0 \in \{0, 0.01, 0.05, 0.2, 0.5, 0.95\}$, a first-loop indicator, and one unsupervised state coordinate; each model unrolled to loop 15; runs with four and six supervised loops; a control with the predecessor biases initialized at zero | Propositions 4 and 5, Table 3, Figure 3 |
| `generate_figures.py` | Figures 1 to 3 with English and Chinese labels | Figures 1 to 3 |

Scripts and result files use `lap` in some variable names and JSON keys; it denotes one loop of the shared block.

## Verification protocol

[VERIFICATION.md](VERIFICATION.md) describes the two verification scripts step by step: the data layout, the order of the computations, the numerical settings, and what to inspect when a check fails.

## License

The code is released under the [MIT License](LICENSE).

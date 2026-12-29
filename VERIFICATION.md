# Verification protocol

The proofs are given in full in the paper. This document explains how the formulas and constructions are recomputed by two scripts. Neither script trains a model. Symbols and equation numbers follow the paper.

- `verify_exact.py` uses only the Python standard library and works with rational numbers and integer enumeration.
- `verify_network.py` requires PyTorch. It sets the weights of the shared block by hand and evaluates the block in double precision.

The two scripts are independent. The rows $L = 4, 8, 16, 32$ of Table 2 of the paper can be recomputed from their output; the rows $L = 2$ and $L = 64$ are computed by `exp4` and `exp2`.

## 1. Rational arithmetic

**Setup.** Run `verify_exact.py` with Python 3.10 or later and keep the assertions enabled. The signs are ordered as the position itself, its predecessor, the predecessor of the predecessor, and one more predecessor. Indices are taken modulo the ring length. In each loop all positions read the old state first and are then replaced simultaneously. For the scalar task, $n = 4$ covers all four-sign configurations that matter for three loops; a longer ring adds no new type of local information.

**Computation.** The reference rows of the three loops are grouped by static information and dynamic input. The target variance is computed within each group and averaged with the group frequencies, which gives $A_3 = 1/15$; the frequency of the event $E$ is $1/4$. The candidate table is then generated from Eq. (18). Rows with equal keys are compared for conflicts, and the largest secant is taken over all pairs of rows with the same $s$. Finally the table is unrolled freely, each loop receiving the actual state of the previous loop, and $R_3$ is computed from the final labels. Subtracting $1/3$ gives a value that is compared with Eq. (14). The risk obtained in this way never calls the lower-bound formula.

**Interpretation.** The construction shows that one solution attains the lower bound. That every model obeys the bound follows from Eqs. (15)–(17). For the copying task both rules are run; they agree on the first $r$ loops and first differ at loop $r+1$. The two opposite continuations establish necessity in Theorem 3; sufficiency follows from the covering argument in the proof.

## 2. Floating-point evaluation of the attention block

**Network and numerical settings.** The script uses a CPU, double precision, one thread, exact GELU, $\varepsilon = 10^{-5}$ in LayerNorm, and no dropout. The orthonormal directions are differences of adjacent standard basis vectors divided by $\sqrt{2}$. The two active heads add the biases $-\log 3$ and $\log 3$ to the predecessor. Every forward pass receives the unrounded output of the previous loop. No gradient step is taken in either task.

**Interpolation for the scalar task.** For each $L$ a CPU random generator is initialized with seed 123. It draws 4096 standard normal vectors in the first six directions, and each vector is normalized. The direction whose sorted projections have the largest minimum adjacent gap is selected; this gap is denoted $\pi_{\mathrm{gap}}$. With $\bar\pi_1 = \pi_1 - \pi_{\mathrm{gap}}$, $\bar\pi_j = \pi_{j-1} + (\pi_j - \pi_{j-1})/4$ and $\lambda = 32/\pi_{\mathrm{gap}}$, the linear system of Proposition 3 is solved directly. The script reports the condition number of the interpolation matrix, the error on the table, the deviation of the three-loop free rollout, and the deviation of the training risk. Choosing the projection improves the conditioning in finite precision; the labels are not used for training.

**Reference values.** The values in this paragraph are indicative and change in their last digits with the PyTorch version and the hardware; the software versions used for the numbers in the paper are listed in its Section 5. For $L = 4, 8, 16, 32$ the 2-norm condition numbers of the interpolation matrices are about 4319, 5058, 3351 and 5037. The largest absolute difference between the three-loop risk and $1/3 + \Phi(L)$ is about $1.11 \times 10^{-14}$. The scripts assert a trajectory error below $10^{-8}$ for the scalar task and below $10^{-9}$ for the copying task; these thresholds serve to detect implementation differences. The gains in Table 2 come from exact rational pairs of rows. Points that coincide in exact arithmetic are not split into two nearby points to estimate a secant.

## 3. When a check disagrees with the theory

| No. | Symptom | Check first | If the disagreement persists |
|---:|---|---|---|
| 1 | $A_3$ or $B_3$ differs | Equal weights for every position, loop and configuration; grouping after the static signs are fixed | Print the conditional frequencies of the zero pairs and a smallest counterexample; revisit the information sets and Proposition 2 |
| 2 | One key of the table has two outputs, or the largest secant exceeds $L$ | The assignment of $s'$, $\bar\delta_1$, $\bar\delta_3$, and the direction of the predecessor | If the rational counterexample stands, the equality claim of Theorem 2 has to be re-examined; check the lower-bound steps separately and keep the offending rows |
| 3 | The secants on the table are correct but the free-rollout risk differs from the formula | Simultaneous update; the state entering each loop; whether the total risk is computed against $Y$ before $B_3$ is subtracted | Report the difference of every term of Eq. (15) loop by loop to separate an error in the rollout from an error in the bound |
| 4 | Exact enumeration passes but the floating-point network deviates | Locate the layer: input embedding, the three normalizations, attention, interpolation matrix, free rollout | Report the condition number, the deviation per loop and the failing setting; higher precision or a larger projection gap can be tried, with the original result kept |
| 5 | The copying rules differ before loop $r+1$, or the sign is not reversed where it should be | $z_{i-1,r}$ is read from the predecessor before the update; the complement is $1 - \lvert z_{i-1,r}\rvert$; the input of the first loop is zero | Record the smallest $r$, $n$ and the full input configuration; a counterexample to the exact rule calls for a review of the necessity part of Theorem 3 |
| 6 | Additional random training does not find a solution attaining equality | Separate reachability by gradient methods, network capacity, the gain constraint, and the risk baseline | Report it as an observation about optimization; a claim of beating the lower bound requires checking the gain, extra memory, a clock input, and the training distribution |
| 7 | Ordinary random noise is not amplified noticeably | Compare random directions with the reference pullback of Theorem 1 and with the zero-pair reset of Theorem 2 | Report both responses; the worst-case statement does not require typical noise to have the same effect |

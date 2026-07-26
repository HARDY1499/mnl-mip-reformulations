# Comparison of MIP Reformulations of the Latent-Class MNL

A reproducible study comparing **three linear / mixed-integer reformulations** of the
multinomial logit (MNL) choice model with multiple customer segments (latent classes),
benchmarked for computational tractability on artificial data using
[GAMSPy](https://gamspy.readthedocs.io/).

M.Sc. Data Analytics and Decision Science project, RWTH Aachen. The
[Şen, Atamtürk & Kaminsky (2018)](https://doi.org/10.1287/opre.2017.1703) INFORMS paper
is used as the structural template.

## The three reformulations

| Tag | Source | Core idea |
|-----|--------|-----------|
| **MD** | Méndez-Díaz, Miranda-Bront, Vulcano & Zabala (2014), *Discrete Applied Math* 164:246–263 | Reciprocal variable + McCormick linearization + valid inequalities, solved by branch-and-cut. |
| **Haase** | Haase & Müller (2014), *EJOR* 232:689–691; tight bounds in Krohn, Müller & Haase (2021), *OR Spectrum* 43:59–87 | Probability-space / constant-substitution (IIA) reformulation — no bilinear term, no big-*M*. |
| **Şen** | Şen, Atamtürk & Kaminsky (2018), *Operations Research* | Same MILP backbone as MD + conic reformulation + capacity-aware (conditional) McCormick bounds. |

**Big picture.** MD and Şen share the *same* MILP backbone: introduce a reciprocal
variable `x_ℓ = 1 / denominator`, which creates a bilinear term `z_ℓj = x_ℓ · y_j`,
then linearize it with McCormick inequalities (which act as big-*M* constraints). MD adds
cutting planes; Şen adds a conic reformulation plus tighter capacity-aware bounds. **Haase
is different**: it never forms the reciprocal variable, working directly in probability
space via the MNL's constant-substitution (IIA) ratio.

## Project steps — all complete

1. **Unified notation** — all three models in one notation. ✅ [`docs/step1_unified_notation.pdf`](docs/step1_unified_notation.pdf), [`docs/unified_notation.md`](docs/unified_notation.md)
2. **Worked example (3 products)** — each reformulation reproduces the MNL choice probabilities. ✅ [`docs/step2_worked_example.pdf`](docs/step2_worked_example.pdf)
3. **McCormick inequalities** — envelope derivation, exactness at binary *y*, equivalence to big-*M*, and the full bound ladder. ✅ [`docs/step3_mccormick.pdf`](docs/step3_mccormick.pdf)
4. **Artificial data** — Şen's "Numerical Study" design. ✅ `src/data_generation.py`
5. **Solve & compare** — nine formulations, root gap / end gap / time / nodes. ✅ [`docs/step45_numerical_study.pdf`](docs/step45_numerical_study.pdf)

## Two findings worth knowing before you read the code

**Haase's probability space is Şen's reciprocal space, rescaled.** Under
`z^H_ℓj = v_ℓj·z_ℓj` and `s_ℓ = v_ℓ0·x_ℓ` the formulations map onto each other constraint by
constraint (Şen (17) ↔ Haase (12), MD (9) ↔ Krohn (25), …). Their LP relaxations agree to 1e-15.
So of the three "reformulations", only Şen's conic model is genuinely new — MD and Haase are one
big-*M* family in two coordinate systems.

**Adding a reward to Haase costs exactness.** Haase's mass constraint is an inequality, so
probability mass can be discarded for free. Harmless with the original market-capture objective
(`r ≡ 1`) and under `Σ y_j ≤ c`, but under `Σ y_j = c` with heterogeneous rewards the model becomes
a strict relaxation — 18.9× too high on a constructed instance. Krohn et al.'s tight bound (34)
repairs it, so that bound is not merely a speed-up but a correctness requirement.

Both are verified numerically by `python -m src.verify`.

## Repository layout

```
.
├── docs/                      # the four write-ups (tex + pdf)
│   ├── unified_notation.md
│   ├── step1_unified_notation.{tex,pdf}
│   ├── step2_worked_example.{tex,pdf}
│   ├── step3_mccormick.{tex,pdf}
│   └── step45_numerical_study.{tex,pdf}
├── src/
│   ├── bounds.py              # Step 3: every bound family, with validity conditions
│   ├── data_generation.py     # Step 4: artificial data (Şen Table 1 design)
│   ├── run_experiments.py     # Step 5: resumable grid runner, CSV + LaTeX output
│   ├── verify.py              # five verification suites vs brute force
│   ├── step2_verify_scipy.py  # Step 2 check via an independent scipy/HiGHS build
│   └── models/
│       ├── common.py          # solve harness: root gap / end gap / time / nodes
│       ├── md.py              # MD (2014) + Props 1-3 valid inequalities
│       ├── haase.py           # Haase (2014) + Krohn (2021) bound ladder
│       └── sen.py             # Şen (2018): MILP, MILP+MC, CONIC, CONIC+MC
├── data/                      # generated instances (git-ignored)
├── results/                   # solver output / comparison tables (git-ignored)
└── requirements.txt
```

## Setup and reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.verify                       # correctness: all five suites
python -m src.run_experiments --n 20 --L 5 --reps 3 --time-limit 8 \
    --out results/main.csv                 # the main grid  (sum_j y_j <= c)
python -m src.run_experiments --n 20 --L 5 --reps 3 --time-limit 8 \
    --equality --out results/equality.csv  # adds Krohn's tight bounds (= c)
python -m src.run_experiments --summarize results/main.csv
```

**On the solver.** The assignment names GAMSPy; this study uses **SCIP via PySCIPOpt** instead,
because it is licence-free at any model size *and* handles both the MILP formulations and Şen's
rotated-cone constraints — so all nine formulations run on the same solver, without which the
comparison would not be a comparison. Absolute times are therefore not comparable to Şen's Table 1,
but root gaps are a property of the formulation rather than the solver, so the central result
transfers intact. Discussed in §4 of the Step 4–5 write-up.

## Notation conventions

- `ℓ ∈ L` — latent class / customer segment; `j ∈ N` — product / facility.
- `ω_ℓ` — segment weight (= λ_ℓ in MD, = γ_i in Şen, **absent** in Haase's original).
- `r_ℓj` — reward (= w_j in MD, = ρ_ij in Şen, = 1 capture in Haase).
- `v_ℓj` — preference; `v_ℓ0` — no-purchase preference.
- `y_j ∈ {0,1}` — offer/open decision; `x_ℓ ≥ 0` — reciprocal denominator; `z_ℓj = x_ℓ y_j`; `s_ℓ` — no-choice mass (Haase only).

## Sources

The four source papers are copyrighted and are **not** redistributed in this repository.
Obtain them via their DOIs (see the table above).

## License

[MIT](LICENSE) — code and notation write-ups only.

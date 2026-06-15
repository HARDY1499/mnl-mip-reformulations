# Comparison of MIP Reformulations of the Latent-Class MNL

A reproducible study comparing **three linear / mixed-integer reformulations** of the
multinomial logit (MNL) choice model with multiple customer segments (latent classes),
benchmarked for computational tractability on artificial data using
[GAMSPy](https://gamspy.readthedocs.io/).

M.Sc. Marketing Analytics project, RWTH Aachen. The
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

## Project steps

1. **Unified notation** — all three models in one notation. ✅ See [`docs/unified_notation.md`](docs/unified_notation.md) (and the `.tex`/`.pdf` in `docs/`).
2. **Worked example (~3 products)** — verify each reformulation reproduces MNL choice probabilities.
3. **McCormick inequalities** — upper/lower bounds behaving like big-*M* constraints.
4. **Artificial data** — built from Şen's "Numerical Study" design.
5. **Solve & compare** — run MD, Haase, Şen on the datasets; tabular comparison (root gap, end gap, time, nodes).

## Repository layout

```
.
├── docs/                     # Step 1 unified notation (md + tex + pdf)
│   ├── unified_notation.md
│   ├── step1_unified_notation.tex
│   └── step1_unified_notation.pdf
├── src/
│   ├── data_generation.py    # Step 4: artificial data (Şen Table 1 design)
│   └── models/
│       ├── md.py             # MD (2014) reformulation
│       ├── haase.py          # Haase (2014/2021) reformulation
│       └── sen.py            # Şen et al. (2018) reformulation
├── data/                     # generated instances (git-ignored)
├── results/                  # solver output / comparison tables (git-ignored)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GAMSPy requires a GAMS backend; the free/community license caps model size, so keep test
instances small or fall back to an open solver (e.g. HiGHS) for scaling experiments.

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

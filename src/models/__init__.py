"""GAMSPy implementations of the three reformulations.

All three share the unified notation defined in ``docs/unified_notation.md``:

    ℓ ∈ L   latent class / segment
    j ∈ N   product / facility
    ω_ℓ     segment weight        (λ_ℓ in MD, γ_i in Şen, added for Haase)
    r_ℓj    reward                (w_j in MD, ρ_ij in Şen, 1 in Haase)
    v_ℓj    preference;  v_ℓ0  no-purchase preference
    y_j     offer/open decision ∈ {0,1}
    x_ℓ     reciprocal denominator (MD, Şen)
    z_ℓj    choice-probability mass (= x_ℓ y_j in MD/Şen)
    s_ℓ     no-choice mass (Haase only)

Each module exposes ``build_model(instance, **opts) -> gamspy.Model`` returning a
GAMSPy model ready to ``.solve()``, plus a ``solve(instance, **opts) -> dict`` helper
that returns the metrics tabulated in Step 5 (objective, root gap, end gap, time, nodes).
"""

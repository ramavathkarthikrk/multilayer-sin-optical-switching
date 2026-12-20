# Derivations behind the design rules

Every equation used in the code and the manuscript is derived here, step by step. Labels
(M1, R2, ...) match `src/measurement_model.py`, `src/optimisation.py` and the manuscript.

## 1. Waveguide and ring sensor

**Resonance condition.** An all-pass or add-drop ring of circumference L resonates when the
round-trip phase is a multiple of 2π: n_eff(λ, T) L = m λ.

**Thermal shift.** Differentiate at fixed m:

    L (∂n_eff/∂λ dλ + ∂n_eff/∂T dT) = m dλ = (n_eff L / λ) dλ
    ⇒ dλ/dT = λ (∂n_eff/∂T) / (n_eff − λ ∂n_eff/∂λ) = λ (dn_eff/dT) / n_g          (S)

using the group index n_g = n_eff − λ dn_eff/dλ. Thermal expansion of the silicon substrate
adds a smaller term, λ α_Si n_eff/n_g ≈ 3.4 pm/K (α_Si ≈ 2.6 × 10⁻⁶ /K), which we leave out of
S on purpose: a smaller S makes every bias and noise figure in kelvin larger, so leaving it out
is conservative (including it would lower those figures by about 20 %).

**Linewidth and Q.** For an all-pass ring with self-coupling r and round-trip amplitude a, the
FWHM in round-trip phase is Δθ = 2(1 − ra)/√(ra); with θ = 2π n_eff L/λ, |dθ/dλ| = 2π n_g L/λ²,
so Γ = Δλ = Δθ λ²/(2π n_g L) and Q_L = λ/Γ. For a symmetric add-drop ring replace ra by r²a.

**FSR.** FSR = λ²/(n_g L). For the TriPleX ADS ring at the minimum bend radius R = 100 µm
(L = 628 µm) and our n_g = 1.805: FSR = 2.12 nm.

## 2. MZI switch element with imperfect couplers

Coupler: C(κ) = [[√(1−κ), i√κ], [i√κ, √(1−κ)]]; phase on the upper arm P(φ) = diag(e^{iφ}, 1);
MZI: M = C(κ₂) P(φ) C(κ₁). With s_k = √κ_k, c_k = √(1−κ_k):

    M₀₀ = c₁c₂ e^{iφ} − s₁s₂,     M₁₀ = i (s₂c₁ e^{iφ} + c₂s₁)

* Bar state (in 0 → out 0): |M₀₀| is largest at φ = π, giving |M₀₀| = c₁c₂ + s₁s₂ and leakage
  ε_bar = |M₁₀|² = (c₂s₁ − s₂c₁)² = (√(κ₁(1−κ₂)) − √(κ₂(1−κ₁)))².
* Cross state (in 0 → out 1): φ = 0, ε_cross = (c₁c₂ − s₁s₂)² = (√((1−κ₁)(1−κ₂)) − √(κ₁κ₂))².

With κ_k = ½ + δ_k and |δ| ≪ 1: √(½+a)(½−b) ≈ ½ + (a−b)/2, so

    ε_bar ≈ (δ₁ − δ₂)²,      ε_cross ≈ (δ₁ + δ₂)².                                 (E1)

If δ₁, δ₂ ~ N(0, σ_κ²) with correlation ρ (couplers on one chip share part of their error):
⟨ε_bar⟩ = 2σ_κ²(1−ρ), ⟨ε_cross⟩ = 2σ_κ²(1+ρ). Correlated errors therefore make the bar state
good and the cross state bad, which matches the bar/cross asymmetry reported by Zhu et al.
(IEEE Photonics J. 2018).

## 3. Leakage through a tree

Binary tree with s = log₂ n stages. To first order, the light that reaches the detector from
an unselected port has passed exactly one element in its "wrong" state.

* **OS (broadcast + output tree).** All n rings are lit. At stage k the unselected sub-tree
  merges through one element whose wrong input passes ε_k. Summing over stages:
  X ≈ Σ_k ε_k ≈ s ε (incoherent power), A ≈ Σ_k √ε_k ≈ s √ε (coherent field, worst phase).
* **IS (input tree + passive combiner).** The laser reaches unselected rings with field √ε_k;
  the passive combiner passes every ring equally, so the same X ≈ s ε and A ≈ s √ε.
* **DS (input and output trees set to the same port).** A path from laser to detector through
  an unselected ring must take a wrong turn in the input tree AND in the output tree. Both
  wrong turns are at the same stage (the ring sits in the sub-tree that was skipped), so the
  field is √ε_in,k √ε_out,k and A ≈ s ε, X ≈ s ε² — second order.

## 4. Noise: Cramér–Rao bound for the resonance position (M1)

Model: f(λ) = B − D_p/(1 + u²), u = 2(λ − λ₀)/Γ, sampled at spacing δ with white noise of
standard deviation σ_n per sample. The Fisher information for λ₀ is

    I = Σ (∂f/∂λ₀)² / σ_n²,   ∂f/∂λ₀ = −(4D_p/Γ) u/(1+u²)²
      ≈ (1/δ) ∫ (16D_p²/Γ²) u²/(1+u²)⁴ (Γ/2) du / σ_n² = (1/δ)(8D_p²/Γ)(π/16)/σ_n² = π D_p²/(2δΓσ_n²)

(∫ u²/(1+u²)⁴ du = π/16 over the real line; the even parameters B, D_p, Γ are orthogonal to
the odd derivative, so they do not inflate the bound). Hence σ_λ ≥ √(2δΓ/π) σ_n/D_p.
If the laser sweeps a window W in a dwell τ with M samples, δ = W/M and the per-sample noise is
σ_n = σ_rel √(M/(2τ)) (σ_rel: noise density relative to the signal, per √Hz; bandwidth M/(2τ)):

    σ_λ = (σ_rel / D_p) √(W Γ / (π τ)),       σ_T = σ_λ / S                          (M1)

The number of samples drops out. Checked in `network_sim`: least-squares fits reach
0.96 × the bound (sampling scatter, 200 fits per point).

**Detector noise.** σ_rel = √((R·NEP)² + 2qRP + RIN·(RP)²)/(RP).

## 5. Crosstalk bias of a resonance read-out (M2–M4)

**Incoherent leak (M2).** Detector trace: (1−X)f_i + X f_j with an identical neighbour
resonance at offset Δ. For a least-squares fit, the first-order centre shift is the projection
of the perturbation on the centre derivative g:

    δλ₀ = X ∫ g(λ) f_j(λ) dλ / ∫ g² dλ

Evaluated numerically over a ±5 Γ window (`ls_incoherent_coeff`), the worst case over Δ is
δλ₀ = 0.325 X Γ, at Δ = 0.575 Γ. (A local-minimum estimator instead gives 0.162 X Γ at
Δ = Γ/(2√3), from (1−X)f_i′(δ) + X f_j′(δ−Δ) = 0.) The two-sensor simulation matches 0.325 X Γ
to within 1 % (Table `bias_rule_validation.csv`).

**Coherent leak, drop port (M4).** Drop field d(u) = c/(1 + iu) (u in half-widths), leaked field
η e^{iφ} (η = A). Peak of |d + η e^{iφ}|²: to first order
δu = −[∂_u 2η Re(d e^{−iφ})]₀ / [∂_u² |d|²]₀ = −η sin φ / c, so

    |δλ| ≤ A Γ / (2c)                                                               (M4)

**Coherent leak, through port (M3).** t(u) = 1 − 2γ_e/(1+iu) with γ_i + γ_e = 1 (γ_i = Q_L/Q_i),
dip depth D_p = 4γ_iγ_e; the same expansion gives δu = −2ηγ_e sin φ / D_p, so

    |δλ| ≤ A Γ γ_e / D_p = A Γ / (4 γ_i)                                             (M3)

For low-loss Si₃N₄ (Q_i ≈ 3.2 × 10⁶ at 0.1 dB/cm) and Q_L = 10⁵, γ_i ≈ 0.03 and the dip is only
12 % deep, so M3 is 8× worse than M4 and the first-order expansion fails already at A ≈ 0.01
(simulation shows 2–12× larger errors than M3). Rule R8 follows: read low-loss rings at the
drop port (or design them critically coupled).

## 6. Design rules

**R1 (noise / power).** From M1 with τ = T_frame/n and P_rx = P₀ 10^(−IL(n)/10) c²: for a
target σ_T,max solve σ_T(n) ≤ σ_T,max for the largest n.

**R2 (crosstalk).** Coherent, drop port: A ≤ 2 c S δT / Γ. With section 3:
OS/IS: ε ≤ (2cSδT/(Γ log₂ n))²;  DS: ε ≤ 2cSδT/(Γ log₂ n).
Incoherent: X ≤ S δT / (0.325 Γ).

**R3 (fabrication).** With ⟨ε_cross⟩ = 2σ_κ²(1+ρ) and the 95th percentile of a χ²₁ variable
being 3.84 × its mean: σ_κ ≤ √(ε_max / (7.68 (1+ρ))).

**R4 (WDM).** A neighbouring resonance at distance Δ ≫ Γ in series on one bus perturbs the fit
by δλ ≈ Γ⁴/(16Δ³) (far tail of M2 with X = 1), so the guard is Δ_g = (Γ⁴/(16 S δT))^{1/3} and
K ≤ FSR / (S ΔT_range + Δ_g + fabrication spread).

**R5 (timing).** A port is read by sweeping W = K S ΔT_range + 10Γ at speed v: τ ≥ W/v, and
n ≤ T_frame v / W per detector.

**R6 (pyrometry).** Two-colour ratio R = P(λ₁)/P(λ₂), Wien: d ln R/dT = (c₂/T²)(1/λ₁ − 1/λ₂).
A differential path-loss drift ΔL₁₂ (dB) biases by ΔT = 0.2303 ΔL₁₂ / (d ln R/dT) (M9).
Leaked light from a hotter neighbour is weighted by its Planck radiance, which grows
exponentially with its temperature; the bias is computed exactly by inverting the Planck ratio.
Power per single spatial mode and polarisation: P = ∫ hν/(e^{hν/kT} − 1) dν (1.09 nW in
1.5–1.6 µm at 1000 °C).

**R7 (intensity sensors).** T from P with β = d ln P/dT: path-loss drift ΔL gives
0.2303 ΔL/β (M5), incoherent crosstalk Xρ/β (M6), coherent 2√(Xρ)/β (M7).

**R9 (passive combining).** A single-mode n:1 passive combiner loses 10 log₁₀ n dB; a switch
tree loses s IL_sw = log₂ n IL_sw. The tree has less loss whenever IL_sw < 3.01 dB per stage.

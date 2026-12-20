---
title: "Supervisor Discussion and Research Defence Guide"
subtitle: "Questions Prof. Selvaraja may ask, with answers you can give in your own words"
author: "Ramavath Karthik (M.Tech, CeNSE, IISc)"
date: "20 December 2026"
---

**How to use this.** Read each answer, then close the page and say it aloud in your own words.
Numbers in **bold** are the ones worth remembering. Everything here is simulated; say so first
whenever a number comes up.

# 1. The work itself

**Q1. What exactly have you done while fabrication was unavailable?**
I built a model that goes from the TriPleX ADS waveguide cross-section to the temperature that a
multi-sensor system reports through a switch network. It has four parts: a mode solver for the
waveguide; models of a ring thermometer and of an MZI switch element with coupler errors; a
field-level simulation of 2 to 64 sensors routed through switch trees to one detector,
including the Lorentzian fit that turns a spectrum into a temperature; and closed-form rules
that predict the results of that simulation. From the rules I derived design limits: how much
switch leakage, how much loss and how many sensors per detector a given accuracy allows.

**Q2. Why this problem?**
My thesis device is a switch that lets many temperature sensors share a detector. A switch that
carries data only needs a low bit-error rate; a switch that carries a measurement must not
change the number being measured. I could not find published limits for that, so I derived them.
It also tells me which switch figures I must measure first when the wafers are ready.

**Q3. What is the research gap?**
Switch papers report loss and incoherent crosstalk for data traffic. Thermometry papers analyse
one sensor read directly. The link between them — how switch leakage and loss change a fitted
resonance, and therefore the temperature — was not treated. The specific gap I found most
important is coherent leakage: when one laser lights all sensors, leaked light interferes with
the signal, so the error scales with the square root of the leakage.

**Q4. What does "measurement-neutral" mean?**
Not "zero loss". It means two conditions, each with an application tolerance: (1) the part of
the error that calibration cannot remove — mainly light leaking in from other sensors, which
depends on their temperatures — stays below δT_b; (2) the added noise keeps the reading within
σ_T,max. A static path loss is calibrated out, so it does not count against neutrality except
through noise.

**Q5. Why is deterministic multiplexing important?**
Each sensor always uses the same, known path. So I can calibrate that path once and store it.
Random or adaptive routing would change the path loss and leakage between calibration and use.

**Q6. Why share detectors at all?**
In a thermometry system the expensive parts are the laser, wavelength reference, detectors and
read-out electronics, not the rings. Sharing one detector among n sensors cuts that cost by n,
at the price of a longer frame time and more switch loss.

# 2. Physics and mathematics

**Q7. How do you get the sensitivity of the ring?**
From the resonance condition n_eff L = mλ: dλ/dT = (λ/n_g)·dn_eff/dT. The mode solver gives
n_eff, n_g and dn_eff/dT for the ADS stack. Result: **S = 14.2 pm/K** at 1550 nm (thermo-optic
only; substrate expansion would add about 3.4 pm/K, which I left out to be conservative).

**Q8. How good is your waveguide model?**
Effective index **1.537 vs 1.535** published; group index **1.805 vs 1.77** (2 % high). The
computed mode is smaller than published (1.38 × 0.91 µm vs 1.5 × 1.2 µm). Possible reasons: the
semi-vectorial approximation, the nitride index model (I used the LPCVD Sellmeier of Luke et al.,
n = 1.996; the paper quotes about 1.98) and the MFD definition. With n = 1.98 the index becomes
1.530 and n_g 1.788, so the index model explains part of it. A full-vector solver would settle it.

**Q9. How do insertion loss and crosstalk affect a temperature reading?**
Loss lowers the received power, so the noise on the fitted resonance rises: σ_T grows as
√n·10^(IL/20) when detector noise dominates. Crosstalk adds light from other sensors to the
detector trace and shifts the fitted resonance — a bias. Loss is about precision; crosstalk is
about accuracy.

**Q10. Why is coherent crosstalk so much worse?**
Incoherent leakage adds a power X. Coherent leakage adds a field of amplitude A ≈ √X, and the
detector sees |signal + A e^{iφ}|², whose cross term is linear in A. At X = −40 dB the
incoherent shift is 3×10^−5^ of the linewidth, the coherent one 5×10^−3^ — about 160 times larger.

**Q11. Derive the noise formula.** (Be ready to sketch this.)
Lorentzian line, white noise per sample σ_n, spacing δ. Fisher information for the centre:
I = Σ(∂f/∂λ₀)²/σ_n² = πD²/(2δΓσ_n²). The bound is 1/√I. With a sweep of width W in time τ and M
samples, δ = W/M and σ_n = σ_rel√(M/2τ); M cancels:
**σ_λ = (σ_rel/D)·√(WΓ/πτ)**. My simulated fits reach 0.96 of this bound.

**Q12. How does leakage add up through a tree?**
First order: light from an unselected port takes one wrong turn per stage, so for one tree
X ≈ log₂n·ε and A ≈ log₂n·√ε. In the dual tree it must take a wrong turn in the input tree and
in the output tree, so A ≈ log₂n·ε — second order.

**Q13. Why are bar and cross states of an MZI different?**
With coupler errors δ₁, δ₂ the calibrated leakage is (δ₁−δ₂)² in one state and (δ₁+δ₂)² in the
other. On one chip the errors are correlated, so the difference is small and the sum is not:
one state is clean, the other leaky. Zhu et al. (2018) measured up to 20 dB difference.

**Q14. Why do you insist on the drop port?**
Low-loss Si₃N₄ rings with Q_L = 10⁵ must be strongly over-coupled; the through-port dip is then
only 12 % deep, and a small coherent leak distorts it badly. In simulation the over-coupled
through port gave biases far above the first-order rule even at −40 dB leakage, while the drop
port stayed within the rule. The drop port is dark except on resonance, so leaked light from
other sensors also adds little.

# 3. Data and validation

**Q15. Where did your data come from? Is it measured?**
No measured data. Material constants and the waveguide geometry come from published papers
(Malitson 1965, Luke 2015, Arbabi 2013, Roeloffzen 2018). Everything else — mode-solver results,
the Monte Carlo dataset — is generated by my code. I searched Zenodo and other repositories;
nothing measured fits this problem.

**Q16. What is the difference between your analytical and simulated results?**
The analytical rules are first-order formulas (derived by expansion). The simulation computes the
full field through every MZI, adds all sensors, and fits the trace exactly as an instrument
would. The simulation tests the rules: the incoherent rule matched within 1 %, the coherent
drop-port rule is a safe upper bound, and the over-coupled through-port case is where the
first-order rule fails.

**Q17. How do you validate the model?**
Three levels: (1) the waveguide against published n_eff and n_g; (2) the rules against the
field-level simulation; (3) unit tests: an ideal switch network reproduces the direct reading,
the MZI is unitary, the closed-form leakage equals the numerical one. What is missing is an
experiment — see Q24.

**Q18. Why machine learning? Did it help?**
I tested whether ML surrogates (linear regression, random forest, SVR, a small MLP) predict the
simulated error better than a physics formula with one fitted constant. I used splits in which
no design point appears in both training and test sets, and two extrapolation tests (larger
network; worse couplers). Result: every ML model beat the physics formula only slightly when
interpolating (MAE of log10 error 0.16–0.22 vs 0.25). The random forest extrapolated well to a
larger network (0.096) but failed for worse couplers (0.302, no better than physics, 0.289),
because trees cannot predict beyond their training range. The **hybrid** — physics formula plus a
random forest trained on its residual — was best in all three tests (0.158, 0.096, 0.180). So
ML helps only when it is built on the physics; for design decisions the formulas are enough.

**Q19. Why that neural network?**
A two-hidden-layer MLP (32 + 32 ReLU units) is the smallest standard network that can represent
smooth nonlinear relations among seven inputs. With about 800 design points, a larger network
would overfit; I used early stopping and checked training and validation loss curves.

# 4. Relation to the thesis device

**Q20. How does your model relate to the actual optical switching device?**
The waveguide model is the ADS stack of my process plan (75/100/175 nm, 1.1 µm, 82°). The ring
uses the ADS minimum bend radius (100 µm), which fixes the FSR at 2.1 nm. The switch element
is a generic MZI; its leakage and loss are parameters I will measure. The results tell me which
switch numbers matter: element leakage (target better than about −24 dB for a dual tree at
10 mK and 16 ports) and the stability of the path loss.

**Q21. Which switch technology do you recommend for ADS?**
For holding a route during a measurement, the stress-optic PZT actuator on TriPleX is attractive
(microwatt static power, as reported by Roeloffzen 2018 and Epping 2017). Thermo-optic needs about
300 mW per π on TriPleX. My rules are technology-neutral: they ask for leakage and loss
stability, not a mechanism.

**Q22. What is the novelty?**
(1) A definition of measurement-neutral switching with separate bias and noise tolerances;
(2) closed-form bias rules for coherent and incoherent leakage into resonance read-outs,
verified by simulation; (3) the result that a dual synchronised tree turns leakage second-order
and relaxes the switch requirement by roughly 20 dB; (4) the drop-port requirement for low-loss
rings; (5) single-mode power and leakage limits for switched pyrometry. I would phrase these as
"we found no prior treatment", not "first ever", because I could not read every paper.

# 5. Limits and next steps

**Q23. What are the limitations?**
No measurements. Leakage only from coupler errors (no heater crosstalk, reflections or
polarisation). Switch phases assumed perfectly calibrated. Couplers wavelength-independent over
the 1 nm sweep. One ring per port in the Monte Carlo. Waveguide mode smaller than published.
The ML study is on synthetic data.

**Q24. How can the results be validated experimentally?**
Fabricate one ADS MZI and measure its bar/cross leakage across a wafer (gives σ_κ and ρ). Then
put two drop-port rings behind one MZI, heat one ring, and record how the fitted resonance of
the other moves as the MZI leakage is changed on purpose; compare with rule M4. Finally, compare
one tree and a dual tree on the same chip.

**Q25. What can be done next when fabrication becomes available?**
The measurements of Q24, plus propagation loss of the ADS waveguide from ring Q (my process
plan already includes rings), and measuring the TriPleX actual mode size to close the MFD gap.

**Q26. How does this connect to integrated photonics more broadly?**
The same coherent-leakage argument applies to any sensor array read by one laser through a
switch or a programmable mesh: biosensor arrays, strain sensors, spectrometers. And it shows a
platform trade-off: Si₃N₄'s low loss permits high-Q rings, but its large minimum bend radius
limits FSR and so wavelength multiplexing, which pushes the scaling onto switches.

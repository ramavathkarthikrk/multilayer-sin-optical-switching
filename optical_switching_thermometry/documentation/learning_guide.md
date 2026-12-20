---
title: "Understanding My Optical Switching Research Project"
subtitle: "From optical physics to mathematical modelling and machine learning"
author: "A learning guide for Ramavath Karthik (M.Tech, CeNSE, IISc)"
date: "20 December 2026"
---

# How to read this guide

Each chapter starts with a picture and a one-line idea, then explains it. Equations are derived
step by step; you do not need to memorise them, only to be able to rebuild them. Code is shown
where it does the work. All numbers are from **simulations**, never from measurements.

# 1. What problem are we solving?

**One-line idea:** many temperature sensors, few detectors — and a switch in between must not
change the temperature we read.

![The proposed system: a laser, a switch tree that picks one port, rings that sense temperature, a second tree, and a shared detector.](../results/figures/fig_system.png)

Your thesis plans a chip where many optical temperature sensors send light to a switch network,
and the network sends one sensor's light at a time to a shared photodetector. Why bother?
Because in a real system the rings are cheap and the laser, detectors and electronics are not.
If 64 sensors share one detector, you buy one detector instead of 64.

The catch: a switch is not perfect. It loses some light (insertion loss) and lets a little
light through when it should block it (leakage, or crosstalk). In a data link that only adds
bit errors. In a thermometer it can change the number on the screen. So the research question
is: **how good must the switches be, and how should they be arranged, so that the reading does
not change by more than we can accept?** That is what "measurement-neutral" means.

# 2. How optical thermometers work

## 2.1 Ring resonators as thermometers

Think of a ring resonator as a circular race track for light. Light goes round and round; if
one lap is a whole number of wavelengths, the light adds up in step and the ring "rings" — it
resonates. Resonance condition:

$$ n_{\mathrm{eff}}\, L = m\,\lambda $$

($L$ = ring circumference, $m$ = a whole number, $n_{\mathrm{eff}}$ = how slow light travels in
the waveguide). Heat the ring, $n_{\mathrm{eff}}$ rises a little (thermo-optic effect), so the
wavelength that fits $m$ laps shifts. Measure that wavelength and you know the temperature.

**Derivation of the sensitivity.** Keep $m$ fixed and change $T$ and $\lambda$ together:

1. $L\,dn_{\mathrm{eff}} = m\,d\lambda$.
2. $n_{\mathrm{eff}}$ depends on both $\lambda$ and $T$:
   $dn_{\mathrm{eff}} = \frac{\partial n}{\partial\lambda}d\lambda + \frac{\partial n}{\partial T}dT$.
3. Substitute and use $m = n_{\mathrm{eff}}L/\lambda$:
   $L\frac{\partial n}{\partial T}dT = \left(\frac{n_{\mathrm{eff}}L}{\lambda} - L\frac{\partial n}{\partial\lambda}\right)d\lambda$.
4. Divide: $\dfrac{d\lambda}{dT} = \dfrac{\lambda}{n_g}\dfrac{\partial n_{\mathrm{eff}}}{\partial T}$, with the group index $n_g = n_{\mathrm{eff}} - \lambda\,\partial n_{\mathrm{eff}}/\partial\lambda$.

For your TriPleX ADS waveguide our solver gives $S = d\lambda/dT = 14.2$ pm/K.

## 2.2 Other optical thermometers and pyrometry

* **Fibre Bragg gratings:** a reflection peak that moves about 10 pm/K.
* **Intensity sensors:** temperature changes how much light comes through (or how much a
  phosphor fluoresces). Simple, but any change in path loss looks like a temperature change.
* **Pyrometry** is different: nothing is sent to the target. A hot object *emits* light
  (Planck's law), and we measure that light. A **two-colour pyrometer** compares the power at
  two wavelengths; the ratio depends on temperature but not on how far the target is or (for a
  grey body) on its emissivity.

Thermometry with rings needs a laser; pyrometry needs none, but the signal is weak: one
waveguide mode carries only about **1 nW** between 1.5 and 1.6 µm from a 1000 °C target (our
calculation, `fig_pyrometry.png`).

# 3. Your waveguide: the TriPleX ADS stack

![(a) Your ADS cross-section with the computed light distribution. (b) How our numbers compare with the published ones.](../results/figures/fig_waveguide.png)

Light travels in a "sandwich": 75 nm Si₃N₄, 100 nm oxide, 175 nm Si₃N₄, 1.1 µm wide, in thick
oxide. Most of the light is actually in the oxide around the stripes, which is why the loss is
low (< 0.1 dB/cm).

**How the mode solver works (in words).** Maxwell's equations, for a field that does not change
along the waveguide except for a phase $e^{i\beta z}$, become an eigenvalue problem on the
cross-section: find the field shapes $E(x,y)$ and numbers $\beta^2$ such that
$\nabla^2_\perp E + k_0^2 n^2(x,y) E = \beta^2 E$. We chop the cross-section into a grid
(25 nm × 12.5 nm), write the derivatives as differences between neighbouring grid points, and
get a big sparse matrix. SciPy finds the eigenvector with the largest $\beta$ — the fundamental
mode. Then $n_{\mathrm{eff}} = \beta/k_0$.

```python
A = _operator(eps, k0, dx, dy)                  # sparse finite-difference matrix
vals, vecs = spla.eigs(A, k=1, sigma=sigma)     # eigenvalue nearest sigma = largest beta^2
neff = np.sqrt(vals[0].real) / k0
```

Our result: $n_{\mathrm{eff}} = 1.537$ (paper 1.535), $n_g = 1.805$ (paper 1.77). The mode we
compute is smaller than the paper's — an honest discrepancy, discussed in the defence guide.

# 4. Switches and multiplexing

![Four ways to connect four sensors to one detector.](../results/figures/fig_architectures.png)

## 4.1 The Mach–Zehnder switch

An MZI splits light in two (coupler 1), delays one half (phase shifter), and recombines it
(coupler 2). Depending on the phase, the light leaves port A or port B. With perfect 50:50
couplers, the switch is perfect. Real couplers split, say, 52:48. Then some light always leaks.

**Leakage formula.** Write each coupler's split as $\kappa = \tfrac12 + \delta$. Multiplying the
three 2×2 matrices and choosing the best phase gives

$$\varepsilon_{\mathrm{bar}} \approx (\delta_1-\delta_2)^2, \qquad \varepsilon_{\mathrm{cross}} \approx (\delta_1+\delta_2)^2.$$

So if both couplers err the same way (common on one chip), the bar state is nearly perfect and
the cross state is not. Example: $\delta_1 = 0.03$, $\delta_2 = -0.01$ gives $\varepsilon = 0.0016$
($-28$ dB) in one state and $0.0004$ ($-34$ dB) in the other — our code checks this exactly.

## 4.2 Trees of switches

To pick one of $n$ ports you need $\log_2 n$ stages of MZIs: 8 ports → 3 stages, 64 ports → 6.
Our four arrangements:

* **Passive star:** no switches; split and combine. Each costs $10\log_{10} n$ dB, and every
  sensor reaches the detector at once.
* **Output tree (OS):** all sensors are lit; a tree picks one output.
* **Input tree (IS):** a tree sends the laser to one sensor; outputs are combined passively.
* **Dual tree (DS):** both trees, set to the same sensor.

![Loss, number of switches and stages as the number of sensors grows.](../results/figures/fig_scaling.png)

**Why switches beat passive combining.** A passive $n{:}1$ combiner wastes $10\log_{10}n$ dB
(for 64 sensors, 18 dB). A tree costs $\log_2 n \times IL_{\mathrm{sw}}$ (6 × 0.3 = 1.8 dB). The
tree wins whenever one switch loses less than 3 dB.

# 5. Why optical loss matters: noise

Loss means fewer photons at the detector, so the measured spectrum is noisier and the fitted
resonance position wanders. The best any fitting method can do is the **Cramér–Rao bound**:

$$\sigma_\lambda = \frac{\sigma_{\mathrm{rel}}}{D}\sqrt{\frac{W\Gamma}{\pi\tau}}$$

* $\sigma_{\mathrm{rel}}$: detector noise relative to the signal (gets worse with loss),
* $D$: depth/height of the resonance, $\Gamma$: its width,
* $W$: how far the laser sweeps, $\tau$: how long the sweep takes.

**Analogy:** finding the lowest point of a valley in fog. A narrower valley (small $\Gamma$),
clearer air (small $\sigma_{\mathrm{rel}}$) and more time looking ($\tau$) all help; searching a
wider area ($W$) costs time.

Our simulated fits reach 0.96 of this bound, so the formula can be trusted for design.

# 6. Why crosstalk matters: bias

![Left two panels: the worst shift of the fitted resonance caused by leaked light, simulated (points) vs our formulas (lines). Right: noise vs the Cramér–Rao bound.](../results/figures/fig_rule_validation.png)

Leaked light from another sensor adds a second, small resonance to the detector trace. The fit
then lands slightly off. Two cases:

1. **Incoherent** (light from independent sources): powers add. The worst shift is
   $0.325\,X\,\Gamma$ — tiny for $X = 10^{-4}$.
2. **Coherent** (one laser lights all sensors, the normal case for ring thermometers): *fields*
   add. The detector sees $|E_{\mathrm{signal}} + E_{\mathrm{leak}}|^2 = |E_s|^2 + |E_l|^2 + 2|E_s||E_l|\cos\phi$.
   The last term is proportional to $\sqrt{X}$, not $X$. At $X = 10^{-4}$ that is 100× bigger.
   The worst shift becomes $A\Gamma/(2c)$ with $A \approx \sqrt X$.

**Analogy:** two people whispering in a room (incoherent) vs two speakers playing the same tone
(coherent): the tones interfere and make loud and silent spots, far bigger than the quiet
second speaker alone.

**Why the dual tree helps.** In one tree, a leak needs one wrong turn: amplitude $\sqrt\varepsilon$.
In a dual tree it needs two wrong turns (input and output): amplitude $\varepsilon$. For
$\varepsilon = 10^{-3}$, that is 0.032 vs 0.001 — 30 dB better.

![Largest switch leakage allowed for a given accuracy: single tree (left) vs dual tree (right).](../results/figures/fig_eps_tolerance.png)

**Why the drop port.** A low-loss ring with a broad (low-Q) line must be strongly over-coupled;
its through-port dip is then only 12 % deep. A small coherent leak is comparable to such a
shallow dip and moves the fit a lot. The drop port is dark off resonance and has a full-height
peak.

# 7. The Python project, module by module

| Module | What it does | Key idea |
|---|---|---|
| `materials.py` | refractive index vs λ and T | Sellmeier equations from papers |
| `waveguide.py` | mode solver, sweep, fibre coupling | finite differences + sparse eigenvalues |
| `elements.py` | MZI matrices, ring transmission | 2×2 matrices; ring formula from Bogaerts 2012 |
| `architecture.py` | counts switches, adds up loss and leakage | formulas of Section 4 |
| `measurement_model.py` | noise bound, bias rules, pyrometry | Sections 5–6 |
| `network_sim.py` | full simulation: fields through trees, fit, calibrate | the "virtual experiment" |
| `montecarlo.py` | runs the virtual experiment for 810 designs × 8 chips | builds the dataset |
| `optimisation.py` | finds the design with fewest switches that meets the rules | search over (topology, K, D) |
| `ml_models.py` | tests ML against physics | honest splits |
| `figures.py` | all figures | consistent colours per architecture |

**The virtual experiment in five lines** (`network_sim.routing_error`):

```python
P_cal = chip.detector_field_terms(i, lam, [T0]*n)        # all sensors at T0: calibration trace
cal = fit_resonance(lam, P_cal, G, port)                 # where the peak is at calibration
temps = T0 + rng.uniform(0, dT_range, n)                 # real use: every sensor at its own T
P = chip.detector_field_terms(i, lam, temps)             # detector trace through the switches
error = T0 + (fit_resonance(lam, P, G, port) - cal)/S - temps[i]
```

The error is non-zero only because of leakage from the other sensors, whose temperatures
changed — exactly the part calibration cannot remove.

# 8. The dataset

There is no measured dataset (we searched Zenodo and others). We **generated** one:
810 designs (3 architectures × 6 tree sizes × 5 coupler-error levels × 3 correlations × 3 Q
values), 8 random chips each, every sensor of every chip. Each record says how wrong that
sensor's reading was. This is **synthetic** data: it is only as good as the model.

# 9. Machine learning in this project

## 9.1 Why try ML at all?

The full simulation of a 64-sensor chip takes seconds; exploring thousands of designs takes
long. A trained model that predicts the error instantly would be a useful "surrogate". The
question is whether ML predicts better than our physics formula.

## 9.2 The models, in one sentence each

* **Linear regression:** fits a straight line (plane) through the data in log space.
* **Random forest:** averages many decision trees; each tree asks yes/no questions ("is
  σκ > 0.03?") and returns the average of the training points in its leaf.
* **Support-vector regression:** finds a smooth curve that keeps most points within a tube.
* **MLP (neural network):** layers of "neurons", each computing a weighted sum followed by a
  ReLU ($\max(0,x)$). Training adjusts the weights to reduce the squared error.

![The neural network used: 7 inputs, two hidden layers of 32 neurons, one output.](../results/figures/fig_mlp_arch.png)

## 9.3 How training works

1. Start with random weights. 2. Predict the error for a batch of designs. 3. Measure how wrong
(mean squared error). 4. Compute how each weight changes the error (back-propagation, the chain
rule). 5. Nudge every weight a little in the direction that reduces the error. 6. Repeat for
many epochs. We stop when the error on a **validation** set (designs the network never trains
on) stops improving, to avoid memorising (overfitting).

## 9.4 Fair testing — avoiding data leakage

Each design point appears in the training set **or** the test set, never both. We also tested
extrapolation: train on networks up to 32 ports, test on 64; train on good couplers, test on
bad ones. Extrapolation is what a designer needs.

## 9.5 What we found

![(a) Test error of each model, (b) predictions for 64-port networks no model had seen, (c) the MLP's training and validation loss.](../results/figures/fig_ml.png)

Mean absolute error of log10(error) — smaller is better, 0.1 means "off by a factor 1.26":

| Model | Interpolation | Larger network | Worse couplers |
|---|---|---|---|
| Physics + 1 constant | 0.250 | 0.180 | 0.289 |
| Linear regression | 0.215 | 0.237 | 0.305 |
| Random forest | 0.168 | 0.096 | 0.302 |
| SVR | 0.178 | 0.149 | 0.249 |
| MLP | 0.182 | 0.135 | 0.221 |
| **Hybrid** (physics + forest on the leftover) | **0.158** | **0.096** | **0.180** |

What this means:

* Every ML model beats the plain physics formula a little when interpolating (about a factor
  1.2 better).
* The random forest is excellent for a bigger network but fails for worse couplers: a forest
  can only predict values it has seen, so it cannot go beyond its training range.
* The **hybrid** wins everywhere: the physics formula handles the big trends (how error grows
  with leakage), and the forest only learns the small corrections the formula misses. This is
  "physics-informed machine learning" in its simplest, most honest form.
* The MLP learning curve (panel c) shows overfitting: validation error is lowest at epoch 19 and
  rises afterwards while training error keeps falling. That is why the real MLP used early
  stopping.

Bottom line: for design decisions the formulas are enough; if you need sharper predictions,
use the hybrid.

# 10. How to read the main graphs

* **Loss vs N** (`fig_scaling.png`): flat-ish lines are good (log N); steep lines (passive star,
  crossbar) are bad.
* **Crosstalk vs N** (`fig_crosstalk_scaling.png`): the dual tree sits ~30 dB below a single tree.
* **Leakage tolerance** (`fig_eps_tolerance.png`): the grey band (−20 to −40 dB) is what reported MZI switches achieve.
  If your accuracy line is below the band, that architecture cannot work.
* **Monte Carlo** (`fig_mc.png`): the dotted 10 mK line is the target; points above it fail.
* **Rule validation** (`fig_rule_validation.png`): points on or below the lines mean the
  formula is a safe design bound.

# 11. How we obtained the design rules

![The design-rule framework.](../results/figures/fig_rule_framework.png)

Each rule is one of our formulas turned round to give a limit:

* **R1 power/noise:** solve $\sigma_T(n) \le$ target for the largest $n$.
* **R2 crosstalk:** coherent, drop port: $A \le 2cS\,\delta T/\Gamma$; single tree:
  $\varepsilon \le (A/\log_2 n)^2$; dual tree: $\varepsilon \le A/\log_2 n$.
* **R3 fabrication:** coupler error $\sigma_\kappa \le \sqrt{\varepsilon_{\max}/(7.68(1+\rho))}$.
* **R4 WDM:** rings per port $K \le \mathrm{FSR}/(S\Delta T_{\mathrm{range}} + \text{guard})$; on
  ADS FSR = 2.1 nm, so only 2 rings fit for a 50 K range.
* **R5 timing:** the laser must sweep each port within the frame time.
* **R6 pyrometry, R7 intensity, R8 drop port, R9 switch vs passive.**

# 12. What is our contribution, and what are the limits?

**Contribution:** a definition of measurement-neutral switching; formulas linking switch
leakage and loss to temperature error, including the coherent case; the dual-tree and drop-port
results; limits for switched pyrometry; a fair ML comparison.

**Limits:** no measurements; leakage only from coupler errors; perfect phase calibration;
couplers assumed wavelength-flat over 1 nm; waveguide mode smaller than published; ML trained on
synthetic data. The next step is the experiment in the defence guide, Q24.

# Glossary

* **Crosstalk / leakage (ε, X):** fraction of power that goes where it should not.
* **Coherent:** waves with a fixed phase relation, which interfere.
* **FSR:** spacing between neighbouring resonances of a ring.
* **FWHM (Γ):** width of a resonance at half height.
* **Q factor:** λ/Γ — how sharp the resonance is.
* **Drop port:** the output of an add-drop ring that carries light only on resonance.
* **Insertion loss:** power lost going through a component, in dB.
* **Cramér–Rao bound:** the smallest possible noise of an unbiased estimate.
* **Overfitting:** a model that memorises training data and fails on new data.

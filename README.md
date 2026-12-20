# Optical Switching for Thermometry and Pyrometry
**M.Tech thesis · National Nano Fabrication Centre (NNfC), IISc Bengaluru · Jul 2026 – present**
Guide: Prof. Shankar Kumar Selvaraja

> 🚧 Work in progress. This page will grow as the fabrication and measurements are completed.

## Goal
Build **low-loss multilayer silicon nitride (SiN) waveguides** for optical switches, so that many temperature sensors can be **multiplexed onto a shared detector** instead of one detector per sensor.

```mermaid
flowchart LR
    S1[Temp sensor 1] --> SW
    S2[Temp sensor 2] --> SW
    S3[Temp sensor N] --> SW
    SW{{Low-loss SiN<br/>optical switch}} --> D[(Shared detector)]
```

## Approach
```mermaid
flowchart TD
    A[Multilayer SiO₂ / SiN film stack] --> B[Waveguide lithography]
    B --> C[Etch]
    C --> D[SEM + AFM:<br/>sidewall roughness]
    C --> E[Optical measurement:<br/>propagation loss]
    D --> F[Correlate roughness ↔ loss]
    E --> F
    F --> G[Process design rules for<br/>scalable switches]
```

- Correlating **SEM/AFM sidewall roughness** with **propagation loss**, since sidewall scattering is the main loss mechanism in etched waveguides
- Turning that correlation into **process design rules** for scaling up to larger switch networks

## Computational study (while fabrication is pending)
Design rules for routing many temperature sensors through switch networks to shared detectors,
anchored to the TriPleX ADS waveguide: see [`optical_switching_thermometry/`](optical_switching_thermometry/)
(all results simulated; no measured data yet).

## Status
- [x] Process plan
- [ ] Film deposition and waveguide fabrication
- [ ] Roughness and loss measurements
- [ ] Design rules (computational draft in `optical_switching_thermometry/`; to be validated on fabricated devices)

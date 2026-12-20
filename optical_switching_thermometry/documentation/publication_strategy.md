---
title: "Publication Strategy"
subtitle: "Where to submit the switched-thermometry work, and in what form"
author: "Prepared for Ramavath Karthik (M.Tech, CeNSE, IISc)"
date: "20 December 2026"
---

# 1. What kind of paper this is

The manuscript is a **hybrid**: a critical review of thermometry, multiplexing and integrated
switching, plus an original analysis (measurement-neutrality definition, closed-form rules,
Monte Carlo verification). It is not a pure review, and its computational part rests on
simulation only. Two honest routes follow from that:

* **Route A — topical review with original analysis.** Journals whose review category accepts
  a "framework" section. Strength: the literature part carries the paper. Risk: some editors
  reject reviews by students without an invitation; a pre-submission enquiry is advisable.
* **Route B — original computational article.** Cut the review to an introduction and present
  the rules, derivations and simulations as the result. Strength: the analysis is the real
  contribution. Risk: reviewers will ask for experimental validation; a measured switch from
  the thesis wafers would make this much stronger.

**Recommendation:** prepare Route B for an original-research journal once at least one
measured data point exists (e.g., leakage of one fabricated MZI on ADS, or a drop-port ring
read through one MZI). Until then, Route A as a topical review is realistic if the supervisor
agrees and the literature part is extended (Section 4).

# 2. Shortlist

Prices and policies were read from the publishers' pages or the IEEE/Optica APC lists on
20 December 2026. **Check them again on the official page on the day you submit.**

| Journal (publisher) | Fit for this work | Reviews? | Original computational research? | Open access and charge | Notes and submission link |
|---|---|---|---|---|---|
| **Measurement Science and Technology** (IOP) | Very good: measurement accuracy, thermometry, instrumentation; has published pyrometry and thermometry reviews (e.g., Araújo 2017; Dedyulin et al. 2022) | Yes (topical reviews; often invited) | Yes, if it advances measurement technique | Hybrid; no charge for standard (subscription) publication per IOP; OA option with APC | publishingsupport.iopscience.iop.org → Measurement Science and Technology |
| **IEEE Sensors Journal** (IEEE) | Good: sensor systems, multiplexing | Yes (review papers; exempt from over-length charges up to 12 pages) | Yes | Hybrid; optional OA $2,495 (per journal page); $175 per page beyond 8 pages for regular papers | ieee-sensors.org/ieee-sensors-journal/for-authors |
| **IEEE Sensors Reviews** (IEEE) | Good for Route A | Reviews only | No | Fully OA; APC $2,160 (2026 IEEE list) | reviews.ieee-sensors.org |
| **Optics Express** (Optica) | Good for Route B | Generally no (research articles) | Yes | Gold OA; APC $2,300 (≤15 pages), $2,550 with CC BY (2026) | opg.optica.org/oe |
| **Applied Optics** (Optica) | Good for Route B (engineering analysis) | Occasional | Yes | Subscription; optional OA fee | opg.optica.org/ao |
| **Optics Continuum** (Optica) | Route B; judged on soundness, not impact | No | Yes | Gold OA; APC applies (check page) | opg.optica.org/optcon |
| **Journal of Lightwave Technology** (IEEE/Optica) | Route B if framed around switch fabrics | Invited tutorials/reviews | Yes | Hybrid | ieee.org → JLT |
| **Microsystems & Nanoengineering** (Springer Nature) | Only with a fabricated device | Yes | Device-oriented | Gold OA; DOAJ lists APC up to USD 4,290 | nature.com/micronano |

Avoid journals that promise acceptance or fast review for a fee, journals not indexed in
Web of Science/Scopus, and invitations received by unsolicited e-mail.

# 3. Recommended sequence

1. **Now (no measurement):** discuss with Prof. Selvaraja whether to send a pre-submission
   enquiry to *Measurement Science and Technology* (topical review with framework) or to
   *IEEE Sensors Reviews*.
2. **Conference first (optional):** a 2–3 page summary of the rules R2/R8 (coherent leakage,
   drop-port read-out) suits a photonics conference (e.g., CLEO, ECIO, Photonics West
   Integrated Optics) and gives feedback cheaply.
3. **After the first fabricated MZI/ring on ADS:** measure element leakage and one drop-port
   ring through one switch with a narrow laser; compare the measured bias against rule M4.
   Then submit the original article (Route B) to *Optics Express* or *Applied Optics*.

# 4. What must happen before any submission

* Read every cited paper in full and confirm each number in Table 1 against the paper.
* Extend the literature search (Section 3 of the manuscript) with a documented search string
  and database list if Route A is chosen.
* Have the supervisor review the technical content; agree authorship.
* Re-run `python main.py` and update all numbers from the final run.
* Check the target journal's template, length limits, data-availability statement and APC.

No journal acceptance can be promised; the manuscript has not been peer reviewed.

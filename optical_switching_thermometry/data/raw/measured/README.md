# Measured data from the fabricated thesis chip (empty until fabrication)

Copy a template, rename it (e.g. `switch_elements_W1_chip3.csv`), delete the example row and add
one row per measurement. Every row must have `provenance = experimental`. `src/measured.py`
reads all non-template files and re-runs the design rules with the measured values.

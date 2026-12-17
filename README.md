# Chapter 4 - An Improved Global Zonation Method for Geotechnical Parameters

Companion code for the book *Probabilistic Geotechnical Site Characterisation Using Limited Data* by Xiao-Hui Qi.

This repository contains the Python code and data for Chapter 4 of the book. The chapter divides the boreholes along a tunnel into zones with different trends and variances, checks the method with simulated data, estimates the uncertainty of the zone boundaries by a parametric bootstrap, and shows by cross-validation how zonation improves spatial prediction.

## Installation

1. Install Anaconda (Python 3.8 or later). It includes numpy, scipy, pandas and matplotlib.
2. Open the Anaconda Prompt, change to this folder and run the following command.

```
pip install -e .
```

## Running the scripts

```
cd chapters/ch04
python fig4_2_sim_realisations.py                       # Figure 4.2, simulated data
python ex4_3_zonation.py --jobs 6                       # Section 4.3.3, zonation of the UCS and SPT data
python tab4_2_model_selection.py --jobs 6               # Table 4.2, choice of the trend and the ACF
python ex4_3_acf.py --jobs 6                            # Section 4.3.4, effect of the autocorrelation function
python ex4_3_bootstrap.py --jobs 6                      # Section 4.3.5, uncertainty of the boundaries
python ex4_4_outliers.py                                # Section 4.4.1, outliers
python ex4_4_crossval.py --jobs 6                       # Section 4.4.2, cross-validation (about three hours)
```

Results are written to `chapters/ch04/output/`. Scripts with the option `--jobs` run on several processor cores. On Windows, run them from the Anaconda Prompt, not from an interactive window. All random simulations use fixed seeds, so every run reproduces the numbers of the book.

## Data

The UCS and SPT data of Section 4.3, the borehole coordinates, the simulated data of Section 4.2 and the 500 cross-validation sets of Section 4.4 are included in `pysitechar/data/`. Load them with `pysitechar.datasets.load(name)`.

## Package

The folder `pysitechar/` contains the complete companion package. It is the same in the repositories of all chapters, so functions from other chapters are also available.

## Source

The chapter is based on the following paper.

Qi, X.-H. and Liu, H.-X. (2019). An improved global zonation method for geotechnical parameters. *Engineering Geology*, 248, 185-196. https://doi.org/10.1016/j.enggeo.2018.11.013

## Licence

The code is released under the MIT licence (see `LICENSE`).

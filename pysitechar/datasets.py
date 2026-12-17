"""Datasets used in the book.

* ``load("spt_singapore")`` - 131 corrected SPT N60 values of sand in the Old
  Alluvium, Singapore (Section 2.4.1).  Columns: borehole_no, borehole_id,
  x (projection distance, m), z (elevation, m), depth, N, N60_energy,
  value (= N60 used in the analyses).
* Adelaide CPT data (Section 2.4.2) belong to Prof. M. B. Jaksa and are not
  distributed.  If you have the files Cd1.txt ... Cd51.txt, use
  :func:`read_jaksa_cpt` and :func:`cpt_grid`.

Chapter 4 (Qi and Liu 2019, Engineering Geology 248, 185-196):

* ``load("ucs_sandstone")``, ``load("ucs_siltstone")`` - 57 and 34 uniaxial
  compressive strengths (MPa) of the Jurong Formation along a tunnel in
  Singapore.  Columns: borehole, x (projection distance, m), z (elevation, m),
  value (UCS), zone_paper (zone found in the paper).
* ``load("spt_zonation")`` - 259 SPT N60 values of sand in the Old Alluvium
  along a tunnel in Singapore (119 of the 131 values of Chapter 2 are among
  them).  Columns: borehole, x, z, depth, N, N_energy (N corrected for the
  energy ratio), value (N60), zone_paper, outlier_paper (outliers of Section 4.4.1).
* ``load("boreholes_rock")``, ``load("boreholes_spt")`` - borehole
  coordinates (SVY21 easting and northing, m), ground elevation and x.
* ``load("sim_zonation_case1")``, ``load("sim_zonation_case2")`` - the 20
  simulated realisations of each case of Section 4.2 (columns x, z, r1-r20).
* ``load("spt_crossval_sets")`` - the 500 validation groups of Section 4.4.2:
  0-based row numbers of the 166 zone-1 points without outliers.
"""
import os
import glob
import re

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load(name):
    """Load a dataset shipped with the package as a pandas DataFrame."""
    import pandas as pd
    path = os.path.join(DATA_DIR, name + ".csv")
    if not os.path.exists(path):
        raise FileNotFoundError("unknown dataset %r; available: %s" % (
            name, [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(DATA_DIR, "*.csv"))]))
    return pd.read_csv(path)


def read_jaksa_cpt(folder, spacing=0.5):
    """Read CPT soundings Cd1.txt ... Cd51.txt (Jaksa 1995; 2007).

    Each file has columns: depth (mm), cone tip resistance qc (MPa), sleeve
    friction.  Sounding i is at x = spacing * (i - 1).

    Returns
    -------
    ndarray with columns x (m), depth (m), qc (MPa)
    """
    files = glob.glob(os.path.join(folder, "[Cc][Dd]*.txt"))
    files.sort(key=lambda f: int(re.findall(r"(\d+)", os.path.basename(f))[0]))
    out = []
    for f in files:
        i = int(re.findall(r"(\d+)", os.path.basename(f))[0])
        d = np.loadtxt(f)
        out.append(np.column_stack([np.full(len(d), spacing * (i - 1)), d[:, 0] / 1000.0, d[:, 1]]))
    return np.vstack(out)


def cpt_grid(cpt, x_targets, z_targets):
    """Pick, in each sounding at ``x_targets``, the reading nearest to each
    target depth (MATLAB mainEstiUseRealData2.m).

    Returns
    -------
    x, z, qc : ndarray (ordered sounding by sounding)
    """
    xs, zs, qs = [], [], []
    for xt in x_targets:
        s = cpt[np.isclose(cpt[:, 0], xt)]
        if len(s) == 0:
            raise ValueError("no sounding at x = %g" % xt)
        for zt in z_targets:
            k = np.argmin(np.abs(s[:, 1] - zt))
            xs.append(xt)
            zs.append(s[k, 1])
            qs.append(s[k, 2])
    return np.array(xs), np.array(zs), np.array(qs)


def read_keswick_cpt(path, x_min=2000.0):
    """Read the horizontal CPT at Keswick, Adelaide (Jaksa et al. 1994).

    Not distributed with the book; request it from the original authors.
    Accepts the raw sounding file (e.g. 'Horiz2_.txt': columns x (mm),
    qc (MPa), fs) or an Excel/CSV file whose first two columns are x (mm) and
    qc (MPa).  Readings with x < ``x_min`` (disturbed zone near the
    embankment face) are removed, which leaves 1106 readings.

    Returns
    -------
    x (mm), qc (MPa) : ndarray
    """
    if path.lower().endswith((".xlsx", ".xls")):
        import pandas as pd
        d = pd.read_excel(path, header=None).apply(pd.to_numeric, errors="coerce").dropna(
            subset=[0, 1]).values
    else:
        d = np.loadtxt(path, delimiter="," if path.lower().endswith(".csv") else None)
    d = d[d[:, 0] >= x_min]
    return d[:, 0].astype(float), d[:, 1].astype(float)


def read_james_bay(path):
    """Read the James Bay field vane data (DeGroot and Baecher 1993).

    The data are not distributed with the book; they can be requested from the
    original authors.  Expected file: an Excel sheet with the columns
    ``X cord.``, ``Y cord.`` and ``su(FVT) kPa`` (35 rows), as in
    'James Bay Field Vane data.xlsx', or a CSV/TXT file with three numeric
    columns x (m), y (m), su (kPa).

    Returns
    -------
    x, y, su : ndarray
    """
    if path.lower().endswith((".xlsx", ".xls")):
        import pandas as pd
        raw = pd.read_excel(path, header=None)
        num = raw.apply(pd.to_numeric, errors="coerce")
        # the three rightmost numeric columns with a complete first 35 rows
        cols = [c for c in num.columns if num[c].notna().sum() >= 35][-3:]
        d = num[cols].dropna().values
        d = d[:35] if len(d) > 35 else d
    else:
        d = np.loadtxt(path, delimiter="," if path.lower().endswith(".csv") else None)
    return d[:, 0], d[:, 1], d[:, 2]

"""Shared colours, markers, labels and fonts for the synthetic-comparison figures.

Method keys are the names the run scripts write to their result CSVs:
  MCPCA                       mcpca.spm_21sym
  tensorlab_nls               Tensorlab ccpd_nls, random init
  tensorlab_nls_svdinit       ccpd_nls started from the SVD (PCA-SVD) estimate
  tensorlab_nls_jennrichinit  ccpd_nls started from the Jennrich estimate
  tensorlab_minf              Tensorlab ccpd_minf
  ALS                         alternating least squares
  Jennrich, PCA/SVD, FFDIAG-nonortho, QRJ1D, HOGSVD, PCA-STACK, PCA-C
"""
import matplotlib.pyplot as plt

# Line plots: colour + marker per method. NLS variants are greens, the
# simultaneous-diagonalisation methods reds, PCA baselines greys.
METHOD_STYLE = {
    "MCPCA":                      dict(color="#0f6dbb", marker="o"),
    "tensorlab_nls":              dict(color="#2e7d32", marker="s"),
    "tensorlab_nls_svdinit":      dict(color="#2d5a3d", marker="D"),
    "tensorlab_nls_jennrichinit": dict(color="#66bb6a", marker=">"),
    "tensorlab_minf":             dict(color="#f5ab34", marker="h"),
    "ALS":                        dict(color="#e8651a", marker="^"),
    "Jennrich":                   dict(color="#d1495b", marker="<"),
    "PCA/SVD":                    dict(color="#9e9e9e", marker="d"),
    "FFDIAG-nonortho":            dict(color="#a8243a", marker="v"),
    "QRJ1D":                      dict(color="#6e1423", marker="X"),
    "HOGSVD":                     dict(color="#e58a9b", marker="p"),
    "PCA-STACK":                  dict(color="#616161", marker="P"),
    "PCA-C":                      dict(color="#c7c7c7", marker="*"),
}
METHOD_ORDER = list(METHOD_STYLE)          # legend order: MCPCA, the NLS family, then the rest

# Scatter plots (one dot per trial): same hues as RGB tuples.
SCATTER_COLOR = {
    "MCPCA":                      (0.059, 0.427, 0.733),
    "tensorlab_nls":              (0.180, 0.490, 0.196),
    "tensorlab_minf":             (0.961, 0.671, 0.204),
    "ALS":                        (0.910, 0.396, 0.102),
    "FFDIAG-nonortho":            (0.659, 0.141, 0.227),
    "Jennrich":                   (0.820, 0.286, 0.357),
    "HOGSVD":                     (0.898, 0.541, 0.608),
    "QRJ1D":                      (0.431, 0.078, 0.137),
    "tensorlab_nls_svdinit":      (0.176, 0.353, 0.239),
    "tensorlab_nls_jennrichinit": (0.400, 0.733, 0.416),
    "PCA-STACK":                  (0.380, 0.380, 0.380),
    "PCA-C":                      (0.780, 0.780, 0.780),
    "PCA/SVD":                    (0.620, 0.620, 0.620),
}

LABELS = {
    "MCPCA":                      "MCPCA",
    "tensorlab_nls":              "NLS",
    "tensorlab_nls_svdinit":      "NLS SVD-init",
    "tensorlab_nls_jennrichinit": "NLS Jennrich-init",
    "tensorlab_minf":             "MINF",
    "ALS":                        "ALS",
    "Jennrich":                   "Jennrich",
    "PCA/SVD":                    "PCA-SVD",
    "FFDIAG-nonortho":            "FFDIAG",
    "QRJ1D":                      "QRJ1D",
    "HOGSVD":                     "HOGSVD",
    "PCA-STACK":                  "PCA-STACK",
    "PCA-C":                      "PCA-C",
}

# Every panel is a 3 x 3 in figure with this axes rectangle, so panels line up.
FIGSIZE = (3.0, 3.0)
AXES_RECT = [0.25, 0.18, 0.72, 0.77]
EPS = 1e-6       # floor for 1 - Ascore on log axes


def use_panel_fonts(font_size=None):
    params = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
              "pdf.fonttype": 42, "ps.fonttype": 42}
    if font_size is not None:
        params.update({"font.size": font_size, "axes.linewidth": 0.9})
    plt.rcParams.update(params)

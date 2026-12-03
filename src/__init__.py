"""Dual-bank multi-source conformal nowcasting and lag-adaptive surveillance package.

Modules
-------
``data_loader``      Parse RKI / AMELAG / US CDC NWSS+NHSN surveillance archives
``ww_features``      Strictly causal trailing wastewater features (smoothed log load & slope)
``models``           Chain ladder, WW-CL residual blend, monitors, and Dual-Bank MS-Conformal
``stats_bootstrap``  Circular moving-block and episode-clustered paired bootstrap CIs
``metrics``          Pinball loss, empirical coverage, RMSE, MAE, and log-ratio error
"""

__all__ = [
    "data_loader",
    "metrics",
    "models",
    "stats_bootstrap",
    "ww_features",
]

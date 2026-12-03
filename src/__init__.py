"""Multi-source wastewater + clinical surveillance research prototype (Route 3).

Modules
-------
``data_loader``  parse the four public RKI sources and build causal weekly alignment
``triangle``     causal delay-completeness chain ladder + 7-day observable sums
``ww_features``  strictly causal wastewater features (trailing MA / 14 d growth)
``ww_cl``        wastewater-assisted clinical nowcast (causal rolling ridge, residual space)
``ms_et_aci``    freeze-resilient multi-source conformal controller
``ms_cusum``     multi-pathogen fused quickest resurgence detection
``metrics``      pinball / coverage / RMSE / lead-time utilities
"""

__all__ = [
    "data_loader",
    "triangle",
    "ww_features",
    "ww_cl",
    "ms_et_aci",
    "ms_cusum",
    "metrics",
]

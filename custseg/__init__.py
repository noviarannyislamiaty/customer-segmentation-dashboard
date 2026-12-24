"""Customer segmentation toolkit for Kestrelwood Pantry Co. (a fictional subscription brand).

Pipeline: synthetic data -> RFM + behavioral features -> scaling -> KMeans with
k chosen by silhouette -> business segment labels -> KPIs -> Plotly dashboard,
Excel action plan and static PNGs.
"""

BRAND = "Kestrelwood Pantry Co. (fictional)"
__version__ = "1.0.0"

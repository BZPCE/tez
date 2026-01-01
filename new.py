import os
import csv
import shutil
import pandas as pd
import numpy as np
from deap import base, creator, tools, algorithms
import random
import logging
from collections import defaultdict
import subprocess
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN
import sqlite3
import json
import glob
import warnings
import pickle
from multiprocessing import Process, Queue
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import qmc
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus  # Add this line
import copy
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import distance  # Add this import if not present (scipy is available)
try:
    import pymoo
    _HAS_PYMOO = True
except ImportError:
    _HAS_PYMOO = False

# Number of slave processes for parallel evaluation
num_slaves = 30
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")

# Configure logging to file and console without timestamps
logging.basicConfig(
    level=logging.DEBUG,
    format='%(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debug_log_nsga2_master_slave_combined_bmps.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)  # Suppress matplotlib logs

# Set random seeds for reproducibility
random.seed(12345)
np.random.seed(12345)

# Define sub-basins and agricultural land uses
SUB_BASINS_FOR_BMP = list(range(1, 24))  # Sub-basins for BMP application
SUB_BASINS_FOR_EVALUATION = [10, 7]  # Sub-basins for flow and sediment evaluation
AGRICULTURAL_LAND_USES = [
    'Luse:BARR', 'Luse:AGRL', 'Luse:WBAR', 'Luse:PAST', 'Luse:WWHT'
]

# Define BMP types (0: None, 1: Terraces, 2: Strip Cropping, 3: Contour Farming, 4: Filter Strip, 5: Grassed Waterway)
BMP_TYPES = list(range(0, 6))  # Added 0 for no BMP
BMP_TYPES_NON_ZERO = list(range(1, 6))  # For forcing at least one BMP >0

# =============================================================================
#  BMP COST CALCULATION – FY-2025 NRCS EQIP + SWAT literature
#  All costs are *annualized* (20-year life, 5 % discount rate, 10 % O&M)
#  Formula: AnnualCost = InitialCost * AnnuityFactor + InitialCost * O&M_rate
#  AnnuityFactor = r * (1+r)^n / ((1+r)^n - 1)
#
#  References (full titles + DOI / URL):
#  -------------------------------------------------------------------------
#  1. NRCS EQIP FY-2025 Guidance (North Dakota, Oct 2024)
#     https://www.nrcs.usda.gov/sites/default/files/2024-07/ND%20Fiscal%20Year%202025%20EQIP%20General%20Guidance.pdf
#
#  2. eCFR 7 CFR 1466.23 – EQIP payment rates
#     https://www.ecfr.gov/current/title-7/subtitle-B/chapter-XIV/subchapter-B/part-1466/section-1466.23
#
#  3. Kalcic, M.M., Frankenberger, J., Chaubey, I. (2015)
#     "Spatial Optimization of Six Conservation Practices Using SWAT in Tile-Drained Agricultural Watersheds"
#     Journal of the American Water Resources Association, 51(4), 956-972
#     DOI: 10.1111/1752-1688.12338
#     https://onlinelibrary.wiley.com/doi/abs/10.1111/1752-1688.12338
#
#  4. Liu, R., Zhang, P., Wang, X., Chen, Y., Shen, Z. (2014)
#     "Cost-effectiveness and cost-benefit analysis of BMPs in controlling agricultural nonpoint source pollution in China based on the SWAT model"
#     Environmental Monitoring and Assessment, 186(9), 5741-5757
#     DOI: 10.1007/s10661-014-4061-6
#     https://link.springer.com/article/10.1007/s10661-014-4061-6
#
#  5. Maringanti, C., Chaubey, I., Arabi, M., Engel, B. (2011)
#     "Application of a Multi-Objective Optimization Method to Provide Least Cost Alternatives for NPS Pollution Control"
#     Environmental Management, 47(6), 1105-1119
#     DOI: 10.1007/s00267-011-9696-2
#     https://link.springer.com/article/10.1007/s00267-011-9696-2
#
#  6. Arabi, M., Frankenberger, J.R., Engel, B.A., Arnold, J.G. (2008)
#     "Representation of agricultural conservation practices with SWAT"
#     Hydrological Processes, 22(16), 3042-3055
#     DOI: 10.1002/hyp.6890
#     https://onlinelibrary.wiley.com/doi/abs/10.1002/hyp.6890
#
#  7. Ahmadi, M., Arabi, M. (2013)
#     "Nonpoint Source Pollution Control Programs: Enhancing the Optimal Design Using A Discrete-Continuous Multiobjective Genetic Algorithm"
#     2013 SWAT Conference, Toulouse, France
#     https://swat.tamu.edu/media/115976/ahmadi_arabi_2013.pdf
# =============================================================================

import math
# --------------------------------------------------------------
# BMP NAME MAPPING – ADD THIS BLOCK EXACTLY HERE
# --------------------------------------------------------------
BMP_NAMES = {
    0: "None",
    1: "Terraces",
    2: "Strip Cropping",
    3: "Contour Farming",
    4: "Filter Strip",
    5: "Grassed Waterway"
}


# Approximate effectiveness for BMPs (heuristic for local_search, based on typical reductions from literature)
# Values: (flow_reduction_approx %, sed_reduction_approx %)
BMP_EFFECTIVENESS = {
    0: (0.0, 0.0),  # No BMP
    1: (20.0, 70.0),  # Terraces: high sed, medium flow
    2: (10.0, 50.0),  # Strip Cropping: medium
    3: (15.0, 60.0),  # Contour Farming: medium-high
    4: (30.0, 80.0),  # Filter Strip: high for both
    5: (25.0, 75.0)   # Grassed Waterway: high sed, medium flow
}


# ---------- Initial (installation) costs – NRCS FY-2025 national averages ----------
# (full cost, not EQIP share)
INITIAL_COSTS = {
    1: 8000.0,   # Terraces ($/ha) – NRCS 386
    2: 5000.0,   # Strip Cropping ($/ha) – NRCS 585
    3: 4000.0,   # Contour Farming ($/ha) – NRCS 330
}

# Filter Strip (393) – initial cost per m²
FILTER_INITIAL_PER_M2 = {
    5.0: 0.70,   # $/m²
    10.0: 0.80,
    15.0: 0.90
}

# Grassed Waterway (412) – initial cost per linear meter
GRASSED_INITIAL_PER_M = 12.0   # $/m

# ---------- Annualized-cost parameters (NRCS / SWAT standard) ----------
OM_RATE       = 0.10   # 10 % of initial cost for annual O&M
DISCOUNT_RATE = 0.05   # 5 % discount rate
LIFETIME      = 20     # BMP design life (years)

# ---------- Annualized-cost helper ----------
def annualized_cost(initial_cost,
                    om_rate=OM_RATE,
                    r=DISCOUNT_RATE,
                    n=LIFETIME):

    if initial_cost == 0.0:
        return 0.0
    annuity = r * (1 + r)**n / ((1 + r)**n - 1)   # ≈ 0.0802 for r=5 %, n=20
    return (initial_cost * annuity) + (initial_cost * om_rate)

def calculate_total_cost(individual, cluster_hru_map, current_num_clusters, hru_area_dict):
    """
    Compute total annualized cost when BMP decisions are made per cluster.
    All HRUs in the same cluster receive the same BMP.
    
    IMPORTANT FIXES:
    - After clustering refinement some individuals may still have the old length → treated as BMP=0
    - Filter Strip (BMP=4) now uses variable width (5, 10, or 15 m) based on deterministic_filter_width
    """
    total = 0.0
    individual_length = len(individual)
   
    for cluster_id in range(1, current_num_clusters + 1):
        # Safe access for potentially short individuals
        if cluster_id - 1 < individual_length:
            bmp = individual[cluster_id - 1]
        else:
            bmp = 0  # no BMP for newly created clusters
       
        if bmp == 0:
            continue
        
        hrus_in_cluster = cluster_hru_map.get(cluster_id, [])
        if not hrus_in_cluster:
            continue
        
        # Aggregate area for the whole cluster
        cluster_area_km2 = sum(hru_area_dict.get(hru, 0.0) for hru in hrus_in_cluster)
        cluster_area_ha = cluster_area_km2 * 100
        cluster_area_m2 = cluster_area_km2 * 1_000_000
        cluster_length = math.sqrt(cluster_area_m2) if cluster_area_m2 > 0 else 0.0
        
        if bmp in (1, 2, 3):  # Area-based BMPs: Terraces, Strip Cropping, Contour Farming
            init = INITIAL_COSTS[bmp] * cluster_area_ha
            ann = annualized_cost(init)
            total += ann
            
        elif bmp == 4:  # Filter Strip — NOW WITH VARIABLE WIDTH
            # Choose a representative HRU from the cluster (first one, sorted for consistency)
            representative_hru = sorted(hrus_in_cluster)[0] if hrus_in_cluster else 0
            
            # Determine actual width based on individual genes (deterministic and reproducible)
            width = deterministic_filter_width(representative_hru, individual)
            
            # Calculate filter strip area: length × width
            filter_area_m2 = cluster_length * width
            
            # Cost per m² based on selected width
            cost_per_m2 = FILTER_INITIAL_PER_M2.get(width, 0.80)  # fallback to 0.80 if not found
            
            init = cost_per_m2 * filter_area_m2
            ann = annualized_cost(init)
            total += ann
            
            logging.debug(f"Cluster {cluster_id}: Filter Strip width={width}m, area={filter_area_m2:.1f}m², cost=${ann:,.0f}/yr")
            
        elif bmp == 5:  # Grassed Waterway
            init = GRASSED_INITIAL_PER_M * cluster_length
            ann = annualized_cost(init)
            total += ann
    
    logging.info(f"Total annualized cost (FY-2025): ${total:,.2f}")
    return total

CONFIG = {
    "pop_size": 100,                    # Population size – larger value for better diversity and exploration of the search space
    "ngen": 400,                        # Maximum number of generations – increased to allow full convergence and gap filling
    "igd_threshold": 0.005,             # Threshold for IGD-based internal checks – keep as is
    "max_no_improvement": 50,           # Practically disables early stopping – algorithm runs until ngen is reached
    "hv_stability_threshold": 0.001,    # Sensitivity for detecting Hypervolume changes – low value accepts small improvements
    "base_indpb": 0.45,                  # Base individual mutation probability – balanced for diversity without excessive randomness
    "base_cx_prob": 0.9,                # Crossover probability – high value for effective mixing of good solutions
    "min_hru_selection": 1.0,           # Minimum fraction of HRUs to select – keep as is
    "lambda_vec": [0.5, 0.2, 0.3],      # Weight vector for PBI – balanced emphasis on all three objectives
    "pbi_mu": 0.1,                      # PBI penalty parameter – standard value
    "min_fitness": [0.0, 0.0, 0.0],     # Ideal point for normalization – correct for maximization of reductions and minimization of cost
    "max_fitness": [5.0, 100.0, 100.0], # Nadir point – cost in M$/yr scale (critical for correct HV/IGD calculation)
    "aggregate_plot_interval": 1,       # Plot every generation – useful for monitoring progress
    "gap_threshold": 0.015,             # Spacing threshold to trigger gap filling – balanced sensitivity
    "num_gap_fillers": 400,             # Number of targeted individuals generated per gap-filling event
    "gap_filling_frequency": 2,         # Check for gaps every 2 generations – fast response to emerging gaps
    "max_gap_filling_calls": 200,        # Maximum number of gap-filling activations – prevents excessive SWAT runs
    "check_clustering_frequency": 10,   # Check whether to refine clustering every N generations
    "min_clusters": 10,                 # Starting (coarse) number of clusters
    "max_clusters": 70,                 # Maximum (fine) number of clusters allowed
    "hv_stability_threshold": 0.001,    # Already exists – used for detecting stagnation
}

try:
    with open('config_nsga2_master_slave_combined.json', 'w', encoding='utf-8') as f:
        json.dump(CONFIG, f, indent=4)
    logging.info(f"Configuration saved to config_nsga2_master_slave_combined.json")
except Exception as e:
    logging.error(f"Failed to save configuration: {e}")
    raise

# ==================== Metrics using pymoo (recommended and more accurate) ====================

# Try to import pymoo indicators – fall back to manual implementations if not available
try:
    from pymoo.indicators.hv import Hypervolume
    from pymoo.indicators.igd import IGD
    from pymoo.indicators.spacing import Spacing  # Official Spacing metric from pymoo
    _HAS_PYMOO = True
    logging.info("pymoo indicators successfully imported – using native implementations")
except ImportError:
    _HAS_PYMOO = False
    logging.warning("pymoo not available – falling back to manual metric implementations")

# =============================================================================
# REVISED AND CORRECTED METRICS WITH PROPER NORMALIZATION
# All metrics now operate in normalized [0,1]^3 maximization space
# =============================================================================

def _normalize_to_maximization_cube(front, ref_front=None):
    """
    Normalize front (and optionally reference front) to [0,1]^d in MAXIMIZATION space.
    
    Objectives:
    - Flow reduction (%)     → maximize
    - Sediment reduction (%) → maximize
    - Cost                  → minimize → transform to (1 - normalized_cost)
    
    Returns:
    - norm_front: normalized front in maximization space [0,1]^3
    - ideal, nadir: for potential future use
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    
    if ref_front is not None and len(ref_front) > 0:
        ref_front = np.atleast_2d(np.asarray(ref_front, dtype=float))
        combined = np.vstack([front, ref_front])
    else:
        combined = front
    
    ideal = combined.min(axis=0)   # Best values (lowest cost, but we use for scaling)
    nadir = combined.max(axis=0)   # Worst values
    
    ranges = np.where(nadir - ideal < 1e-12, 1.0, nadir - ideal)
    
    # Normalize to [0,1]
    norm_combined = (combined - ideal) / ranges
    norm_combined = np.clip(norm_combined, 0.0, 1.0)
    
    # Convert cost (index 2) to maximization: higher normalized cost → lower value
    max_norm_combined = norm_combined.copy()
    max_norm_combined[:, 2] = 1.0 - norm_combined[:, 2]
    
    norm_front = max_norm_combined[:len(front)]
    if ref_front is not None and len(ref_front) > 0:
        norm_ref = max_norm_combined[len(front):]
        return np.clip(norm_front, 0.0, 1.0), np.clip(norm_ref, 0.0, 1.0), ideal, nadir
    else:
        return np.clip(norm_front, 0.0, 1.0), ideal, nadir


def nd_filter(points):
    """
    Returns non-dominated points (unchanged – this one was already correct).
    Correctly handles: maximize flow, maximize sediment, minimize cost.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[0] <= 1:
        return points.tolist()
   
    # Convert to minimization space for domination check
    temp = points.copy()
    temp[:, 0] = -temp[:, 0]  # maximize flow → minimize -flow
    temp[:, 1] = -temp[:, 1]  # maximize sediment → minimize -sediment
    # cost already minimization
    
    pareto_indices = []
    for i in range(len(points)):
        dominated = np.any(
            np.all(temp <= temp[i], axis=1) &
            np.any(temp < temp[i], axis=1)
        )
        if not dominated:
            pareto_indices.append(i)
   
    return points[pareto_indices].tolist()


def hypervolume_normalized(front, ref_point_override=None):
    """
    Hypervolume indicator (larger = better).
    Now properly normalized to [0,1]^3 maximization space.
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if front.shape[0] == 0:
        return 0.0
    
    # Normalize to maximization [0,1]^3
    norm_front, _, _ = _normalize_to_maximization_cube(front)
    
    if _HAS_PYMOO:
        ref_point = np.array([1.1, 1.1, 1.1]) if ref_point_override is None else np.array(ref_point_override)
        hv_indicator = Hypervolume(ref_point=ref_point, normalize=False)
        return float(hv_indicator(norm_front))
    else:
        # Manual 3D hypervolume (fallback)
        ref_point = np.array([1.1, 1.1, 1.1]) if ref_point_override is None else np.array(ref_point_override)
        sorted_idx = np.lexsort((-norm_front[:, 2], -norm_front[:, 1], -norm_front[:, 0]))
        sorted_f = norm_front[sorted_idx]
        hv = 0.0
        for i in range(len(sorted_f) - 1):
            dx = ref_point[0] - sorted_f[i, 0]
            dy = ref_point[1] - sorted_f[i, 1]
            dz = sorted_f[i, 2] - sorted_f[i + 1, 2]
            hv += dx * dy * dz
        hv += (ref_point[0] - sorted_f[-1, 0]) * (ref_point[1] - sorted_f[-1, 1]) * ref_point[2]
        return float(hv)


def igd(current_front, reference_front):
    """
    Inverted Generational Distance (smaller = better).
    Uses shared normalized maximization space.
    """
    if len(current_front) == 0 or len(reference_front) == 0:
        return np.nan
    
    current_front = np.atleast_2d(np.asarray(current_front))
    reference_front = np.atleast_2d(np.asarray(reference_front))
    
    norm_current, norm_ref, _, _ = _normalize_to_maximization_cube(current_front, reference_front)
    
    if _HAS_PYMOO:
        igd_indicator = IGD(norm_ref)
        return float(igd_indicator(norm_current))
    else:
        dists = np.min(np.linalg.norm(norm_ref[:, None, :] - norm_current[None, :, :], axis=2), axis=1)
        return float(np.mean(dists))


def igd_plus(current_front, reference_front):
    """
    IGD+ indicator (smaller = better).
    """
    if len(current_front) == 0 or len(reference_front) == 0:
        return np.nan
    
    current_front = np.atleast_2d(np.asarray(current_front))
    reference_front = np.atleast_2d(np.asarray(reference_front))
    
    norm_current, norm_ref, _, _ = _normalize_to_maximization_cube(current_front, reference_front)
    
    if _HAS_PYMOO:
        igd_plus_indicator = IGDPlus(norm_ref)
        return float(igd_plus_indicator(norm_current))
    else:
        return igd(current_front, reference_front)  # fallback


def spacing(front):
    """
    Spacing metric – uniformity (smaller = better).
    Now uses proper maximization normalization.
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if front.shape[0] < 2:
        return 0.0
    
    norm_front, _, _ = _normalize_to_maximization_cube(front)
    
    if _HAS_PYMOO:
        spacing_indicator = Spacing()
        return float(spacing_indicator(norm_front))
    else:
        dists = np.linalg.norm(norm_front[:, None, :] - norm_front[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        min_d = dists.min(axis=1)
        mean_d = np.mean(min_d)
        if mean_d == 0:
            return 0.0
        return float(np.sqrt(np.mean((min_d - mean_d) ** 2)))


def spread(front):
    """
    Spread (Delta) metric – extent and uniformity (smaller = better).
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if front.shape[0] < 2:
        return 1.0
    
    norm_front, _, _ = _normalize_to_maximization_cube(front)
    
    d_extreme = np.linalg.norm(norm_front.max(axis=0) - norm_front.min(axis=0))
    idx = np.lexsort((norm_front[:, 1], norm_front[:, 0]))
    sorted_f = norm_front[idx]
    d_consec = np.linalg.norm(np.diff(sorted_f, axis=0), axis=1)
    d_bar = np.mean(d_consec) if len(d_consec) > 0 else 0.0
    
    numerator = d_extreme + np.sum(np.abs(d_consec - d_bar))
    denominator = d_extreme + (len(front) - 1) * d_bar + 1e-12
    return float(numerator / denominator)


def compute_all_metrics(front_points, reference_front=None):
    """
    Compute all metrics with correct normalization.
    Expected ranges after convergence:
        - IGD, IGD+ : ~0.01 – 0.15
        - Hypervolume: ~0.75 – 1.05
        - Spacing: low values indicate good uniformity
    """
    front = np.atleast_2d(np.asarray(front_points, dtype=float))
    if front.shape[0] < 2:
        return np.nan, np.nan, 0.0, 1.0, 0.0
    
    # Extract non-dominated front
    front_nd = np.array(nd_filter(front.tolist()))
    
    hv_val = hypervolume_normalized(front_nd)
    spacing_val = spacing(front_nd)
    spread_val = spread(front_nd)
    
    igd_val = igd(front_nd, reference_front) if reference_front is not None else np.nan
    igd_plus_val = igd_plus(front_nd, reference_front) if reference_front is not None else np.nan
    
    return igd_val, igd_plus_val, spacing_val, spread_val, hv_val

def deterministic_filter_width(hru, individual, force_width=None):

    if force_width is not None:
        return force_width
    
    # Safely convert individual (DEAP object) to tuple of integers for hashing
    ind_tuple = tuple(int(gene) for gene in individual)
    key = hash((int(hru), ind_tuple))
    widths = [5.0, 10.0, 15.0]
    return widths[abs(key) % len(widths)]


def dominant_bmp(individual, cluster_hru_map, current_num_clusters, hru_area_dict):
    area_by_bmp = defaultdict(float)
    for cluster_id in range(1, current_num_clusters + 1):
        bmp = individual[cluster_id - 1]
        if bmp > 0:
            hrus = cluster_hru_map.get(cluster_id, [])
            cluster_area = sum(hru_area_dict.get(hru, 0.0) for hru in hrus)
            area_by_bmp[bmp] += cluster_area
    if not area_by_bmp:
        return 0
    return max(area_by_bmp.items(), key=lambda x: x[1])[0]



def normalize_fitness(fitness, min_vals, max_vals):
    """Normalize fitness values to [0, 1] range."""
    normalized = []
    for f, min_v, max_v in zip(fitness, min_vals, max_vals):
        if max_v - min_v == 0:
            norm = 0.0
        else:
            norm = (f - min_v) / (max_v - min_v)
        norm = max(0.0, min(1.0, norm))  # Ensure it's within the [0, 1] range
        normalized.append(norm)
    return normalized

def to_minimization_vector(f):

    flow, sed, cost = f
    return np.array([-flow, -sed, cost], dtype=float)

def compute_pbi(fitness, lambda_vec, mu=CONFIG["pbi_mu"],
                min_vals=None, max_vals=None):

    try:
        # --- 1) Convert to minimization vector ---
        f_min = to_minimization_vector(fitness)  # shape (3,)

        # --- 2) Build / validate normalization bounds ---
        if min_vals is None or max_vals is None:
            # Fallback: add a small artificial range so we don't get zero-range
            min_vals = f_min - 1.0
            max_vals = f_min + 1.0

        min_vals = np.asarray(min_vals, dtype=float)
        max_vals = np.asarray(max_vals, dtype=float)

        # Ensure same shape
        if min_vals.shape != f_min.shape or max_vals.shape != f_min.shape:
            logging.error(
                f"compute_pbi: shape mismatch: f_min={f_min.shape}, "
                f"min_vals={min_vals.shape}, max_vals={max_vals.shape}"
            )
            return float('inf')

        # Range; if a dimension is degenerate, give it a small range (not 1.0)
        rng = max_vals - min_vals
        rng = np.where(rng > 1e-9, rng, 1.0)  # avoid division by ~0

        # --- 3) Normalise to [0,1] ---
        f_norm = (f_min - min_vals) / rng
        f_norm = np.clip(f_norm, 0.0, 1.0)

        # --- 4) Normalise weight vector λ ---
        lam = np.asarray(lambda_vec, dtype=float)
        if not np.any(lam):
            # If all zeros, fallback to equal weights
            lam = np.ones_like(f_norm)
        lam_norm = np.linalg.norm(lam)
        lam = lam / (lam_norm + 1e-12)   # unit-length direction

        # --- 5) Compute d1 and d2 in normalised space ---
        d1 = float(np.dot(f_norm, lam))                # projection length
        d2 = float(np.linalg.norm(f_norm - d1 * lam))  # perpendicular distance

        pbi_val = d1 + mu * d2

        # Optional safety log for debugging weird explosions
        if pbi_val > 10.0:
            logging.debug(
                f"PBI unusually large: {pbi_val:.4f} | "
                f"f_norm={f_norm}, lam={lam}, d1={d1:.4f}, d2={d2:.4f}"
            )

        return pbi_val

    except Exception as e:
        logging.error(f"Error in compute_pbi: {e}")
        return float('inf')


def update_hv_ref_point(pareto_front):
    """Update the reference point for hypervolume dynamically based on Pareto front."""
    if pareto_front:
        max_values = np.max(np.array(pareto_front), axis=0)  # Find the maximum in each dimension
        ref_point = max_values + 0.05  # Slightly adjust to ensure the reference point is outside the front
    else:
        ref_point = [1.05, 1.05, 1.05]  # Default reference point if Pareto front is empty
    return ref_point

# --------------------------------------------------------------
# Normalise objectives to [0,1] using dynamic min/max
# --------------------------------------------------------------
def normalize_objs(points, mins=None, maxs=None):

    pts = np.asarray(points, dtype=float)
    if mins is None:
        mins = pts.min(axis=0)
    if maxs is None:
        maxs = pts.max(axis=0)
    rng = np.where(maxs > mins, maxs - mins, 1.0)  # avoid division by 0
    norm = (pts - mins) / rng
    return np.clip(norm, 0.0, 1.0), np.array(mins), np.array(maxs)

def save_checkpoint(pop, hof, gen, swat_run_count, output_dir):
    """Save checkpoint data for resuming optimization."""
    checkpoint_data = {
        'population': pop,
        'hof': hof,
        'gen': gen,
        'swat_run_count': swat_run_count,
        'random_state': random.getstate(),
        'np_random_state': np.random.get_state()
    }
    path = os.path.join(output_dir, f'checkpoint_gen_{gen}.pkl')
    try:
        with open(path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        logging.info(f"Checkpoint saved at generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save checkpoint: {e}")

def load_checkpoint(output_dir):
    """Load checkpoint data to resume optimization."""
    checkpoint_files = [f for f in os.listdir(output_dir) if f.startswith('checkpoint_gen_') and f.endswith('.pkl')]
    if not checkpoint_files:
        return None
    latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))
    try:
        with open(os.path.join(output_dir, latest_checkpoint), 'rb') as f:
            checkpoint_data = pickle.load(f)
        logging.info(f"Checkpoint loaded: {latest_checkpoint}")
        return checkpoint_data
    except Exception as e:
        logging.warning(f"Failed to load checkpoint {latest_checkpoint}: {e}")
        return None

def load_hru_area_data(excel_file):
    """Load HRU data from Excel file and convert to numeric types."""
    logging.info(f"Loading HRU data from {excel_file}")
    try:
        hru_data = pd.read_excel(excel_file, engine='openpyxl')
        required_columns = ['HRUGIS', 'SUB', 'AREAkm2']
        if not all(col in hru_data.columns for col in required_columns):
            raise ValueError(f"Missing required columns in {excel_file}: {required_columns}")
        hru_data['HRUGIS'] = pd.to_numeric(hru_data['HRUGIS'], errors='coerce')
        hru_data['SUB'] = pd.to_numeric(hru_data['SUB'], errors='coerce')
        hru_data['AREAkm2'] = pd.to_numeric(hru_data['AREAkm2'], errors='coerce')
        if hru_data[['HRUGIS', 'SUB', 'AREAkm2']].isna().any().any():
            logging.warning("NaN values found in HRU data after conversion")
            hru_data = hru_data.dropna(subset=['HRUGIS', 'SUB', 'AREAkm2'])
        logging.info(f"Loaded {len(hru_data)} HRUs")
        return hru_data
    except Exception as e:
        logging.error(f"Error loading HRU data: {e}")
        raise

def get_hru_land_use(mgt_file_path):
    """Extract land use from MGT file."""
    try:
        with open(mgt_file_path, 'r', encoding='cp1252') as file:
            first_line = file.readline().strip()
            parts = first_line.split()
            for part in parts:
                if part.startswith("Luse:"):
                    return part
            return None
    except Exception as e:
        logging.error(f"Error reading land use from {mgt_file_path}: {e}")
        return None

def get_hrus_for_subbasins(sub_basins, directory, hru_data):
    """Filter HRUs based on sub-basins and land use, and build dicts for area and subbasin."""
    logging.info(f"Filtering HRUs for {len(sub_basins)} sub-basins")
    filtered_hrus = hru_data[hru_data['SUB'].isin(sub_basins)]['HRUGIS'].dropna().tolist()
    logging.info(f"Found {len(filtered_hrus)} HRUs before land use filtering")
    existing_hrus = []
    hru_land_use_dict = {}
    land_use_counts = {}
    hru_area_dict = {}
    hru_sub_dict = {}
    for hru in filtered_hrus:
        mgt_file_path = os.path.join(directory, f"{int(hru):09d}.mgt")
        hru_file_path = os.path.join(directory, f"{int(hru):09d}.hru")
        if not os.path.exists(mgt_file_path) or not os.path.exists(hru_file_path):
            logging.warning(f"Missing files for HRU {hru}")
            continue
        land_use = get_hru_land_use(mgt_file_path)
        if land_use and land_use in AGRICULTURAL_LAND_USES:
            land_use_counts[land_use] = land_use_counts.get(land_use, 0) + 1
            existing_hrus.append(int(hru))
            hru_land_use_dict[int(hru)] = land_use
            row = hru_data[hru_data['HRUGIS'] == hru].iloc[0]
            hru_area_dict[int(hru)] = float(row['AREAkm2'])
            hru_sub_dict[int(hru)] = int(row['SUB'])
    logging.info(f"Land use counts: {land_use_counts}")
    logging.info(f"Found {len(existing_hrus)} valid agricultural HRUs")
    return existing_hrus, hru_land_use_dict, hru_area_dict, hru_sub_dict

def perform_hierarchical_clustering(selected_hrus, hru_sub_dict, hru_area_dict,
                                    sensitivity_sed, sensitivity_flow):
    """
    Build a sensitivity-guided hierarchical clustering tree.
    Features used:
        - Subbasin ID
        - Normalized HRU area
        - Weighted sediment sensitivity (high weight to keep critical HRUs separate)
        - Weighted flow sensitivity
    Returns the linkage matrix used by scipy.hierarchy functions.
    """
    # Normalization constants
    max_area = max(hru_area_dict.values()) or 1.0
    max_sed  = max(sensitivity_sed.values())  or 1.0
    max_flow = max(sensitivity_flow.values()) or 1.0

    features = []
    for hru in selected_hrus:
        sub      = hru_sub_dict.get(hru, 0)
        area_norm= hru_area_dict.get(hru, 0.0) / max_area
        sed_sens = sensitivity_sed.get(hru, 0.0)  / max_sed  * 3.0   # Strong weight
        flow_sens= sensitivity_flow.get(hru, 0.0) / max_flow * 2.0  # Moderate weight
        features.append([sub, area_norm, sed_sens, flow_sens])

    features = np.array(features)

    from scipy.cluster.hierarchy import linkage
    Z = linkage(features, method='ward')   # Ward minimizes within-cluster variance
    logging.info("Hierarchical linkage matrix created (sensitivity-guided).")
    return Z
def update_clustering_level(gen, hv_history, linkage_matrix, selected_hrus, current_num_clusters):
    """
    Decide whether to refine (increase) the number of clusters.
    Refinement occurs when Hypervolume improvement is stagnant.
    Returns new_num_clusters and updated cluster_hru_map (dict: cluster_id → list of HRUs).
    """
    # Need enough history to evaluate stagnation
    if len(hv_history) < 5:
        return current_num_clusters, None

    # Average HV improvement over the last 4 steps
    recent_improvements = np.diff(hv_history[-5:])
    avg_improvement = np.mean(recent_improvements)

    if avg_improvement < CONFIG["hv_stability_threshold"]:
        new_num = min(current_num_clusters + 10, CONFIG["max_clusters"])
        if new_num > current_num_clusters:
            from scipy.cluster.hierarchy import fcluster
            labels = fcluster(linkage_matrix, t=new_num, criterion='maxclust')
            new_map = defaultdict(list)
            for i, hru in enumerate(selected_hrus):
                new_map[labels[i]].append(hru)
            logging.info(f"Generation {gen}: Clustering refined from {current_num_clusters} → {new_num} clusters (HV stagnation detected).")
            return new_num, new_map

    return current_num_clusters, None   # No change

def compute_hru_sensitivity(selected_hrus, input_queues, output_queue, swat_run_count,
                            baseline_flow, baseline_sediment,
                            cluster_hru_map, current_num_clusters):
    """
    Compute sensitivity score for each HRU using a perturbation approach.
    
    Since the optimization is cluster-based, random individuals are now generated
    with length equal to the number of clusters (not the number of HRUs).
    Each random BMP assignment applies the same BMP to all HRUs in a cluster.
    
    Parameters:
        selected_hrus           : List of selected agricultural HRU IDs
        input_queues            : List of input queues for slave processes
        output_queue            : Shared output queue
        swat_run_count          : Mutable list containing total SWAT run counter
        baseline_flow           : Baseline mean flow (m³/s/km²)
        baseline_sediment       : Baseline mean sediment (t/month/km²)
        cluster_hru_map         : Dict {cluster_id: [list of HRU IDs in cluster]}
        current_num_clusters    : Current number of clusters (length of individuals)
    
    Returns:
        sensitivity_sed   : Dict {hru_id: sediment sensitivity score}
        sensitivity_flow  : Dict {hru_id: flow sensitivity score}
    """
    num_samples = 200  # Number of random evaluations for reliable statistics
    archived = []      # Store (individual, (flow_red%, sed_red%))
    
    logging.info("Starting HRU sensitivity analysis with perturbation method (cluster-based)...")
    
    for _ in range(num_samples):
        # Generate random individual with length = number of clusters
        ind = [random.choice(BMP_TYPES) for _ in range(current_num_clusters)]
        
        # Evaluate using the full master-slave pipeline (includes cost calculation)
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        
        if fit:
            # Convert absolute outputs to percentage reductions
            flow_red = (baseline_flow - fit[0]) / baseline_flow * 100 if baseline_flow > 0 else 0.0
            sed_red = (baseline_sediment - fit[1]) / baseline_sediment * 100 if baseline_sediment > 0 else 0.0
            archived.append((ind, (flow_red, sed_red)))
    
    # Initialize sensitivity dictionaries
    sensitivity_sed = {hru: 0.0 for hru in selected_hrus}
    sensitivity_flow = {hru: 0.0 for hru in selected_hrus}
    
    # For each HRU, compare average reduction when its cluster had BMP >0 vs BMP=0
    for hru_idx, hru in enumerate(selected_hrus):
        # Find which cluster this HRU belongs to
        hru_cluster = None
        for cid, hrus in cluster_hru_map.items():
            if hru in hrus:
                hru_cluster = cid - 1  # 0-based index in individual
                break
        if hru_cluster is None:
            continue  # Should not happen
        
        applied_sed, not_applied_sed = [], []
        applied_flow, not_applied_flow = [], []
        
        for ind, (flow_red, sed_red) in archived:
            bmp_in_cluster = ind[hru_cluster]
            if bmp_in_cluster > 0:  # BMP applied in this HRU's cluster
                applied_sed.append(sed_red)
                applied_flow.append(flow_red)
            else:
                not_applied_sed.append(sed_red)
                not_applied_flow.append(flow_red)
        
        # Compute sensitivity only if we have enough samples on both sides
        if len(applied_sed) > 10 and len(not_applied_sed) > 10:
            sensitivity_sed[hru] = np.mean(applied_sed) - np.mean(not_applied_sed)
            sensitivity_flow[hru] = np.mean(applied_flow) - np.mean(not_applied_flow)
    
    logging.info("HRU sensitivity computation finished (cluster-based).")
    return sensitivity_sed, sensitivity_flow

def update_monthly_erod(lines):
    """Update monthly CH_ERODMO line to all zeros."""
    for i, line in enumerate(lines):
        if "CH_ERODMO" in line.upper() or line.strip().startswith("0.00 0.00"):  # Detect monthly line
            lines[i] = "  0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00\n"
            return True
    logging.error("Monthly CH_ERODMO line not found")
    return False
def find_and_update_param(lines, keyword, new_value=None, multiplier=None, format_spec='10.4f'):
    """
    Helper function to find a parameter line in SWAT input files (.mgt, .hru, etc.)
    and update its value.
    
    The line format is typically: "     value     | description"
    
    Parameters:
        lines (list): List of lines from the file
        keyword (str): Keyword to search for (e.g., "USLE_P:", "CN2:")
        new_value (float, optional): Absolute new value to set
        multiplier (float, optional): Multiply current value by this factor
        format_spec (str): Format string for writing the value (e.g., '10.2f')
    
    Returns:
        bool: True if found and updated, False otherwise
    """
    keyword_normalized = keyword.strip().lower()
    for i, line in enumerate(lines):
        line_normalized = line.strip().lower()
        if keyword_normalized in line_normalized:
            parts = line.split('|', 1)  # Split at the first '|'
            if len(parts) < 1:
                continue
            value_str = parts[0].strip()
            try:
                value = float(value_str)
                if multiplier is not None:
                    value *= multiplier
                if new_value is not None:
                    value = new_value
                comment = parts[1].strip() if len(parts) > 1 else ''
                # Reconstruct line with proper spacing and formatting
                lines[i] = f" {value:{format_spec}} | {comment}\n"
                return True
            except ValueError:
                logging.error(f"Invalid float value '{value_str}' for keyword '{keyword}' in line {i+1}")
                return False
    logging.error(f"Keyword '{keyword}' not found in file")
    return False
def apply_terrace(mgt_file_path, hru_file_path=None):
    """Apply Terrace BMP by updating USLE_P in .mgt, CN in .mgt, and SLSUBBSN in .hru."""
    try:
        # Update .mgt
        with open(mgt_file_path, 'r', encoding='cp1252') as file:
            lines = file.readlines()
        if not find_and_update_param(lines, "USLE_P:", new_value=0.12, format_spec='10.2f'):
            return False
        if not find_and_update_param(lines, "CN2:", multiplier=0.93, format_spec='10.2f'):
            return False
        with open(mgt_file_path, 'w', encoding='cp1252') as file:
            file.writelines(lines)
        
        # Update .hru for SLSUBBSN (slope length)
        if hru_file_path and os.path.exists(hru_file_path):
            with open(hru_file_path, 'r', encoding='cp1252') as file:
                hru_lines = file.readlines()
            if not find_and_update_param(hru_lines, "SLSUBBSN :", multiplier=0.5, format_spec='12.3f'):
                return False
            with open(hru_file_path, 'w', encoding='cp1252') as file:
                file.writelines(hru_lines)
        
        logging.info(f"Applied Terrace BMP to {mgt_file_path}")
        return True
    except Exception as e:
        logging.error(f"Error applying Terrace BMP: {e}")
        return False

def apply_strip_cropping(mgt_file_path):
    """Apply Strip Cropping BMP by updating USLE_P and CN in .mgt."""
    try:
        with open(mgt_file_path, 'r', encoding='cp1252') as file:
            lines = file.readlines()
        if not find_and_update_param(lines, "USLE_P:", new_value=0.30, format_spec='10.2f'):
            return False
        if not find_and_update_param(lines, "CN2:", multiplier=0.97, format_spec='10.2f'):
            return False
        with open(mgt_file_path, 'w', encoding='cp1252') as file:
            file.writelines(lines)
        logging.info(f"Applied Strip Cropping BMP to {mgt_file_path}")
        return True
    except Exception as e:
        logging.error(f"Error applying Strip Cropping BMP: {e}")
        return False

def apply_contour_farming(mgt_file_path):
    """Apply Contour Farming BMP by updating USLE_P and CN in .mgt."""
    try:
        with open(mgt_file_path, 'r', encoding='cp1252') as file:
            lines = file.readlines()
        if not find_and_update_param(lines, "USLE_P:", new_value=0.50, format_spec='10.2f'):
            return False
        if not find_and_update_param(lines, "CN2:", multiplier=0.93, format_spec='10.2f'):
            return False
        with open(mgt_file_path, 'w', encoding='cp1252') as file:
            file.writelines(lines)
        logging.info(f"Applied Contour Farming BMP to {mgt_file_path}")
        return True
    except Exception as e:
        logging.error(f"Error applying Contour Farming BMP: {e}")
        return False

def apply_filter_strip(mgt_file_path, width):
    """Apply Filter Strip BMP by updating FILTERW in .mgt file."""
    try:
        with open(mgt_file_path, 'r', encoding='cp1252') as file:
            lines = file.readlines()
        if not find_and_update_param(lines, "FILTERW:", new_value=width, format_spec='11.3f'):
            return False
        with open(mgt_file_path, 'w', encoding='cp1252') as file:
            file.writelines(lines)
        logging.info(f"Applied Filter Strip BMP (width={width:.3f}m) to {mgt_file_path}")
        return True
    except Exception as e:
        logging.error(f"Error applying Filter Strip BMP: {e}")
        return False

LINE_CH_COV1 = 7   # line 8 in .rte
LINE_CH_COV2 = 8   # line 9 in .rte
LINE_ERODMO  = 23  # line 24 in .rte

# 3. NEW: Safe line updater
# -----------------------------
def update_rte_line(lines, idx, value, fmt='10.3f'):
    if idx >= len(lines): return False
    parts = lines[idx].split('|', 1)
    comment = parts[1].strip() if len(parts) > 1 else ''
    lines[idx] = f" {value:{fmt}} | {comment}\n"
    return True

# -----------------------------
# 4. FIXED: Grassed Waterway (BMP 5)
# -----------------------------
def apply_grassed_waterway(mgt_file_path, rte_file_path=None):
    """Apply BMP 5 using EXACT line numbers."""
    try:
        if not rte_file_path or not os.path.exists(rte_file_path):
            logging.info(f".rte not found")
            return True
        with open(rte_file_path, 'r', encoding='cp1252') as f:
            rte_lines = f.readlines()
        update_rte_line(rte_lines, LINE_CH_COV1, 0.000)
        update_rte_line(rte_lines, LINE_CH_COV2, 0.001)
        for i, line in enumerate(rte_lines):
            if "CH_N2" in line:
                parts = line.split('|', 1)
                c = parts[1].strip() if len(parts)>1 else ''
                rte_lines[i] = f" 0.400 | {c}\n"
                break
        if LINE_ERODMO < len(rte_lines):
            rte_lines[LINE_ERODMO] = " 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00\n"
        for i, line in enumerate(rte_lines):
            if "CH_EROD" in line and "CH_ERODMO" not in line:
                parts = line.split('|', 1)
                c = parts[1].strip() if len(parts)>1 else ''
                rte_lines[i] = f" 0.000 | {c}\n"
                break
        with open(rte_file_path, 'w', encoding='cp1252') as f:
            f.writelines(rte_lines)
        logging.info(f"Applied Grassed Waterway BMP to {os.path.basename(rte_file_path)}")
        return True
    except Exception as e:
        logging.error(f"Error applying BMP 5: {e}")
        return False

def apply_bmp_to_hru(cluster_id, bmp_type, directory, hru_sub_dict, cluster_hru_map, individual=None):
    """
    Apply a single BMP type to all HRUs in a given cluster.
    Called from slave_process → one call per cluster.
    
    IMPORTANT FIX:
    - For Filter Strip (BMP=4), width is now determined ONCE per cluster using a representative HRU
      (exactly like in calculate_total_cost) → ensures consistency between cost calculation and actual application
    """
    if bmp_type == 0:
        return True
    
    hrus_in_cluster = cluster_hru_map.get(cluster_id, [])
    if not hrus_in_cluster:
        return True
    
    success = True
    
    # Determine width for Filter Strip ONCE per cluster (if needed)
    filter_width = None
    if bmp_type == 4 and individual is not None:
        # Choose a representative HRU (first one after sorting → always the same for the same cluster)
        representative_hru = sorted(hrus_in_cluster)[0]
        
        # Use the same deterministic logic as in cost calculation
        filter_width = deterministic_filter_width(representative_hru, individual)
        
        logging.debug(f"Cluster {cluster_id}: Applying Filter Strip with consistent width = {filter_width}m across all HRUs")
    
    for hru in hrus_in_cluster:
        mgt_file_path = os.path.join(directory, f"{int(hru):09d}.mgt")
        hru_file_path = os.path.join(directory, f"{int(hru):09d}.hru")
        rte_file_path = None
        
        if bmp_type == 5:  # Grassed Waterway needs .rte
            sub = hru_sub_dict.get(hru)
            if sub is not None:
                rte_file_path = os.path.join(directory, f"{str(sub).zfill(5)}0000.rte")
        
        if bmp_type == 1:
            if not apply_terrace(mgt_file_path, hru_file_path):
                success = False
                
        elif bmp_type == 2:
            if not apply_strip_cropping(mgt_file_path):
                success = False
                
        elif bmp_type == 3:
            if not apply_contour_farming(mgt_file_path):
                success = False
                
        elif bmp_type == 4:
            # Use the pre-determined width for the whole cluster
            width_to_use = filter_width if filter_width is not None else 10.0  # fallback (should not happen)
            if not apply_filter_strip(mgt_file_path, width_to_use):
                success = False
                
        elif bmp_type == 5:
            if not apply_grassed_waterway(mgt_file_path, rte_file_path):
                success = False
    
    return success

def run_swat_model(directory, run_number=None):
    """Run SWAT executable with timeout and error handling."""
    prefix = f"Run #{run_number:4d} | " if run_number is not None else ""
    logging.debug(f"{prefix}Starting SWAT run in: {directory}")

    swat_exe = os.path.join(directory, "swat.exe")
    if not os.path.exists(swat_exe):
        logging.error(f"{prefix}swat.exe not found in {directory}")
        return False

    try:
        result = subprocess.run(
            [swat_exe],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=300  # 300 seconds timeout
        )
        if result.returncode == 0:
            logging.debug(f"{prefix}SWAT run completed successfully")
            return True
        else:
            logging.error(f"{prefix}SWAT failed (code {result.returncode}): {result.stderr[-500:]}")
            return False
    except subprocess.TimeoutExpired:
        logging.error(f"{prefix}SWAT run timed out after 300s")
        return False
    except Exception as e:
        logging.error(f"{prefix}SWAT exception: {e}")
        return False

def calculate_mean_flow_and_sediment(file_path, sub_basins_for_evaluation):

    if not os.path.exists(file_path):
        logging.error(f"Output file {file_path} does not exist")
        return 0.0, 0.0

    try:
        # Define column positions in fixed-width .rch file (SWAT standard)
        colspecs = [
            (6, 10),   # RCH: Reach number
            (11, 19),  # GIS: GIS ID
            (20, 25),  # MON: Month
            (25, 37),  # AREA: Subbasin area (km²)
            (37, 49),  # FLOW_IN: Inflow (m³/s)
            (49, 61),  # FLOW_OUT: Outflow (m³/s)
            (61, 73),  # EVAP: Evaporation
            (73, 85),  # TLOSS: Transmission loss
            (85, 97),  # SED_IN: Sediment in (ton)
            (97, 109)  # SED_OUT: Sediment out (ton)
        ]
        names = ['RCH', 'GIS', 'MON', 'AREA', 'FLOW_IN', 'FLOW_OUT',
                 'EVAP', 'TLOSS', 'SED_IN', 'SED_OUT']

        # Read fixed-width file, skip first 9 header lines
        data = pd.read_fwf(
            file_path,
            skiprows=9,
            colspecs=colspecs,
            header=None,
            names=names,
            encoding='cp1252'
        )

        # Convert critical columns to numeric, coerce errors to NaN
        data['RCH'] = pd.to_numeric(data['RCH'], errors='coerce')
        data['AREA'] = pd.to_numeric(data['AREA'], errors='coerce')
        data['FLOW_OUT'] = pd.to_numeric(data['FLOW_OUT'], errors='coerce')
        data['SED_OUT'] = pd.to_numeric(data['SED_OUT'], errors='coerce')

        # Drop rows with invalid data in key columns
        data = data.dropna(subset=['RCH', 'AREA', 'FLOW_OUT', 'SED_OUT'])

        # Filter only target sub-basins (reaches)
        filtered = data[data['RCH'].isin(sub_basins_for_evaluation)]

        if filtered.empty:
            logging.warning(f"No valid data found for subbasins {sub_basins_for_evaluation} in {file_path}")
            return 0.0, 0.0

        # --- Area-weighted average ---
        total_sed_load = (filtered['SED_OUT'] * filtered['AREA']).sum()   # ton/month * km²
        total_flow_rate = (filtered['FLOW_OUT'] * filtered['AREA']).sum() # m³/s * km²
        total_area = filtered['AREA'].sum()                               # km²

        if total_area <= 0:
            logging.warning("Total area is zero after filtering.")
            return 0.0, 0.0

        # Weighted mean: load per unit area
        mean_sed = total_sed_load / total_area      # ton/month per km²
        mean_flow = total_flow_rate / total_area    # m³/s per km²

        return mean_flow, mean_sed

    except Exception as e:
        logging.error(f"Error reading or processing output.rch: {e}")
        return 0.0, 0.0

def init_cache(cache_file):
    """Initialize SQLite cache for evaluation results."""
    try:
        conn = sqlite3.connect(cache_file)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS evaluations (
                individual TEXT PRIMARY KEY,
                flow_reduction REAL,
                sediment_reduction REAL,
                total_cost REAL
            )
        ''')
        conn.commit()
        logging.info(f"Initialized cache {cache_file}")
        return conn
    except Exception as e:
        logging.error(f"Failed to initialize cache {cache_file}: {e}")
        return None

def check_cache(individual, conn):
    """Check if evaluation result exists in cache."""
    if conn is None:
        return None
    try:
        cursor = conn.cursor()
        ind_str = json.dumps(individual)
        cursor.execute("SELECT flow_reduction, sediment_reduction, total_cost FROM evaluations WHERE individual = ?", (ind_str,))
        result = cursor.fetchone()
        if result:
            logging.debug(f"Cache hit for individual: {ind_str}")
            return result
        return None
    except Exception as e:
        logging.error(f"Error checking cache: {e}")
        return None

def store_cache(individual, fitness, conn):
    """Store evaluation result in cache."""
    if conn is None:
        return
    try:
        cursor = conn.cursor()
        ind_str = json.dumps(individual)
        cursor.execute(
            "INSERT OR REPLACE INTO evaluations (individual, flow_reduction, sediment_reduction, total_cost) VALUES (?, ?, ?, ?)",
            (ind_str, fitness[0], fitness[1], fitness[2])
        )
        conn.commit()
        logging.debug(f"Stored in cache: {ind_str}")
    except Exception as e:
        logging.error(f"Error storing in cache: {e}")

def prepare_slave_directories(base_dir, num_slaves, main_txt_inout_dir):
    """Prepare directories for slave processes."""
    logging.info(f"Preparing {num_slaves} slave directories")
    os.makedirs(os.path.join(base_dir, 'cache'), exist_ok=True)
    for i in range(num_slaves):
        slave_dir = os.path.join(base_dir, f'slave{i:02}')
        if os.path.exists(slave_dir):
            shutil.rmtree(slave_dir)
        shutil.copytree(main_txt_inout_dir, slave_dir)
        logging.info(f"Created slave directory: {slave_dir}")

def slave_process(slave_id, input_queue, output_queue, baseline_flow, baseline_sediment,
                  selected_hrus, cache_file, hru_sub_dict, backup_path, hru_area_dict):
    """
    Slave process for parallel SWAT evaluation with cluster-based BMP application.
    
    Each task received contains:
        (individual, current_run, cluster_hru_map, current_num_clusters)
    
    - individual: list of BMP types (length = current_num_clusters)
    - cluster_hru_map: dict {cluster_id: [list of HRU IDs in cluster]}
    - current_num_clusters: int
    """
    slave_dir = os.path.join(os.getcwd(), f'slave{slave_id:02}')
    logging.info(f"SLAVE {slave_id}: Starting in {slave_dir}")

    if not os.path.exists(slave_dir):
        logging.error(f"SLAVE {slave_id}: Directory {slave_dir} does not exist!")
        return

    conn = init_cache(cache_file)
    if conn is None:
        logging.error(f"SLAVE {slave_id}: Failed to initialize cache")
        return

    task_count = 0
    max_retries = 2

    while True:
        data = input_queue.get()
        if data is None:
            logging.info(f"SLAVE {slave_id}: Processed {task_count} tasks. Shutting down.")
            break

        if len(data) == 4:
            individual, current_run, cluster_hru_map, current_num_clusters = data
        else:
            logging.warning(f"SLAVE {slave_id}: Invalid data format. Skipping.")
            output_queue.put((None, None))
            continue

        task_count += 1
        prefix = f"Run #{current_run:4d} | SLAVE {slave_id} | "

        # Calculate cost using cluster-based function
        cost = calculate_total_cost(individual, cluster_hru_map, current_num_clusters, hru_area_dict)

        # Check cache
        cached = check_cache(individual, conn)
        if cached:
            fitness = (cached[0], cached[1], cost)
            logging.debug(f"{prefix}Cache HIT")
            output_queue.put((individual, fitness))
            continue

        # Restore clean state
        restore_success = True
        for hru in selected_hrus:
            for ext in ['.mgt', '.hru']:
                src = os.path.join(backup_path, f"{int(hru):09d}{ext}")
                dst = os.path.join(slave_dir, f"{int(hru):09d}{ext}")
                if os.path.exists(src):
                    try:
                        shutil.copy(src, dst)
                    except Exception as e:
                        logging.warning(f"{prefix}Failed to restore {dst}: {e}")
                        restore_success = False

        for sub in set(hru_sub_dict.values()):
            src = os.path.join(backup_path, f"{str(sub).zfill(5)}0000.rte")
            dst = os.path.join(slave_dir, f"{str(sub).zfill(5)}0000.rte")
            if os.path.exists(src):
                try:
                    shutil.copy(src, dst)
                except Exception as e:
                    logging.warning(f"{prefix}Failed to restore .rte for sub {sub}: {e}")

        output_rch = os.path.join(slave_dir, 'output.rch')
        if os.path.exists(output_rch):
            try:
                os.remove(output_rch)
            except:
                pass

        # Apply BMPs per cluster
        all_applied = True
        for cluster_id in range(1, current_num_clusters + 1):
            bmp_type = individual[cluster_id - 1]
            if bmp_type == 0:
                continue
            if not apply_bmp_to_hru(cluster_id, bmp_type, slave_dir, hru_sub_dict, cluster_hru_map, individual):
                all_applied = False
                logging.warning(f"{prefix}Failed to apply BMP {bmp_type} to cluster {cluster_id}")

        # Run SWAT
        swat_success = False
        for attempt in range(max_retries + 1):
            if all_applied and run_swat_model(slave_dir, run_number=current_run):
                swat_success = True
                break
            if attempt < max_retries:
                time.sleep(3)

        # Compute fitness
        if swat_success and all_applied and os.path.exists(output_rch):
            flow, sed = calculate_mean_flow_and_sediment(output_rch, SUB_BASINS_FOR_EVALUATION)
            flow_red = max(0.0, (baseline_flow - flow) / baseline_flow * 100 if baseline_flow > 0 else 0.0)
            sed_red = max(0.0, (baseline_sediment - sed) / baseline_sediment * 100 if baseline_sediment > 0 else 0.0)
            fitness = (flow_red, sed_red, cost)
            store_cache(individual, fitness, conn)
        else:
            fitness = None
            logging.warning(f"{prefix}FAILED")

        output_queue.put((individual, fitness))

    if conn:
        conn.close()
def is_valid_individual(individual):
    """Check if individual has valid fitness values."""
    return hasattr(individual, 'fitness') and individual.fitness.valid

def clean_population(pop):
    """Remove individuals with invalid fitness."""
    return [ind for ind in pop if is_valid_individual(ind)]

def clean_hof(hof):
    """Clean Hall of Fame by removing invalid individuals."""
    valid_hof = tools.ParetoFront()
    valid_hof.update([ind for ind in hof if is_valid_individual(ind)])
    return valid_hof

def calculate_igd(hof, reference_front):
    """Calculate Inverted Generational Distance."""
    if not hof or not reference_front:
        return 0.0
    front_points = np.array([ind.fitness.values for ind in hof if is_valid_individual(ind)])
    ref_points = np.array(reference_front)
    if len(front_points) == 0 or len(ref_points) == 0:
        return 0.0
    dists = np.min(np.linalg.norm(ref_points[:, None] - front_points, axis=2), axis=1)
    return np.mean(dists)

def calculate_spacing(hof):
    """Calculate Spacing metric."""
    front_points = np.array([ind.fitness.values for ind in hof if is_valid_individual(ind)])
    if len(front_points) < 2:
        return 0.0
    dists = np.min(np.linalg.norm(front_points[:, None] - front_points, axis=2) + np.eye(len(front_points)) * np.inf, axis=1)
    mean_dist = np.mean(dists)
    spacing = np.sqrt(np.mean((dists - mean_dist) ** 2))
    return spacing

def calculate_spread(hof):
    """Calculate Spread metric."""
    front_points = np.array([ind.fitness.values for ind in hof if is_valid_individual(ind)])
    if len(front_points) < 2:
        return 0.0
    min_points = np.min(front_points, axis=0)
    max_points = np.max(front_points, axis=0)
    extent = np.linalg.norm(max_points - min_points)
    return extent


def master_evaluate(individual, input_queues, output_queue, swat_run_count,
                    cluster_hru_map, current_num_clusters):
    """
    Evaluate an individual where genes represent BMPs per cluster.
    """
    swat_run_count[0] += 1
    current_run = swat_run_count[0]

    queue_idx = random.randint(0, len(input_queues) - 1)
    input_queues[queue_idx].put((individual, current_run, cluster_hru_map, current_num_clusters))

    recv_data = output_queue.get()
    recv_ind, fitness = recv_data

    if recv_ind != individual:
        logging.warning(f"Run #{current_run}: Gene mismatch in received individual")
        return None

    if fitness is None:
        logging.warning(f"Run #{current_run}: Evaluation failed")
        return None

    logging.debug(
        f"Run #{current_run} | Flow={fitness[0]:.3f}% | Sed={fitness[1]:.3f}% | Cost={fitness[2]/1e6:.3f}M"
    )
    return fitness
def save_pareto_front(gen, output_dir, hof, reference_front, cluster_hru_map, current_num_clusters, hru_area_dict):
    """
    Save the current Pareto front (Hall of Fame) to a CSV file for the given generation.
    
    Enhanced with detailed traceability:
      - Cluster_Details: BMP type + total area per active cluster
      - Cluster_HRUs: Complete list of HRU IDs in each active cluster
      - Active_HRUs: Total number of HRUs receiving any BMP (>0)
      - Num_Selected_HRUs: Same as above (kept for backward compatibility)
      - Selected_BMPs: List of applied BMP types (e.g., "1,4,5")
    """
    csv_path = os.path.join(output_dir, f'pareto_gen_{gen}.csv')
    valid_inds = [ind for ind in hof if is_valid_individual(ind) and len(ind.fitness.values) == 3]
    if not valid_inds:
        logging.warning(f"Gen {gen}: No valid individuals to save.")
        return

    front_values = [ind.fitness.values for ind in valid_inds]
    igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(front_values, reference_front)

    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a' if not write_header else 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "Solution", "Flow_Reduction (%)", "Sediment_Reduction (%)", "Total_Cost (M$/yr)",
                "Dominant_BMP", "Active_Clusters", "Active_HRUs", "Num_Selected_HRUs", "Selected_BMPs",
                "Cluster_Details", "Cluster_HRUs",
                "PBI", "IGD", "IGD+", "Spacing", "Spread", "Hypervolume", "Label"
            ])

        for ind in valid_inds:
            flow, sed, cost = ind.fitness.values

            # Dominant BMP (by area)
            dom_bmp_id = dominant_bmp(ind, cluster_hru_map, current_num_clusters, hru_area_dict)
            dom_bmp_name = BMP_NAMES.get(dom_bmp_id, "Mixed")

            # Active clusters and HRUs
            active_clusters = 0
            active_hrus_count = 0
            selected_bmps = set()
            cluster_details = []
            cluster_hru_list = []

            for cid in range(1, current_num_clusters + 1):
                bmp = ind[cid - 1]
                if bmp > 0:
                    active_clusters += 1
                    hrus = cluster_hru_map.get(cid, [])
                    active_hrus_count += len(hrus)
                    selected_bmps.add(bmp)

                    area = sum(hru_area_dict.get(hru, 0.0) for hru in hrus)
                    cluster_details.append(f"C{cid}:{BMP_NAMES.get(bmp)}(area={area:.2f}km²)")

                    hrus_sorted = sorted(hrus)
                    hru_str = ", ".join(map(str, hrus_sorted)) if hrus_sorted else ""
                    cluster_hru_list.append(f"C{cid}: [{hru_str}]")

            cluster_str = "; ".join(cluster_details) if cluster_details else "None"
            cluster_hrus_str = "; ".join(cluster_hru_list) if cluster_hru_list else "None"
            selected_bmps_str = ", ".join(map(str, sorted(selected_bmps))) if selected_bmps else "None"

            # PBI
            pbi_val = compute_pbi(ind.fitness.values, CONFIG["lambda_vec"], CONFIG["pbi_mu"],
                                  CONFIG["min_fitness"], CONFIG["max_fitness"])

            # Label
            label = getattr(ind, 'label', "Optimized")

            writer.writerow([
                "".join(map(str, ind)),
                f"{flow:.4f}",
                f"{sed/10.0:.4f}",
                f"{cost/1e6:.4f}",
                dom_bmp_name,
                active_clusters,
                active_hrus_count,           # ← جدید: تعداد HRUهایی که BMP دریافت کردن
                active_hrus_count,           # ← برای سازگاری با اسم قدیمی
                selected_bmps_str,           # ← جدید: لیست BMPهای اعمال‌شده (مثلاً "1,4,5")
                cluster_str,
                cluster_hrus_str,
                f"{pbi_val:.6f}",
                f"{igd_val:.6f}" if not np.isnan(igd_val) else "NaN",
                f"{igd_plus_val:.6f}" if not np.isnan(igd_plus_val) else "NaN",
                f"{spacing_val:.6f}",
                f"{spread_val:.6f}",
                f"{hv_val:.6f}",
                label
            ])

    logging.info(f"Gen {gen}: Saved {len(valid_inds)} Pareto solutions with detailed HRU/BMP information")
    
def plot_pareto_front(hof, gen, output_dir, hru_area_dict, cluster_hru_map, current_num_clusters, strategic=None):
    """
    Generate detailed 3D and 2D scatter plots of the current Pareto front.
    Colors are based on the dominant BMP (by cluster area).
    Filter strip width is differentiated by color shade.
    
    Parameters:
        hof                  : DEAP HallOfFame with current non-dominated solutions
        gen                  : Current generation
        output_dir           : Directory to save plots
        hru_area_dict        : dict {hru_id: area in km²}
        cluster_hru_map      : dict {cluster_id: [hru list]}
        current_num_clusters : Number of clusters (individual length)
        strategic            : List of strategic individuals for highlighting (optional)
    """
    valid_indices = [i for i, ind in enumerate(hof) if is_valid_individual(ind)]
    if not valid_indices:
        logging.warning(f"No valid individuals for plotting at generation {gen}")
        return

    flow_reductions = [hof[i].fitness.values[0] for i in valid_indices]
    sediment_reductions = [hof[i].fitness.values[1] / 10.0 for i in valid_indices]  # Scaled for better visual balance
    costs = [hof[i].fitness.values[2] / 1e6 for i in valid_indices]

    # Correct dominant BMP calculation using clusters
    bmp_types = [dominant_bmp(hof[i], cluster_hru_map, current_num_clusters, hru_area_dict) for i in valid_indices]

    # Determine filter strip width (used only for color variation)
    filter_widths = []
    for i, bmp in enumerate(bmp_types):
        if bmp == 4:
            ind = hof[valid_indices[i]]
            width = deterministic_filter_width(
                next(iter(cluster_hru_map.get(1, [0]))),  # Use any HRU in first cluster as proxy
                ind,
                force_width=getattr(ind, 'force_filter_width', None)
            )
            filter_widths.append(width)
        else:
            filter_widths.append(None)

    # Color mapping: main BMPs + filter strip shades
    bmp_colors = {1: '#FF4040', 2: '#40FF40', 3: '#4040FF', 5: '#FFA500'}
    filter_shades = {5.0: '#800080', 10.0: '#A52A2A', 15.0: '#DDA0DD'}
    colors = []
    for bmp, width in zip(bmp_types, filter_widths):
        if bmp == 4 and width in filter_shades:
            colors.append(filter_shades[width])
        elif bmp in bmp_colors:
            colors.append(bmp_colors[bmp])
        else:
            colors.append('gray')

    # Highlight strategic individuals (e.g., zero-cost, uniform BMPs)
    strategic_ids = {id(ind) for ind in strategic} if strategic else set()
    sizes = [180 if id(hof[i]) in strategic_ids else 80 for i in valid_indices]
    edgecolors = ['red' if id(hof[i]) in strategic_ids else 'black' for i in valid_indices]
    linewidths = [2.5 if id(hof[i]) in strategic_ids else 1.0 for i in valid_indices]

    def millions_formatter(x, pos):
        return f'{x:.1f}M'

    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 14,
        'axes.labelsize': 14, 'axes.titlesize': 16,
        'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'legend.fontsize': 12, 'figure.figsize': (12, 10)
    })

    # Legend elements
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Terraces', markerfacecolor='#FF4040', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Strip Cropping', markerfacecolor='#40FF40', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Contour Farming', markerfacecolor='#4040FF', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 5m', markerfacecolor='#800080', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 10m', markerfacecolor='#A52A2A', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 15m', markerfacecolor='#DDA0DD', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Grassed Waterway', markerfacecolor='#FFA500', markersize=10),
    ]

    # 3D Plot
    fig3d = plt.figure()
    ax3d = fig3d.add_subplot(111, projection='3d')
    ax3d.scatter(flow_reductions, sediment_reductions, costs,
                 c=colors, s=sizes, alpha=0.6, edgecolors=edgecolors, linewidths=linewidths)
    ax3d.set_xlabel('Flow Reduction (%)', labelpad=15, fontweight='bold')
    ax3d.set_ylabel('Sediment Reduction (%)', labelpad=20, fontweight='bold')
    ax3d.set_zlabel('Total Cost (Million USD/year)', labelpad=25, fontweight='bold')
    ax3d.grid(True, linestyle='--', alpha=0.7)
    ax3d.view_init(elev=30, azim=120)
    ax3d.zaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax3d.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), ncol=1, frameon=True)
    plt.savefig(os.path.join(output_dir, f'pareto_3d_gen_{gen}.png'), dpi=600, bbox_inches='tight')
    plt.close(fig3d)

    # 2D Projections
    for x, y, name, ylabel in [
        (flow_reductions, sediment_reductions, 'flow_sed', 'Sediment Reduction (%)'),
        (flow_reductions, costs, 'flow_cost', 'Total Cost (Million USD/year)'),
        (sediment_reductions, costs, 'sed_cost', 'Total Cost (Million USD/year)')
    ]:
        fig = plt.figure(figsize=(10, 8))
        plt.scatter(x, y, c=colors, s=sizes, alpha=0.6, edgecolors=edgecolors, linewidths=linewidths)
        plt.xlabel('Flow Reduction (%)' if 'flow' in name else 'Sediment Reduction (%)', fontweight='bold')
        plt.ylabel(ylabel, fontweight='bold')
        if 'cost' in name:
            plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), ncol=1, frameon=True)
        plt.savefig(os.path.join(output_dir, f'pareto_{name}_gen_{gen}.png'), dpi=600, bbox_inches='tight')
        plt.close(fig)

    logging.info(f"Plots saved for generation {gen}")
def plot_pareto_panel(hof, gen, output_dir, hru_area_dict, cluster_hru_map, current_num_clusters, strategic=None):
    """
    Create a compact 2×2 panel: three 2D projections + one 3D plot.
    Uses cluster-based dominant BMP for coloring.
    
    Parameters:
        hof                  : HallOfFame with current solutions
        gen                  : Current generation
        output_dir           : Output directory for the panel image
        hru_area_dict        : HRU areas (km²)
        cluster_hru_map      : Mapping from cluster ID to HRUs
        current_num_clusters : Current number of clusters
        strategic            : Strategic individuals to highlight
    """
    valid_indices = [i for i, ind in enumerate(hof) if is_valid_individual(ind)]
    if not valid_indices:
        logging.warning(f"No valid individuals for plotting at generation {gen}")
        return

    flow = [hof[i].fitness.values[0] for i in valid_indices]
    sed = [hof[i].fitness.values[1] / 10.0 for i in valid_indices]  # Scaled sediment
    cost = [hof[i].fitness.values[2] / 1e6 for i in valid_indices]

    # Correct dominant BMP using clusters
    bmp_types = [dominant_bmp(hof[i], cluster_hru_map, current_num_clusters, hru_area_dict) for i in valid_indices]

    # Filter strip width detection (for color shades)
    filter_widths = []
    for i, bmp in enumerate(bmp_types):
        if bmp == 4:
            ind = hof[valid_indices[i]]
            width = deterministic_filter_width(
                next(iter(cluster_hru_map.get(1, [0]))),  # Any HRU as proxy
                ind,
                force_width=getattr(ind, 'force_filter_width', None)
            )
            filter_widths.append(width)
        else:
            filter_widths.append(None)

    # Highlighting for strategic solutions
    strategic_ids = {id(ind) for ind in strategic} if strategic else set()
    sizes = [180 if id(hof[i]) in strategic_ids else 80 for i in valid_indices]
    edgecolors = ['red' if id(hof[i]) in strategic_ids else 'black' for i in valid_indices]
    linewidths = [2.5 if id(hof[i]) in strategic_ids else 1.0 for i in valid_indices]

    # Color scheme
    filter_shades = {5.0: '#800080', 10.0: '#A52A2A', 15.0: '#DDA0DD'}
    colors = []
    for bmp, width in zip(bmp_types, filter_widths):
        if bmp == 4 and width in filter_shades:
            colors.append(filter_shades[width])
        elif bmp == 1: colors.append('#D32F2F')   # Terraces
        elif bmp == 2: colors.append('#388E3C')   # Strip Cropping
        elif bmp == 3: colors.append('#1976D2')   # Contour Farming
        elif bmp == 5: colors.append('#F57C00')   # Grassed Waterway
        else: colors.append('#757575')            # None or mixed

    # Legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Terraces', markerfacecolor='#D32F2F', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Strip Cropping', markerfacecolor='#388E3C', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Contour Farming', markerfacecolor='#1976D2', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 5m', markerfacecolor='#800080', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 10m', markerfacecolor='#A52A2A', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip 15m', markerfacecolor='#DDA0DD', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Grassed Waterway', markerfacecolor='#F57C00', markersize=10),
    ]

    def millions_formatter(x, pos):
        return f'{x:.1f}M'

    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 11,
        'axes.labelsize': 12, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
    })

    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.25)

    # 2D plots
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(flow, sed, c=colors, s=sizes, alpha=0.7, edgecolors=edgecolors, linewidths=linewidths)
    ax1.set_xlabel('Flow Reduction (%)', fontweight='bold')
    ax1.set_ylabel('Sediment Reduction (%)', fontweight='bold')
    ax1.set_title('Flow vs Sediment', fontweight='bold', pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(flow, cost, c=colors, s=sizes, alpha=0.7, edgecolors=edgecolors, linewidths=linewidths)
    ax2.set_xlabel('Flow Reduction (%)', fontweight='bold')
    ax2.set_ylabel('Cost (Million USD/year)', fontweight='bold')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax2.set_title('Flow vs Cost', fontweight='bold', pad=10)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(sed, cost, c=colors, s=sizes, alpha=0.7, edgecolors=edgecolors, linewidths=linewidths)
    ax3.set_xlabel('Sediment Reduction (%)', fontweight='bold')
    ax3.set_ylabel('Cost (Million USD/year)', fontweight='bold')
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax3.set_title('Sediment vs Cost', fontweight='bold', pad=10)

    # 3D plot
    ax4 = fig.add_subplot(gs[1, 1], projection='3d')
    ax4.scatter(flow, sed, cost, c=colors, s=[s*1.7 for s in sizes],
                depthshade=False, edgecolors=edgecolors, linewidths=linewidths, alpha=0.95)
    ax4.set_xlabel('Flow Reduction (%)', labelpad=10, fontweight='bold')
    ax4.set_ylabel('Sediment Reduction (%)', labelpad=14, fontweight='bold')
    ax4.set_zlabel('Total Cost (Million USD/year)', labelpad=18, fontweight='bold')
    ax4.zaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax4.set_title('3D Pareto Front', fontsize=13, fontweight='bold', pad=20)
    ax4.grid(True, alpha=0.28, linestyle='--')

    plt.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.12)
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.02),
               ncol=5, frameon=True, fancybox=True, shadow=False, fontsize=9.5)
    
    fig.suptitle(f'Pareto Front - Generation {gen}', fontsize=15, fontweight='bold', y=0.97)

    path = os.path.join(output_dir, f'pareto_panel_gen_{gen}.png')
    plt.savefig(path, dpi=600, bbox_inches=None, facecolor='white', pad_inches=0.1)
    plt.close(fig)
    logging.info(f"Compact 2×2 Pareto panel saved: {path}")


def detect_and_fill_gaps(hof, pop, toolbox, input_queues, output_queue,
                         selected_hrus, swat_run_count, gap_threshold=None,
                         cluster_hru_map=None, current_num_clusters=None):
    """
    Detect gaps in the Pareto front using Spacing metric and DBSCAN clustering.
    Generate targeted filler individuals via crossover + directed mutation and inject them.
    
    This function now supports cluster-based evaluation by accepting current clustering
    information. All newly generated individuals are evaluated using the full cluster-based
    master_evaluate function.
    
    Parameters:
        hof                     : DEAP HallOfFame containing current non-dominated solutions
        pop                     : Current population
        toolbox                 : DEAP toolbox
        input_queues            : List of input queues for slave processes
        output_queue            : Shared output queue
        selected_hrus           : List of selected agricultural HRU IDs
        swat_run_count          : Mutable list with total SWAT run counter
        gap_threshold           : Spacing threshold to trigger gap filling (default from CONFIG)
        cluster_hru_map         : Dict {cluster_id: [list of HRU IDs in cluster]} (required for cluster-based eval)
        current_num_clusters    : Current number of clusters (length of individuals)
    
    Returns:
        hof, pop : Updated Hall of Fame and population with injected fillers
    """
    if gap_threshold is None:
        gap_threshold = CONFIG.get("gap_threshold", 0.015)
    
    # Safety check: clustering info is required for correct evaluation
    if cluster_hru_map is None or current_num_clusters is None:
        logging.error("detect_and_fill_gaps called without clustering information — skipping gap filling.")
        return hof, pop
    
    # Extract valid non-dominated solutions from HOF
    valid_hof = [ind for ind in hof if hasattr(ind, 'fitness') and ind.fitness.valid and len(ind.fitness.values) == 3]
    if len(valid_hof) < 4:
        logging.debug("Less than 4 valid solutions in HOF → skipping gap detection")
        return hof, pop
    
    front = np.array([ind.fitness.values for ind in valid_hof])  # [flow%, sed%, cost]
    current_spacing = spacing(front)
    logging.info(f"Gap detection → Current Spacing = {current_spacing:.5f} (threshold = {gap_threshold:.3f})")
    
    if current_spacing > gap_threshold:
        logging.info(f"GAP DETECTED! Spacing {current_spacing:.4f} > {gap_threshold:.3f} → Initiating advanced gap filling...")
        
        # Normalize front to [0,1] cube for clustering
        norm_front, _, _ = _normalize_to_maximization_cube(front)
        
        # DBSCAN clustering — increased eps for better gap sensitivity
        db = DBSCAN(eps=0.15, min_samples=2).fit(norm_front)
        labels = db.labels_
        unique_labels = set(labels) - {-1}  # Exclude noise points
        
        if len(unique_labels) < 2:
            logging.debug("Less than 2 clusters found → no significant structural gaps")
            return hof, pop
        
        # Group individuals by cluster label
        clusters = defaultdict(list)
        for label in unique_labels:
            mask = (labels == label)
            clusters[label] = [valid_hof[i] for i in range(len(valid_hof)) if mask[i]]
        
        # Compute cluster centroids
        centroids = {k: np.mean(norm_front[labels == k], axis=0) for k in unique_labels}
        
        # Identify midpoints between clusters → these are the gap locations
        gap_midpoints = []
        for i, k1 in enumerate(unique_labels):
            for k2 in list(unique_labels)[i + 1:]:
                midpoint = (centroids[k1] + centroids[k2]) / 2.0
                gap_midpoints.append(midpoint)
        
        if not gap_midpoints:
            logging.debug("No inter-cluster midpoints found → skipping")
            return hof, pop
        
        # Generate targeted filler individuals
        num_fillers = CONFIG.get("num_gap_fillers", 300)
        fillers = []
        for midpoint in gap_midpoints:
            # Find two closest clusters to the gap
            closest_clusters = sorted(unique_labels,
                                      key=lambda k: distance.euclidean(centroids[k], midpoint))[:2]
            ind1 = random.choice(clusters[closest_clusters[0]])
            ind2 = random.choice(clusters[closest_clusters[1]])
            # Crossover to create base filler
            child1, child2 = toolbox.mate(ind1, ind2)
            filler = random.choice([child1, child2])
            # Directed mutation based on gap location
            mutation_rate = int(len(filler) * 0.25)  # Mutate 25% of genes
            for i in random.sample(range(len(filler)), mutation_rate):
                if midpoint[1] > 0.5:  # High sediment reduction needed
                    filler[i] = random.choice([4, 5, 1])  # Filter Strip, Grassed Waterway, Terraces
                elif midpoint[0] < 0.3:  # Low flow reduction area
                    filler[i] = random.choice([0, 2, 3])  # Low-impact BMPs
                else:
                    filler[i] = random.choice(BMP_TYPES)
            # Ensure at least one BMP is active
            if all(x == 0 for x in filler):
                filler[random.randint(0, len(filler) - 1)] = random.choice(BMP_TYPES_NON_ZERO)
            fillers.append(creator.Individual(filler))
        
        # Limit total fillers
        fillers = random.sample(fillers, min(num_fillers, len(fillers)))
        
        # Evaluate and inject fillers into population and HOF
        added_count = 0
        for filler in fillers:
            if not filler.fitness.valid:
                # ← Critical fix: pass clustering info for correct evaluation
                fit = master_evaluate(filler, input_queues, output_queue, swat_run_count,
                                      cluster_hru_map, current_num_clusters)
                if fit is None:
                    continue
                filler.fitness.values = fit
            cloned = toolbox.clone(filler)
            hof.update([cloned])
            pop.append(cloned)
            added_count += 1
        
        logging.info(f"Advanced gap filling completed: {added_count} targeted individuals injected")
        
        # Optional: Extra filling for known weak regions (e.g., very low flow reduction)
        if np.min(front[:, 0]) > 2.0:  # Very few low-flow solutions
            extra_fillers = generate_gap_fillers(selected_hrus, toolbox, num_fillers=100, target_gap='low_flow')
            for f in extra_fillers[:50]:
                # ← Critical fix: pass clustering info here too
                fit = master_evaluate(f, input_queues, output_queue, swat_run_count,
                                      cluster_hru_map, current_num_clusters)
                if fit:
                    f.fitness.values = fit
                    hof.update([toolbox.clone(f)])
                    pop.append(toolbox.clone(f))
    else:
        logging.debug(f"No significant gap detected (Spacing = {current_spacing:.4f} ≤ {gap_threshold:.3f})")
    
    return hof, pop
def dynamic_mutation_probability(gen, ngen, initial_prob=0.4, final_prob=0.2):
    if ngen <= 1:
        return initial_prob
    
    # Linear progress from 0.0 (gen=0) to 1.0 (gen=ngen-1)
    progress = gen / (ngen - 1.0)
    
    # Linearly decrease from initial_prob to final_prob
    current_pb = initial_prob - (initial_prob - final_prob) * progress
    
    # Ensure we never go below final_prob
    return max(current_pb, final_prob)

def nsga_ii_adaptive(pop, pop_size, ngen, toolbox, output_dir, selected_hrus,
                     hru_area_dict, baseline_flow, baseline_sediment,
                     swat_run_count, input_queues, output_queue,
                     extreme_individuals, reference_front,
                     linkage_matrix, cluster_hru_map, current_num_clusters, hv_history):
    """
    Highly adaptive NSGA-II implementation with advanced features tailored for cluster-based
    BMP optimization in SWAT.

    Key enhancements:
      - Dynamic mutation probability
      - Intensified local search on elites (after generation 25)
      - Targeted gap filling
      - Adaptive sensitivity-guided hierarchical clustering refinement
      - Proper handling of cluster count increase (individual extension)
    """
    # Initialize Hall of Fame and performance tracking
    hof = tools.ParetoFront()
    best_igd = float("inf")
    best_spacing = float("inf")
    best_hv = 0.0
    no_improve_count = 0
    gap_filling_count = 0

    logging.info(f"Starting highly adaptive NSGA-II | Population: {pop_size} | Generations: {ngen}")

    for gen in range(ngen):
        current_gen = gen + 1

        # === Dynamic mutation probability: high at start → low at end ===
        mut_pb = dynamic_mutation_probability(
            gen, ngen,
            initial_prob=CONFIG["base_indpb"],
            final_prob=0.1
        )

        # === Generate offspring and evaluate using current clustering ===
        offspring = algorithms.varAnd(pop, toolbox, cxpb=CONFIG["base_cx_prob"], mutpb=mut_pb)
        offspring = [toolbox.clone(ind) for ind in offspring]

        valid_offspring = []
        for ind in offspring:
            if not ind.fitness.valid:
                fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                                      cluster_hru_map=cluster_hru_map,
                                      current_num_clusters=current_num_clusters)
                if fit is None:
                    continue
                ind.fitness.values = fit
            valid_offspring.append(ind)
        offspring = valid_offspring

        # === Ultra-advanced Local Search on elite individuals (starts after gen 25) ===
        if current_gen >= 5:  # Recommended: give early generations time to explore
            combined = offspring + pop
            fronts = tools.sortNondominated(combined, len(combined), first_front_only=False)
            elite_candidates = fronts[0]
            n_ls = min(25, len(elite_candidates))
            if n_ls > 0:
                selected = random.sample(elite_candidates, n_ls)
                for ind in selected:
                    # CORRECTED CALL: now includes cluster_hru_map and current_num_clusters
                    improved = local_search(
                        individual=list(ind),
                        cluster_hru_map=cluster_hru_map,
                        current_num_clusters=current_num_clusters,
                        hru_area_dict=hru_area_dict,
                        input_queues=input_queues,
                        output_queue=output_queue,
                        swat_run_count=swat_run_count,
                        current_gen=current_gen,
                        ngen=ngen,
                        max_iterations=40
                    )
                    ind[:] = improved  # Update the original individual

                logging.info(
                    f"Gen {current_gen}: Applied ultra-advanced local search on {n_ls} elite individuals"
                )

        # === Targeted Gap Filling ===
        if (current_gen % CONFIG["gap_filling_frequency"] == 0 and
            gap_filling_count < CONFIG["max_gap_filling_calls"]):
            hof, pop = detect_and_fill_gaps(
                hof, pop, toolbox, input_queues, output_queue,
                selected_hrus, swat_run_count,
                cluster_hru_map=cluster_hru_map,
                current_num_clusters=current_num_clusters
            )
            gap_filling_count += 1

        # === Survival selection ===
        pop = pop + offspring
        pop = [ind for ind in pop if is_valid_individual(ind)]
        if len(pop) == 0:
            logging.error("Population became empty — terminating optimization")
            break
        pop = toolbox.select(pop, pop_size)
        hof.update(pop)

        # === Compute performance metrics on current Pareto front ===
        current_fitness = [list(ind.fitness.values) for ind in hof if is_valid_individual(ind)]
        igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(current_fitness, reference_front)

        # Track hypervolume for clustering refinement decisions
        hv_history.append(hv_val)

        # === Save results and generate plots ===
        save_pareto_front(current_gen, output_dir, hof, reference_front,
                          cluster_hru_map, current_num_clusters, hru_area_dict)
        plot_pareto_panel(hof, current_gen, output_dir, hru_area_dict,
                          cluster_hru_map, current_num_clusters, extreme_individuals)
        plot_pareto_front(hof, current_gen, output_dir, hru_area_dict,
                          cluster_hru_map, current_num_clusters, extreme_individuals)

        # === Logging current status ===
        logging.info(
            f"Gen {current_gen:3d} | HOF size: {len(hof):3d} | HV: {hv_val:.5f} | "
            f"IGD: {igd_val:.5f} | Spacing: {spacing_val:.4f} | "
            f"Clusters: {current_num_clusters} | SWAT runs: {swat_run_count[0]}"
        )

        # === Adaptive Clustering Refinement (when HV stagnates) ===
        if (current_gen % CONFIG["check_clustering_frequency"] == 0 and current_gen > 10):
            new_num_clusters, new_cluster_map = update_clustering_level(
                gen=current_gen,
                hv_history=hv_history,
                linkage_matrix=linkage_matrix,
                selected_hrus=selected_hrus,
                current_num_clusters=current_num_clusters
            )
            if new_cluster_map is not None:
                old_num_clusters = current_num_clusters
                current_num_clusters = new_num_clusters
                cluster_hru_map.clear()
                cluster_hru_map.update(new_cluster_map)
                logging.info(f"CLUSTERING REFINED → {current_num_clusters} clusters at generation {current_gen}")

                # Extend all individuals to match new cluster count
                pop = [extend_individual_to_new_clusters(ind, current_num_clusters) for ind in pop]
                hof.items = [extend_individual_to_new_clusters(ind, current_num_clusters) for ind in hof.items]
                hof.update([])  # Rebuild internal structures

                # Update individual creator for future offspring
                def new_individual_creator():
                    sampler = qmc.LatinHypercube(d=current_num_clusters)
                    sample = sampler.random(n=1)[0]
                    indices = np.floor(sample * len(BMP_TYPES)).astype(int)
                    return creator.Individual([BMP_TYPES[i] for i in indices])

                toolbox.unregister("individual")
                toolbox.register("individual", new_individual_creator)

                # Re-evaluate population with new clustering
                logging.info("Re-evaluating entire population after clustering refinement...")
                for ind in pop:
                    fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                                          cluster_hru_map=cluster_hru_map,
                                          current_num_clusters=current_num_clusters)
                    if fit:
                        ind.fitness.values = fit
                hof.update(pop)

        # === Early stopping based on metric stagnation ===
        improved = (
            igd_val < best_igd - 1e-4 or
            spacing_val < best_spacing - 1e-4 or
            hv_val > best_hv + 1e-4
        )
        if improved:
            best_igd = igd_val
            best_spacing = spacing_val
            best_hv = hv_val
            no_improve_count = 0
        else:
            no_improve_count += 1

        if no_improve_count >= CONFIG["max_no_improvement"]:
            logging.info(f"Early stopping triggered at gen {current_gen}: no improvement in {CONFIG['max_no_improvement']} generations")
            break

        # === Periodic checkpointing ===
        if current_gen % 5 == 0:
            save_checkpoint(pop, hof, current_gen, swat_run_count[0], output_dir)

    logging.info("NSGA-II optimization completed successfully with all adaptive features.")
    return pop, hof, swat_run_count[0]

def local_search(individual, cluster_hru_map, current_num_clusters, hru_area_dict,
                 input_queues, output_queue, swat_run_count,
                 current_gen=None, ngen=None, max_iterations=60):
    current = creator.Individual(list(individual))
    if not current.fitness.valid:
        fit = master_evaluate(current, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        if fit is None:
            return list(individual)
        current.fitness.values = fit

    best = creator.Individual(list(current))
    best.fitness.values = tuple(current.fitness.values)
    best_fitness = np.array(current.fitness.values)

   
    cluster_ranking = []
    for cid in range(1, current_num_clusters + 1):
        area = sum(hru_area_dict.get(hru, 0.0) for hru in cluster_hru_map.get(cid, []))
        cluster_ranking.append((cid - 1, area))  # 0-based index

    top_indices = [idx for idx, _ in sorted(cluster_ranking, key=lambda x: x[1], reverse=True)[:30]]

    stagnation_counter = 0
    max_stagnation = 18

    if current_gen and ngen:
        progress = current_gen / (ngen - 1.0)
        tol_flow = 0.10 - progress * 0.05
        tol_sed = 0.30 - progress * 0.12
        tol_cost = 0.05 + progress * 0.03
    else:
        tol_flow, tol_sed, tol_cost = 0.10, 0.30, 0.05

    for _ in range(max_iterations):
        neighbor = creator.Individual(list(best))

        num_changes = random.randint(2, min(8, current_num_clusters // 3 + 1))
        for _ in range(num_changes):
            idx = random.choice(top_indices)
            weights = [0.15] * 6
            if best_fitness[1] > 80:
                weights = [0.4, 0.15, 0.2, 0.15, 0.05, 0.05]
            elif best_fitness[2] > 45e6:
                weights = [0.4, 0.2, 0.25, 0.1, 0.03, 0.02]
            neighbor[idx] = random.choices(BMP_TYPES, weights=weights)[0]

        if random.random() < 0.4 and current_num_clusters > 10:
            block_size = random.randint(5, min(15, current_num_clusters // 4))
            block = random.sample(top_indices, min(block_size, len(top_indices)))
            target = random.choice([0, 2, 3]) if random.random() < 0.6 else random.choice([1, 4, 5])
            for idx in block:
                neighbor[idx] = target

        fit = master_evaluate(neighbor, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        if fit is None:
            continue
        neighbor.fitness.values = fit
        new_fitness = np.array(fit)

        dominates = (
            new_fitness[0] >= best_fitness[0] - tol_flow and
            new_fitness[1] >= best_fitness[1] - tol_sed and
            new_fitness[2] <= best_fitness[2] * (1 + tol_cost) and
            (new_fitness[0] > best_fitness[0] + 0.05 or
             new_fitness[1] > best_fitness[1] + 0.15 or
             new_fitness[2] < best_fitness[2] * 0.97)
        )

        if dominates:
            best = creator.Individual(list(neighbor))
            best.fitness.values = tuple(new_fitness)
            best_fitness = new_fitness.copy()
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        if stagnation_counter >= max_stagnation:
            break

    return list(best)

def extend_individual_to_new_clusters(ind, new_num_clusters):
    """
    Extend an individual to the new number of clusters after refinement.
    Missing genes (new clusters) are filled with BMP = 0 (no BMP).
    Returns a new Individual with correct length and preserves fitness if exists.
    """
    if len(ind) >= new_num_clusters:
        # Already long enough – return a clone to be safe
        new_ind = creator.Individual(list(ind))
        if ind.fitness.valid:
            new_ind.fitness.values = ind.fitness.values
        return new_ind
    
    extended = list(ind)
    extended.extend([0] * (new_num_clusters - len(ind)))  # 0 = no BMP for new clusters
    new_ind = creator.Individual(extended)
    # Preserve fitness from old individual
    if ind.fitness.valid:
        new_ind.fitness.values = ind.fitness.values
    return new_ind

def generate_gap_fillers(selected_hrus, toolbox, num_fillers=None, target_gap='low_flow'):

    if num_fillers is None:
        num_fillers = CONFIG["num_gap_fillers"]

    fillers = []

    for _ in range(num_fillers):
        # Start with a fresh LHS individual as base (good diversity)
        ind = toolbox.individual()

        if target_gap == 'low_flow':
            # Goal: create solutions with very low flow reduction but reasonable sed/cost
            # Use mostly low-impact BMPs: None (0), Strip Cropping (2), Contour Farming (3)
            for i in range(len(ind)):
                if random.random() < 0.75:  # 75% chance of low-impact BMP
                    ind[i] = random.choice([0, 2, 3])
                else:
                    ind[i] = random.choice([1, 4, 5])  # occasional stronger BMP for diversity

        elif target_gap == 'mid_sed':
            # Goal: fill the gap in-between zone where sediment reduction is 10–50%
            # Use moderate-impact BMPs: Terraces (1), Filter Strip (4), Grassed Waterway (5)
            for i in range(len(ind)):
                if random.random() < 0.70:
                    ind[i] = random.choice([1, 4, 5])
                else:
                    ind[i] = random.choice([0, 2, 3])

        elif target_gap == 'low_cost':
            # Very cheap solutions (mostly no BMP)
            for i in range(len(ind)):
                if random.random() < 0.90:
                    ind[i] = 0
                else:
                    ind[i] = random.choice([2, 3])  # very cheap structural practices

        # Safety check: ensure at least one BMP is applied (avoid all-zero which is already in pop)
        if all(x == 0 for x in ind):
            random_idx = random.randint(0, len(ind)-1)
            ind[random_idx] = random.choice([2, 3, 1])  # prefer cheap but effective

        fillers.append(ind)

    logging.debug(f"Successfully generated {len(fillers)} gap-fillers for target: {target_gap}")
    return fillers

def mutBMP(individual, indpb):

    for i in range(len(individual)):
        if random.random() < indpb:
            original = individual[i]
            individual[i] = random.choice(BMP_TYPES)
            logging.debug(f"Mutated HRU {i}: {original} → {individual[i]}")

    # Ensure at least one BMP > 0
    if all(bmp == 0 for bmp in individual):
        idx = random.randint(0, len(individual) - 1)
        individual[idx] = random.choice(BMP_TYPES_NON_ZERO)
        logging.debug(f"Forced BMP > 0 at index {idx}")

    return individual,

def create_zero_cost_individual(selected_hrus):

    return creator.Individual([0] * len(selected_hrus))


def create_uniform_individual(bmp_type, selected_hrus):

    return creator.Individual([bmp_type] * len(selected_hrus))

def create_individual(selected_hrus):

    if not selected_hrus:
        return creator.Individual([])
    
    sampler = qmc.LatinHypercube(d=len(selected_hrus))
    sample = sampler.random(n=1)[0]  # One LHS sample
    indices = np.floor(sample * len(BMP_TYPES)).astype(int)  # 0..5 → 6 options
    individual = [BMP_TYPES[i] for i in indices]
    return creator.Individual(individual)

def create_strategic_individuals(current_num_clusters):
    """
    Create strategic individuals based on number of clusters (not HRUs).
    """
    individuals = []

    # 1. Zero-cost baseline: No BMP in any cluster
    zero_ind = creator.Individual([0] * current_num_clusters)
    zero_ind.label = "Zero_Cost_Baseline"
    individuals.append(zero_ind)

    # 2. Uniform BMPs: Same BMP in all clusters
    for bmp in BMP_TYPES_NON_ZERO:
        ind = creator.Individual([bmp] * current_num_clusters)
        ind.label = f"Uniform_{BMP_NAMES[bmp]}"
        individuals.append(ind)

    # 3. Maximum cost: Filter Strip in all clusters (can force width later if needed)
    max_cost_ind = creator.Individual([4] * current_num_clusters)
    max_cost_ind.label = "MaxCost_FilterStrip"
   
    # max_cost_ind.force_filter_width = 15.0
    individuals.append(max_cost_ind)

    return individuals

# Updated main optimization function to call the aggregation at the end (now passing selected_hrus for reference in logging)
def run_nsga2_swat_optimization(base_dir):
    """
    Main driver function for the full adaptive sensitivity-guided cluster-based NSGA-II optimization
    of BMP placement in a SWAT watershed model.
    
    The workflow includes:
      - Loading HRU data and filtering agricultural HRUs
      - Creating a backup of the original TxtInOut directory
      - Running the baseline (no-BMP) simulation
      - Preparing parallel slave directories and starting slave processes
      - Computing HRU sensitivity (Critical Source Areas identification)
      - Building a sensitivity-guided hierarchical clustering tree
      - Initializing coarse clustering (min_clusters = 10)
      - Setting up DEAP with cluster-based individuals
      - Evaluating strategic individuals and building the initial population
      - Generating a reference front for metric calculations
      - Running the adaptive NSGA-II (with local search, gap filling, dynamic mutation,
        and clustering refinement based on HV stagnation)
      - Aggregating the final Pareto front
      - Graceful shutdown of slave processes
      - Merging evaluation caches
      - Final reporting
    
    Parameters:
        base_dir (str): Root directory containing the SWAT project
    
    Returns:
        final_pop       : Final population
        final_hof       : Final Hall of Fame (Pareto front)
        total_runs      : Total number of SWAT model evaluations
        selected_hrus   : List of selected agricultural HRU IDs
    """
    import time
    optimization_start_time = time.time()
    logging.info("=== Starting Adaptive Sensitivity-Guided Cluster-Based NSGA-II Optimization ===")

    # ===================================================================
    # 1. Paths and HRU data loading
    # ===================================================================
    main_txt_inout_dir = os.path.join(base_dir, "miandoab-dasht-swat/Scenarios/Default/TxtInOut")
    excel_file = os.path.join(base_dir, "miandoab-dasht-swat/Scenarios/Default/HRU-area.xlsx")

    if not os.path.exists(excel_file):
        raise FileNotFoundError(f"HRU Excel file not found: {excel_file}")
    if not os.path.exists(main_txt_inout_dir):
        raise FileNotFoundError(f"TxtInOut directory not found: {main_txt_inout_dir}")

    hru_data = load_hru_area_data(excel_file)
    selected_hrus, _, hru_area_dict, hru_sub_dict = get_hrus_for_subbasins(
        SUB_BASINS_FOR_BMP, main_txt_inout_dir, hru_data
    )

    if not selected_hrus:
        raise RuntimeError("No valid agricultural HRUs found for BMP optimization!")

    hru_area_dict = {int(k): float(v) for k, v in hru_area_dict.items()}
    hru_sub_dict = {int(k): int(v) for k, v in hru_sub_dict.items()}

    logging.info(f"Selected {len(selected_hrus)} agricultural HRUs for BMP optimization")

    # ===================================================================
    # 2. Backup original TxtInOut and run baseline simulation
    # ===================================================================
    backup_path = os.path.join(base_dir, "backup_TxtInOut")
    if not os.path.exists(backup_path):
        shutil.copytree(main_txt_inout_dir, backup_path, dirs_exist_ok=True)
        logging.info("Backup of original TxtInOut created")

    swat_run_count = [0]  # Mutable counter for total SWAT runs

    # Run baseline (no BMP)
    if not run_swat_model(main_txt_inout_dir, run_number=swat_run_count[0] + 1):
        raise RuntimeError("Baseline SWAT simulation failed!")

    baseline_flow, baseline_sediment = calculate_mean_flow_and_sediment(
        os.path.join(main_txt_inout_dir, "output.rch"),
        SUB_BASINS_FOR_EVALUATION
    )
    if baseline_flow <= 0 or baseline_sediment <= 0:
        raise ValueError("Invalid baseline values: check output.rch or sub-basins")
    
    logging.info(f"Baseline: Flow = {baseline_flow:.4f} m³/s/km², "
                 f"Sediment = {baseline_sediment:.4f} t/month/km²")

    # ===================================================================
    # 3. Prepare slave directories and start parallel processes
    # ===================================================================
    prepare_slave_directories(base_dir, num_slaves, main_txt_inout_dir)
    
    input_queues = [Queue() for _ in range(num_slaves)]
    output_queue = Queue()

    slaves = []
    for i in range(num_slaves):
        cache_file = os.path.join(base_dir, f"cache/slave{i:02d}_combined.db")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        
        p = Process(
            target=slave_process,
            args=(i, input_queues[i], output_queue, baseline_flow, baseline_sediment,
                  selected_hrus, cache_file, hru_sub_dict, backup_path, hru_area_dict),
            daemon=True
        )
        p.start()
        slaves.append(p)

    # ===================================================================
    # 4. Build hierarchical clustering tree (sensitivity-guided)
    # ===================================================================
    # Sensitivity will be computed using the initial clustering
    linkage_matrix = perform_hierarchical_clustering(
        selected_hrus, hru_sub_dict, hru_area_dict,
        {hru: 0.0 for hru in selected_hrus},  # temporary zero sensitivity
        {hru: 0.0 for hru in selected_hrus}
    )

    # ===================================================================
    # 5. Initialize coarse clustering
    # ===================================================================
    from scipy.cluster.hierarchy import fcluster
    current_num_clusters = CONFIG["min_clusters"]
    cluster_labels = fcluster(linkage_matrix, t=current_num_clusters, criterion='maxclust')
    cluster_hru_map = defaultdict(list)
    for i, hru in enumerate(selected_hrus):
        cluster_hru_map[cluster_labels[i]].append(hru)

    logging.info(f"Initial coarse clustering: {current_num_clusters} clusters")

    # ===================================================================
    # 6. Compute HRU sensitivity using the current clustering (critical fix)
    # ===================================================================
    sensitivity_sed, sensitivity_flow = compute_hru_sensitivity(
        selected_hrus, input_queues, output_queue, swat_run_count,
        baseline_flow, baseline_sediment,
        cluster_hru_map, current_num_clusters  # ← Passed correctly now
    )

    # ===================================================================
    # 7. Re-build hierarchical clustering with real sensitivity values
    # ===================================================================
    linkage_matrix = perform_hierarchical_clustering(
        selected_hrus, hru_sub_dict, hru_area_dict, sensitivity_sed, sensitivity_flow
    )

    # ===================================================================
    # 8. DEAP setup (cluster-based individuals)
    # ===================================================================
    creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, -1.0))
    creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    def create_individual():
        sampler = qmc.LatinHypercube(d=current_num_clusters)
        sample = sampler.random(n=1)[0]
        indices = np.floor(sample * len(BMP_TYPES)).astype(int)
        return creator.Individual([BMP_TYPES[i] for i in indices])

    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", mutBMP, indpb=CONFIG["base_indpb"])
    toolbox.register("select", tools.selNSGA2)

    # ===================================================================
    # 9. Strategic individuals + initial population
    # ===================================================================
    extreme_individuals = create_strategic_individuals(current_num_clusters)
    for ind in extreme_individuals:
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        if fit:
            ind.fitness.values = fit

    pop = extreme_individuals[:]
    remaining = max(0, CONFIG["pop_size"] - len(pop))
    for _ in range(remaining):
        ind = toolbox.individual()
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        if fit:
            ind.fitness.values = fit
            pop.append(ind)

    logging.info(f"Initial population ready: {len(pop)} individuals")

    # ===================================================================
    # 10. Reference front
    # ===================================================================
    reference_samples = []
    for _ in range(50):
        ind = toolbox.individual()
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count,
                              cluster_hru_map, current_num_clusters)
        if fit:
            reference_samples.append(list(fit))

    reference_front = nd_filter(reference_samples) if reference_samples else []
    logging.info(f"Reference front generated: {len(reference_front)} points")

    # ===================================================================
    # 11. Output directory
    # ===================================================================
    output_dir = os.path.join(base_dir, "output_combined_bmps")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(base_dir, "cache"), exist_ok=True)

    # ===================================================================
    # 12. Run the adaptive NSGA-II
    # ===================================================================
    hv_history = []
    final_pop, final_hof, total_runs = nsga_ii_adaptive(
        pop=pop,
        pop_size=CONFIG["pop_size"],
        ngen=CONFIG["ngen"],
        toolbox=toolbox,
        output_dir=output_dir,
        selected_hrus=selected_hrus,
        hru_area_dict=hru_area_dict,
        baseline_flow=baseline_flow,
        baseline_sediment=baseline_sediment,
        swat_run_count=swat_run_count,
        input_queues=input_queues,
        output_queue=output_queue,
        extreme_individuals=extreme_individuals,
        reference_front=reference_front,
        linkage_matrix=linkage_matrix,
        cluster_hru_map=cluster_hru_map,
        current_num_clusters=current_num_clusters,
        hv_history=hv_history
    )

    # ===================================================================
    # 13. Final aggregation and cleanup
    # ===================================================================
    aggregate_final_pareto(output_dir, reference_front, selected_hrus)

    # Graceful shutdown of slaves
    for q in input_queues:
        q.put(None)  # Poison pill
    for p in slaves:
        p.join(timeout=30)
        if p.is_alive():
            logging.warning(f"Slave process {p.pid} did not terminate gracefully – terminating...")
            p.terminate()

    merge_caches(output_dir)

    # ===================================================================
    # 14. Final report
    # ===================================================================
    total_time = time.time() - optimization_start_time
    logging.info("=== OPTIMIZATION COMPLETED SUCCESSFULLY ===")
    logging.info(f"Total SWAT runs: {total_runs}")
    logging.info(f"Final Pareto front size: {len(final_hof)} solutions")
    logging.info(f"Total runtime: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")

    return final_pop, final_hof, total_runs, selected_hrus
def aggregate_final_pareto(output_dir, reference_front, selected_hrus):
    """
    Aggregate all generational Pareto fronts into a single final non-dominated front.
    
    Key improvements:
    - Correctly handles objective directions: maximize Flow, maximize Sediment, minimize Cost
    - Uses original (unscaled) sediment values for non-dominated sorting and metrics
    - Adds scaled sediment column (%/10) only for consistent visualisation
    - Plots use scaled sediment exactly like generational plots
    """
    # Find and load all generational Pareto CSV files
    csv_files = sorted(glob.glob(os.path.join(output_dir, 'pareto_gen_*.csv')))
    all_data = pd.DataFrame()
    
    for csv_path in csv_files:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            all_data = pd.concat([all_data, df], ignore_index=True)

    if all_data.empty:
        logging.warning("No solutions found for final Pareto aggregation.")
        return

    # Ensure scaled sediment column exists for plotting (matches generational plots)
    if 'Sediment_Reduction (%/10)' not in all_data.columns:
        all_data['Sediment_Reduction (%/10)'] = all_data['Sediment_Reduction (%)'] / 10.0

    # Extract original objective values for correct non-dominated sorting
    objectives = all_data[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost (M$/yr)']].values.astype(float)

    # Transform objectives to minimization space for standard domination check
    temp = objectives.copy()
    temp[:, 0] = -temp[:, 0]   # Maximize Flow → minimize -Flow
    temp[:, 1] = -temp[:, 1]   # Maximize Sediment → minimize -Sediment
    # Cost remains unchanged → already minimization goal

    # Manual non-dominated sorting (efficient vectorized check)
    is_dominated = np.zeros(len(objectives), dtype=bool)
    for i in range(len(objectives)):
        # Does any other point dominate point i?
        dominates_i = np.all(temp <= temp[i], axis=1) & np.any(temp < temp[i], axis=1)
        dominates_i[i] = False  # A point cannot dominate itself
        if np.any(dominates_i):
            is_dominated[i] = True

    # Keep only non-dominated solutions
    nd_mask = ~is_dominated
    final_df = all_data[nd_mask].copy().reset_index(drop=True)

    # Add total cost in dollars for readability
    final_df['Total_Cost ($)'] = final_df['Total_Cost (M$/yr)'] * 1_000_000

    # Reorder columns for clean output
    desired_columns = [
        'Solution',
        'Flow_Reduction (%)',
        'Sediment_Reduction (%)',                    # Original real value
        'Sediment_Reduction (%/10)',                 # Scaled for consistent plots
        'Total_Cost (M$/yr)',
        'Total_Cost ($)',
        'Dominant_BMP',
        'Active_HRUs',
        'Num_Selected_HRUs',
        'Selected_BMPs',
        'PBI',
        'IGD',
        'IGD+',
        'Spacing',
        'Spread',
        'Hypervolume',
        'Label'
    ]
    final_df = final_df[[c for c in desired_columns if c in final_df.columns]]

    # Compute performance metrics using original (unscaled) objectives
    final_objectives = final_df[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost (M$/yr)']].values
    igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(final_objectives.tolist(), reference_front)

    # Save final aggregated Pareto front
    final_path = os.path.join(output_dir, 'final_pareto_aggregated.csv')
    final_df.to_csv(final_path, index=False)
    logging.info(f"Final aggregated Pareto front saved: {final_path} | Size: {len(final_df)} solutions")
    logging.info(f"Final Metrics → IGD: {igd_val:.5f} | IGD+: {igd_plus_val:.5f} | Spacing: {spacing_val:.5f} | "
                 f"Spread: {spread_val:.5f} | HV: {hv_val:.5f}")

    # Generate final plots using SCALED sediment for visual consistency
    try:
        x = final_df['Flow_Reduction (%)'].values
        y = final_df['Sediment_Reduction (%/10)'].values  # Scaled for better axis balance
        z = final_df['Total_Cost (M$/yr)'].values

        # 3D Pareto Front
        fig3d = plt.figure(figsize=(14, 10))
        ax3d = fig3d.add_subplot(111, projection='3d')
        scatter3d = ax3d.scatter(x, y, z, c=z, cmap='viridis_r', s=80, alpha=0.9, edgecolors='k', linewidth=0.5)
        ax3d.set_xlabel('Flow Reduction (%)', fontsize=13, labelpad=12)
        ax3d.set_ylabel('Sediment Reduction (%/10)', fontsize=13, labelpad=12)
        ax3d.set_zlabel('Total Cost (M$/yr)', fontsize=13, labelpad=12)
        ax3d.set_title('Final Aggregated Pareto Front (3D View)', fontsize=16, pad=30)
        cbar3d = fig3d.colorbar(scatter3d, shrink=0.6, pad=0.1)
        cbar3d.set_label('Cost (M$/yr)', fontsize=12)
        ax3d.view_init(elev=25, azim=45)
        plt.savefig(os.path.join(output_dir, 'final_pareto_3d.png'), dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig3d)

        # 2D Projections
        fig2d, axs = plt.subplots(1, 3, figsize=(20, 6))
        axs[0].scatter(z, x, c=z, cmap='viridis_r', s=60, alpha=0.8, edgecolors='k', linewidth=0.4)
        axs[0].set_xlabel('Total Cost (M$/yr)'); axs[0].set_ylabel('Flow Reduction (%)'); axs[0].set_title('Cost vs Flow')
        
        sc = axs[1].scatter(z, y, c=z, cmap='viridis_r', s=60, alpha=0.8, edgecolors='k', linewidth=0.4)
        axs[1].set_xlabel('Total Cost (M$/yr)'); axs[1].set_ylabel('Sediment Reduction (%/10)'); axs[1].set_title('Cost vs Sediment')
        fig2d.colorbar(sc, ax=axs[1], shrink=0.8, label='Cost (M$/yr)')
        
        axs[2].scatter(x, y, c=z, cmap='viridis_r', s=60, alpha=0.8, edgecolors='k', linewidth=0.4)
        axs[2].set_xlabel('Flow Reduction (%)'); axs[2].set_ylabel('Sediment Reduction (%/10)'); axs[2].set_title('Flow vs Sediment')
        
        plt.suptitle('Final Aggregated Pareto Front — 2D Projections', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(output_dir, 'final_pareto_2d_projections.png'), dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig2d)

        logging.info("Final Pareto plots saved successfully.")
    except Exception as e:
        logging.warning(f"Failed to generate final plots: {e}")
        
def merge_caches(output_dir):
    """
    Merge all individual SQLite cache files created by slave processes into a single master cache.
    
    This consolidates all evaluated individuals from parallel SWAT runs into one database
    for easier post-analysis, resuming optimisation, or avoiding redundant simulations.
    
    Parameters:
        output_dir (str): Path to the main optimisation output directory
                         (e.g., .../output_combined_bmps)
    """
    import sqlite3
    import pandas as pd
    import glob
    import os
    import logging

    # Determine the base directory (one level above output_dir) where the 'cache' folder is located
    base_dir = os.path.abspath(os.path.join(output_dir, ".."))
    cache_dir = os.path.join(base_dir, "cache")
    
    # Check if the cache directory exists
    if not os.path.exists(cache_dir):
        logging.warning(f"Cache directory not found: {cache_dir} → No caches to merge.")
        return

    # Find all slave cache files (pattern: slaveXX_combined.db)
    cache_pattern = os.path.join(cache_dir, "slave*_combined.db")
    cache_files = glob.glob(cache_pattern)
    
    if not cache_files:
        logging.warning("No slave cache files found → Skipping cache merge.")
        return

    # Define path for the final master cache file inside the output directory
    master_cache_path = os.path.join(output_dir, "master_evaluation_cache.db")
    
    # Connect to (or create) the master cache database
    master_conn = sqlite3.connect(master_cache_path)
    master_cursor = master_conn.cursor()
    
    # Create the evaluations table if it doesn't exist (same schema as slave caches)
    master_cursor.execute('''
        CREATE TABLE IF NOT EXISTS evaluations (
            individual TEXT PRIMARY KEY,
            flow_reduction REAL,
            sediment_reduction REAL,
            total_cost REAL
        )
    ''')
    master_conn.commit()

    merged_count = 0
    # Iterate over each slave cache file
    for cache_file in cache_files:
        try:
            # Open slave cache in read-only mode to avoid locking issues
            slave_conn = sqlite3.connect(f"file:{cache_file}?mode=ro", uri=True)
            # Read all records into a pandas DataFrame
            df = pd.read_sql_query("SELECT * FROM evaluations", slave_conn)
            slave_conn.close()
            
            if not df.empty:
                # Append records to master cache (SQLite will REPLACE duplicates due to PRIMARY KEY)
                df.to_sql('evaluations', master_conn, if_exists='append', index=False)
                merged_count += len(df)
                logging.info(f"Merged {len(df)} entries from {os.path.basename(cache_file)}")
        except Exception as e:
            logging.error(f"Failed to read/merge cache file {cache_file}: {e}")

    # Remove potential duplicates (keep the first occurrence for each individual)
    # This is a safety step even though PRIMARY KEY should prevent duplicates
    master_cursor.execute('''
        DELETE FROM evaluations 
        WHERE rowid NOT IN (
            SELECT MIN(rowid) 
            FROM evaluations 
            GROUP BY individual
        )
    ''')
    master_conn.commit()

    # Get final count of unique individuals
    final_count = pd.read_sql_query(
        "SELECT COUNT(*) FROM evaluations", 
        master_conn
    ).iloc[0, 0]

    master_conn.close()
    
    logging.info("Cache merging completed successfully!")
    logging.info(f"Master cache saved at: {master_cache_path}")
    logging.info(f"Total entries before deduplication: {merged_count}")
    logging.info(f"Unique evaluated individuals in master cache: {final_count}")
        
import sys
if __name__ == "__main__":
    base_dir = os.getcwd()
    main_txt_inout_dir = os.path.join(base_dir, 'miandoab-dasht-swat/Scenarios/Default/TxtInOut')
    try:
        pop, hof, swat_run_count, selected_hrus = run_nsga2_swat_optimization(base_dir)
    except Exception as e:
        logging.error(f"Optimization failed: {e}")
        sys.exit(1)
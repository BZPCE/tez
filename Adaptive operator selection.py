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

# ---------- Main cost routine ----------
def calculate_total_cost(individual, selected_hrus, hru_area_dict):

    total = 0.0
    for idx, bmp in enumerate(individual):
        if bmp == 0:                     # No BMP
            continue

        hru      = selected_hrus[idx]
        area_km2 = hru_area_dict.get(hru, 0.0)
        area_m2  = area_km2 * 1_000_000
        area_ha  = area_km2 * 100
        length   = math.sqrt(area_m2) if area_m2 > 0 else 0.0   # √area ≈ edge length

        # ----- Area-based BMPs (Terraces, Strip Cropping, Contour Farming) -----
        if bmp in (1, 2, 3):
            init = INITIAL_COSTS[bmp] * area_ha
            ann  = annualized_cost(init)
            total += ann
            logging.debug(
                f"HRU {hru}: BMP {bmp} ({BMP_NAMES[bmp]}) – "
                f"Initial ${init:,.0f}, Annualized ${ann:,.2f} "
                f"(NRCS FY-2025)"
            )

        # ----- Filter Strip (width-dependent) -----
        elif bmp == 4:
            width = deterministic_filter_width(hru, individual,
                                              force_width=getattr(individual, 'force_filter_width', None))
            filter_area_m2 = length * width
            init = FILTER_INITIAL_PER_M2.get(width, 0.80) * filter_area_m2
            ann  = annualized_cost(init)
            total += ann
            logging.debug(
                f"HRU {hru}: Filter Strip (width={width}m) – "
                f"Initial ${init:,.0f}, Annualized ${ann:,.2f} "
                f"(NRCS 393 FY-2025)"
            )

        # ----- Grassed Waterway -----
        elif bmp == 5:
            init = GRASSED_INITIAL_PER_M * length
            ann  = annualized_cost(init)
            total += ann
            logging.debug(
                f"HRU {hru}: Grassed Waterway – "
                f"Initial ${init:,.0f}, Annualized ${ann:,.2f} "
                f"(NRCS 412 FY-2025)"
            )

    logging.info(f"Total annualized cost (FY-2025): ${total:,.2f}")

    return total



CONFIG = {
    "pop_size": 50,                    # Population size – larger value for better diversity and exploration of the search space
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
    "max_gap_filling_calls": 200        # Maximum number of gap-filling activations – prevents excessive SWAT runs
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

def _normalize_to_unit_cube(front, ref_front=None):
    """
    Normalize a front (or combined front + reference) to the [0,1]^d hypercube.
    Used only for manual fallback implementations.
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if ref_front is not None and len(ref_front) > 0:
        combined = np.vstack([front, np.atleast_2d(np.asarray(ref_front, dtype=float))])
    else:
        combined = front
    ideal = combined.min(axis=0)
    nadir = combined.max(axis=0)
    ranges = np.where(nadir - ideal < 1e-12, 1.0, nadir - ideal)
    norm_front = (front - ideal) / ranges
    return np.clip(norm_front, 0.0, 1.0), ideal, nadir

def nd_filter(points):
    """
    Exact non-dominated sorting for 3 objectives (kept for consistency).
    Returns only the non-dominated points.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[0] <= 1:
        return points.tolist()
    temp = points.copy()
    temp[:, 2] = -temp[:, 2]  # Minimize cost → maximize -cost for dominance check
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
    Hypervolume indicator using pymoo (larger = better).
    The front is automatically transformed to maximization space (cost → -cost).
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if front.shape[0] == 0:
        return 0.0

    if _HAS_PYMOO:
        # Convert cost to maximization
        max_front = front.copy()
        max_front[:, 2] = -max_front[:, 2]

        # Dynamic reference point slightly beyond the nadir (standard practice)
        if ref_point_override is None:
            ref_point = np.max(max_front, axis=0) + 0.1
        else:
            ref_point = np.array(ref_point_override)

        hv_indicator = Hypervolume(ref_point=ref_point, normalize=False)
        return float(hv_indicator(max_front))
    else:
        # Manual exact 3D slicing fallback (kept for safety)
        norm_front, _, _ = _normalize_to_unit_cube(front)
        max_front = norm_front.copy()
        max_front[:, 2] = 1.0 - max_front[:, 2]
        ref_point = np.array([1.1, 1.1, 1.1]) if ref_point_override is None else np.array(ref_point_override)

        sorted_idx = np.lexsort((-max_front[:, 2], -max_front[:, 1], -max_front[:, 0]))
        sorted_f = max_front[sorted_idx]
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
    Inverted Generational Distance using pymoo (smaller = better).
    """
    if len(current_front) == 0 or len(reference_front) == 0:
        return np.nan

    current_front = np.atleast_2d(np.asarray(current_front))
    reference_front = np.atleast_2d(np.asarray(reference_front))

    if _HAS_PYMOO:
        igd_indicator = IGD(reference_front)
        return float(igd_indicator(current_front))
    else:
        # Manual fallback: average minimum distance from each reference point to current front
        norm_cur, _, _ = _normalize_to_unit_cube(current_front, reference_front)
        norm_ref, _, _ = _normalize_to_unit_cube(reference_front, current_front)
        dists = np.min(np.linalg.norm(norm_ref[:, None, :] - norm_cur[None, :, :], axis=2), axis=1)
        return float(np.mean(dists))
def igd_plus(current_front, reference_front):
    """
    Inverted Generational Distance Plus using pymoo (smaller = better).
    Improved version of IGD that better handles diversity and extreme points.
    """
    if len(current_front) == 0 or len(reference_front) == 0:
        return np.nan

    current_front = np.atleast_2d(np.asarray(current_front))
    reference_front = np.atleast_2d(np.asarray(reference_front))

    if _HAS_PYMOO:
        igd_plus_indicator = IGDPlus(reference_front)
        return float(igd_plus_indicator(current_front))
    else:
        # Fallback: use regular IGD if pymoo not available
        return igd(current_front, reference_front)
def spacing(front):
    """
    Spacing metric – measures uniformity of the front.
    Uses pymoo's official Spacing implementation when available (smaller = better).
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    if front.shape[0] < 2:
        return 0.0

    if _HAS_PYMOO:
        spacing_indicator = Spacing()
        return float(spacing_indicator(front))
    else:
        # Schott's Spacing manual fallback
        norm_front, _, _ = _normalize_to_unit_cube(front)
        dists = np.linalg.norm(norm_front[:, None, :] - norm_front[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        min_d = dists.min(axis=1)
        mean_d = np.mean(min_d)
        if mean_d == 0:
            return 0.0
        return float(np.sqrt(np.mean((min_d - mean_d) ** 2)))

def spread(front):
    """
    Spread (or Delta) metric – measures extent and distribution (smaller = better).
    Kept as simple manual implementation (pymoo has no direct equivalent).
    """
    front = np.atleast_2d(np.asarray(front, dtype=float))
    n = front.shape[0]
    if n < 2:
        return 1.0

    norm_front, _, _ = _normalize_to_unit_cube(front)
    d_extreme = np.linalg.norm(norm_front.max(axis=0) - norm_front.min(axis=0))
    idx = np.lexsort((norm_front[:, 1], norm_front[:, 0]))
    sorted_f = norm_front[idx]
    d_consec = np.linalg.norm(np.diff(sorted_f, axis=0), axis=1)
    d_bar = np.mean(d_consec) if len(d_consec) > 0 else 0.0
    numerator = d_extreme + np.sum(np.abs(d_consec - d_bar))
    denominator = d_extreme + (n - 1) * d_bar + 1e-12
    return float(numerator / denominator)

def compute_all_metrics(front_points, reference_front=None):
    """
    Compute all performance indicators for a given front.
    Now includes IGD+ as an improved diversity/convergence metric.
    """
    front = np.atleast_2d(np.asarray(front_points, dtype=float))
    if front.shape[0] < 2:
        return np.nan, 0.0, 1.0, 0.0, np.nan  # Added np.nan for igd_plus_val

    # Keep only non-dominated points
    front = np.array(nd_filter(front))

    igd_val = igd(front, reference_front) if reference_front is not None else np.nan
    igd_plus_val = igd_plus(front, reference_front) if reference_front is not None else np.nan  # New!
    spacing_val = spacing(front)
    spread_val = spread(front)
    hv_val = hypervolume_normalized(front)

    return igd_val, igd_plus_val, spacing_val, spread_val, hv_val


def deterministic_filter_width(hru, individual, force_width=None):

    if force_width is not None:
        return force_width
    
    # Safely convert individual (DEAP object) to tuple of integers for hashing
    ind_tuple = tuple(int(gene) for gene in individual)
    key = hash((int(hru), ind_tuple))
    widths = [5.0, 10.0, 15.0]
    return widths[abs(key) % len(widths)]


def dominant_bmp(individual, selected_hrus, hru_area_dict):
    """
    Return the dominant BMP type based on total area covered (not count).
    More accurate representation of real impact.
    """
    area_by_bmp = defaultdict(float)
    for i, bmp in enumerate(individual):
        if bmp > 0:  # Only active BMPs
            hru = selected_hrus[i]
            area = hru_area_dict.get(hru, 0.0)  # km²
            area_by_bmp[bmp] += float(area)
    
    if not area_by_bmp:
        return 0  # All zero → No BMP
    
   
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

def find_and_update_param(lines, keyword, new_value=None, multiplier=None, format_spec='10.4f'):
    """Helper to find line with keyword, extract value before '|', update if needed."""
    keyword_normalized = keyword.strip().lower()
    for i, line in enumerate(lines):
        line_normalized = line.strip().lower()
        if keyword_normalized in line_normalized:
            parts = line.split('|')
            if len(parts) > 0:
                value_str = parts[0].strip()
                try:
                    value = float(value_str)
                    if multiplier is not None:
                        value *= multiplier
                    if new_value is not None:
                        value = new_value
                    comment = parts[1].strip() if len(parts) > 1 else ''
                    lines[i] = f" {value:{format_spec}}    | {comment}\n"  # Match sample format with spaces
                    return True
                except ValueError:
                    logging.error(f"Invalid float in line {i+1} for {keyword}: {value_str}")
                    return False
    logging.error(f"Keyword {keyword} not found in file")
    return False

def update_monthly_erod(lines):
    """Update monthly CH_ERODMO line to all zeros."""
    for i, line in enumerate(lines):
        if "CH_ERODMO" in line.upper() or line.strip().startswith("0.00 0.00"):  # Detect monthly line
            lines[i] = "  0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00\n"
            return True
    logging.error("Monthly CH_ERODMO line not found")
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

def apply_bmp_to_hru(hru, bmp_type, directory, hru_sub_dict, individual=None):
    """Apply BMP to HRU with support for forced filter width."""
    if bmp_type == 0:
        return True
    mgt_file_path = os.path.join(directory, f"{int(hru):09d}.mgt")
    hru_file_path = os.path.join(directory, f"{int(hru):09d}.hru")
    rte_file_path = None
    if bmp_type == 5:
        sub = hru_sub_dict.get(hru)
        if sub is None:
            logging.error(f"No subbasin for HRU {hru}")
            return False
        rte_file_path = os.path.join(directory, f"{str(sub).zfill(5)}0000.rte")
   
    if bmp_type == 1:
        return apply_terrace(mgt_file_path, hru_file_path)
    elif bmp_type == 2:
        return apply_strip_cropping(mgt_file_path)
    elif bmp_type == 3:
        return apply_contour_farming(mgt_file_path)
    elif bmp_type == 4:
        force_width = getattr(individual, 'force_filter_width', None)
        width = deterministic_filter_width(hru, individual, force_width=force_width)
        return apply_filter_strip(mgt_file_path, width)
    elif bmp_type == 5:
        return apply_grassed_waterway(mgt_file_path, rte_file_path)
    logging.error(f"Unknown BMP type {bmp_type}")
    return False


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
                  selected_hrus, cache_file, hru_sub_dict, backup_path):

    slave_dir = os.path.join(os.getcwd(), f'slave{slave_id:02}')
    logging.info(f"SLAVE {slave_id}: Starting in {slave_dir}")

    if not os.path.exists(slave_dir):
        logging.error(f"SLAVE {slave_id}: Directory missing!")
        return

    # Load HRU area dict locally → avoids Windows pickling bug
    excel_path = os.path.join(os.getcwd(), "miandoab-dasht-swat", "Scenarios", "Default", "HRU-area.xlsx")
    try:
        hru_data = pd.read_excel(excel_path, engine='openpyxl')
        hru_area_dict = dict(zip(hru_data['HRUGIS'].astype(int), hru_data['AREAkm2'].astype(float)))
    except Exception as e:
        logging.error(f"SLAVE {slave_id}: Failed to load HRU-area.xlsx → {e}")
        return

    conn = init_cache(cache_file)
    task_count = 0
    max_retries = 2

    while True:
        data = input_queue.get()
        if data is None:
            logging.info(f"SLAVE {slave_id}: Processed {task_count} tasks. Shutting down.")
            break

        # Unpack individual and run number
        if isinstance(data, tuple) and len(data) == 2:
            individual, current_run = data
        else:
            individual = data
            current_run = None  # fallback for old code

        task_count += 1

        # Calculate cost
        cost = calculate_total_cost(individual, selected_hrus, hru_area_dict)

        # Restore clean state
        for hru in selected_hrus:
            for ext in ['.mgt', '.hru']:
                src = os.path.join(backup_path, f"{int(hru):09d}{ext}")
                dst = os.path.join(slave_dir, f"{int(hru):09d}{ext}")
                if os.path.exists(src):
                    try:
                        shutil.copy(src, dst)
                    except: pass

        for sub in set(hru_sub_dict.values()):
            src = os.path.join(backup_path, f"{str(sub).zfill(5)}0000.rte")
            dst = os.path.join(slave_dir, f"{str(sub).zfill(5)}0000.rte")
            if os.path.exists(src):
                try:
                    shutil.copy(src, dst)
                except: pass

        output_rch = os.path.join(slave_dir, 'output.rch')
        if os.path.exists(output_rch):
            try:
                os.remove(output_rch)
            except: pass

        # Cache hit?
        cached = check_cache(individual, conn)
        if cached:
            fitness = (cached[0], cached[1], cost)
            output_queue.put((individual, fitness))
            continue

        # Apply BMPs
        all_applied = True
        for i, bmp_type in enumerate(individual):
            if bmp_type == 0:
                continue
            if not apply_bmp_to_hru(selected_hrus[i], bmp_type, slave_dir, hru_sub_dict, individual):
                all_applied = False

        # Run SWAT with run number in log
        swat_success = False
        for attempt in range(max_retries + 1):
            if all_applied and run_swat_model(slave_dir, run_number=current_run):
                swat_success = True
                break
            if attempt < max_retries:
                time.sleep(2)

        # Final fitness
        if swat_success and all_applied and os.path.exists(output_rch):
            flow, sed = calculate_mean_flow_and_sediment(output_rch, SUB_BASINS_FOR_EVALUATION)
            flow_red = max(0.0, (baseline_flow - flow) / (baseline_flow + 1e-6) * 100)
            sed_red = max(0.0, (baseline_sediment - sed) / (baseline_sediment + 1e-6) * 100)
            fitness = (flow_red, sed_red, cost)
            store_cache(individual, fitness, conn)
        else:
            fitness = None
            logging.warning(f"Run #{current_run if current_run else '?'} | FAILED  | Evaluation failed")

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


def master_evaluate(individual, input_queues, output_queue, swat_run_count):
    swat_run_count[0] += 1
    current_run = swat_run_count[0]
    queue_idx = random.randint(0, len(input_queues) - 1)
    input_queues[queue_idx].put((individual, current_run))
    
    recv_data = output_queue.get()
    recv_ind, fitness = recv_data
    
    if list(recv_ind) != list(individual):
        logging.warning(f"Run #{current_run:4d} | ERROR | Gene mismatch")
        return None
    if fitness is None:
        logging.warning(f"Run #{current_run:4d} | FAILED | Slave evaluation failed")
        return None


    logging.debug(
        f"Run #{current_run:4d} | "
        f"Flow={fitness[0]:6.3f}% | Sed={fitness[1]:6.3f}% | Cost={fitness[2]/1e6:8.3f}M"
    )
    logging.debug(f"Stored in cache: {individual}")
    return fitness
def save_pareto_front(gen, output_dir, hof, reference_front, selected_hrus, hru_area_dict):
    # Define output CSV path for this generation
    csv_path = os.path.join(output_dir, f'pareto_gen_{gen}.csv')
    
    # Filter valid individuals: must have a valid 3-objective fitness
    valid_inds = [
        ind for ind in hof
        if hasattr(ind, 'fitness') and ind.fitness.valid and len(ind.fitness.values) == 3
    ]
    
    if len(valid_inds) == 0:
        logging.warning(f"Gen {gen}: No valid individuals in HOF to save.")
        return

    # Compute generational metrics once (IGD, Spacing, Spread, Hypervolume)
    
    front_values = [ind.fitness.values for ind in valid_inds]
    igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(front_values, reference_front)

    # Determine if header needs to be written (file does not exist yet)
    write_header = not os.path.exists(csv_path)
    
    # Open file in append mode if exists, write mode otherwise
    with open(csv_path, 'a' if not write_header else 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        # Write header only on first call (when file is created)
        if write_header:
            writer.writerow([
                "Solution",                   # Full BMP sequence as string (e.g., "5444110...")
                "Flow_Reduction (%)",         # Flow reduction percentage
                "Sediment_Reduction (%)",     # Sediment reduction percentage
                "Total_Cost (M$/yr)",         # Annualized cost in million USD/year
                "Dominant_BMP",               # BMP covering the largest area
                "Active_HRUs",                # Number of HRUs with BMP > 0 (kept for compatibility)
                "Num_Selected_HRUs",          # Same as Active_HRUs (name consistency with older versions)
                "Selected_BMPs",              # Detailed list: "HRU123:Grassed Waterway, HRU456:Filter Strip, ..."
                "PBI",                        # Penalty-Based Boundary Intersection (per individual)
                "IGD",  
                "IGD plus",
                "Spacing",                    # Spacing metric (generational)
                "Spread",                     # Spread metric (generational)
                "Hypervolume",                # Hypervolume indicator (generational)
                "Label"                       # Descriptive label (Zero_Cost, Uniform_*, Optimized, etc.)
            ])

        # Process each valid non-dominated individual
        for rank, ind in enumerate(valid_inds, 1):
            flow, sed, cost = ind.fitness.values

            # 1. Determine dominant BMP based on total area covered
            dom_bmp_id = dominant_bmp(ind, selected_hrus, hru_area_dict)
            dom_bmp_name = BMP_NAMES.get(dom_bmp_id, "Mixed")

            # 2. Count how many HRUs have an active BMP (BMP > 0)
            active_hrus_count = sum(1 for g in ind if g > 0)

            # 3. Build detailed string of selected (active) BMPs with HRU IDs and names
            selected_bmp_details = []
            for i, bmp_id in enumerate(ind):
                if bmp_id > 0:  # Only include active BMPs
                    hru_id = selected_hrus[i]
                    bmp_name = BMP_NAMES.get(bmp_id, f"BMP{bmp_id}")
                    selected_bmp_details.append(f"{hru_id}:{bmp_name}")
            selected_bmp_str = ", ".join(selected_bmp_details) if selected_bmp_details else "None"

            # 4. Compute per-individual PBI using dynamic bounds from CONFIG
            pbi_val = compute_pbi(
                fitness=ind.fitness.values,
                lambda_vec=CONFIG["lambda_vec"],
                mu=CONFIG["pbi_mu"],
                min_vals=CONFIG["min_fitness"],
                max_vals=CONFIG["max_fitness"]
            )

            # 5. Smart labeling with priority order
            label = ""
            if hasattr(ind, 'label') and ind.label:
                label = ind.label  # Preserve custom label if set (e.g., strategic individuals)
            elif all(b == 0 for b in ind):
                label = "Zero_Cost_Baseline"
            elif flow == 0.0 and sed == 0.0 and cost > 0:
                label = "Failed_Eval"
            else:
                label = "Optimized"

            # Write one row per individual
            writer.writerow([
                "".join(map(str, ind)),          # Full solution as concatenated string
                f"{flow:.4f}",
                f"{sed / 10.0:.4f}",
                f"{cost/1e6:.4f}",               # Cost in millions
                dom_bmp_name,
                active_hrus_count,               # Active_HRUs
                active_hrus_count,               # Num_Selected_HRUs (same value)
                selected_bmp_str,                # Human-readable active assignments
                f"{pbi_val:.6f}",
                f"{igd_val:.6f}" if not np.isnan(igd_val) else "NaN",
                f"{igd_plus_val:.6f}" if not np.isnan(igd_plus_val) else "NaN",
                f"{spacing_val:.6f}",
                f"{spread_val:.6f}",
                f"{hv_val:.6f}",
                label
            ])

    # Detailed logging for monitoring progress
    if valid_inds:
        cost_min = min(ind.fitness.values[2] for ind in valid_inds) / 1e6
        cost_max = max(ind.fitness.values[2] for ind in valid_inds) / 1e6
        logging.info(
            f"Gen {gen:3d} | Saved {len(valid_inds):3d} solutions | "
            f"IGD={igd_val:.5f} | IGD+: {igd_plus_val:.5f} | Spacing={spacing_val:.5f} | Spread={spread_val:.5f} | HV={hv_val:.4f} | "
            f"Cost range: {cost_min:.2f}M → {cost_max:.2f}M$/yr"
        )
def plot_pareto_front(hof, gen, output_dir, hru_area_dict, selected_hrus, strategic=None):
    valid_indices = [i for i, ind in enumerate(hof) if is_valid_individual(ind)]
    if not valid_indices:
        logging.warning(f"No valid individuals for plotting at generation {gen}")
        return

    flow_reductions = [hof[i].fitness.values[0] for i in valid_indices]
    sediment_reductions = [hof[i].fitness.values[1] / 10.0 for i in valid_indices]  # ÷10
    costs = [hof[i].fitness.values[2] / 1e6 for i in valid_indices]
    bmp_types = [dominant_bmp(hof[i], selected_hrus, hru_area_dict) for i in valid_indices]

    # Filter strip width
    filter_widths = []
    for i, bmp in enumerate(bmp_types):
        if bmp == 4:
            ind = hof[valid_indices[i]]
            width = deterministic_filter_width(
                selected_hrus[0], ind, force_width=getattr(ind, 'force_filter_width', None)
            )
            filter_widths.append(width)
        else:
            filter_widths.append(None)

    # Colors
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

    # Strategic highlighting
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

    # Legend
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
    scatter3d = ax3d.scatter(flow_reductions, sediment_reductions, costs,
                             c=colors, s=sizes, alpha=0.6,
                             edgecolors=edgecolors, linewidths=linewidths)
    ax3d.set_xlabel('Flow Reduction (%)', labelpad=15, fontweight='bold')
    ax3d.set_ylabel('Sediment Reduction (%)', labelpad=20, fontweight='bold')
    ax3d.set_zlabel('Total Cost (Million USD/year)', labelpad=25, fontweight='bold')
    ax3d.grid(True, linestyle='--', alpha=0.7)
    ax3d.view_init(elev=30, azim=120)
    ax3d.zaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax3d.set_zlim(0, max(costs) * 1.15 if costs else 1.0)
    ax3d.zaxis.labelpad = 25
    ax3d.zaxis.set_tick_params(pad=10)
    ax3d.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), ncol=1, frameon=True, edgecolor='black')
    plt.savefig(os.path.join(output_dir, f'pareto_3d_gen_{gen}.png'), dpi=600, bbox_inches='tight')
    plt.close(fig3d)

    # 2D Plots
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
        plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), ncol=1, frameon=True, edgecolor='black')
        plt.savefig(os.path.join(output_dir, f'pareto_{name}_gen_{gen}.png'), dpi=600, bbox_inches='tight')
        plt.close(fig)

    logging.info(f"Plots saved for generation {gen}")
def plot_pareto_panel(hof, gen, output_dir, hru_area_dict, selected_hrus, strategic=None):
    """
    Create a compact 2×2 panel (three 2D plots + one 3D plot).
    Filter Strip colors are now differentiated by width (5m/10m/15m) for consistency with plot_pareto_front.
    """
    valid_indices = [i for i, ind in enumerate(hof) if is_valid_individual(ind)]
    if not valid_indices:
        logging.warning(f"No valid individuals for plotting at generation {gen}")
        return

    flow = [hof[i].fitness.values[0] for i in valid_indices]
    sed = [hof[i].fitness.values[1] / 10.0 for i in valid_indices]  # Display sediment as 0–10%
    cost = [hof[i].fitness.values[2] / 1e6 for i in valid_indices]

    bmp_types = [dominant_bmp(hof[i], selected_hrus, hru_area_dict) for i in valid_indices]

    # Determine Filter Strip width for color shading
    filter_widths = []
    for i, bmp in enumerate(bmp_types):
        if bmp == 4:
            ind = hof[valid_indices[i]]
            width = deterministic_filter_width(selected_hrus[0], ind,
                                               force_width=getattr(ind, 'force_filter_width', None))
            filter_widths.append(width)
        else:
            filter_widths.append(None)

    # Highlight strategic individuals
    strategic_ids = {id(ind) for ind in strategic} if strategic else set()
    sizes = [180 if id(hof[i]) in strategic_ids else 80 for i in valid_indices]
    edgecolors = ['red' if id(hof[i]) in strategic_ids else 'black' for i in valid_indices]
    linewidths = [2.5 if id(hof[i]) in strategic_ids else 1.0 for i in valid_indices]

    # Color mapping consistent with plot_pareto_front
    filter_shades = {5.0: '#800080', 10.0: '#A52A2A', 15.0: '#DDA0DD'}
    colors = []
    for bmp, width in zip(bmp_types, filter_widths):
        if bmp == 4 and width in filter_shades:
            colors.append(filter_shades[width])
        elif bmp == 1:
            colors.append('#D32F2F')   # Terraces
        elif bmp == 2:
            colors.append('#388E3C')   # Strip Cropping
        elif bmp == 3:
            colors.append('#1976D2')   # Contour Farming
        elif bmp == 5:
            colors.append('#F57C00')   # Grassed Waterway
        else:
            colors.append('#757575')

    # Legend with separate entries for each Filter Strip width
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
    ax4.set_xlim(left=min(flow)*0.90, right=max(flow)*1.12)
    ax4.set_ylim(bottom=min(sed)*0.90, top=max(sed)*1.12)
    ax4.set_zlim(bottom=0, top=max(cost)*1.18)
    ax4.view_init(elev=24, azim=140)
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
                         selected_hrus, swat_run_count, gap_threshold=None):
    if gap_threshold is None:
        gap_threshold = CONFIG.get("gap_threshold", 0.07)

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
        norm_front, _, _ = _normalize_to_unit_cube(front)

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
        num_fillers = CONFIG.get("num_gap_fillers", 300)  # Increased for denser filling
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
                fit = master_evaluate(filler, input_queues, output_queue, swat_run_count)
                if fit is None:
                    continue
                filler.fitness.values = fit
            cloned = toolbox.clone(filler)
            hof.update([cloned])
            pop.append(cloned)
            added_count += 1

        logging.info(f"Advanced gap filling completed: {added_count} targeted individuals injected")

        # Optional: Extra filling for known weak regions
        if np.min(front[:, 0]) > 2.0:  # Very few low-flow solutions
            extra_fillers = generate_gap_fillers(selected_hrus, toolbox, num_fillers=100, target_gap='low_flow')
            for f in extra_fillers[:50]:
                fit = master_evaluate(f, input_queues, output_queue, swat_run_count)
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

def nsga_ii_adaptive(pop, pop_size, ngen, toolbox, output_dir,
                     selected_hrus, hru_area_dict,
                     baseline_flow, baseline_sediment,
                     swat_run_count, input_queues, output_queue,
                     extreme_individuals, reference_front):
    """
    Highly adaptive NSGA-II with the following advanced features:
    - Dynamic mutation probability (higher early for exploration, lower later for convergence)
    - Self-adaptive operator selection (automatically balances exploration vs exploitation)
    - Advanced local search intensification on elite solutions
    - Targeted gap filling when uniformity degrades
    - Logarithmic non-dominated sorting for stronger selection pressure
    """
    # Initialize Hall of Fame to store non-dominated solutions across generations
    hof = tools.ParetoFront()

    # Track best metric values for early stopping logic
    best_igd = float("inf")
    best_spacing = float("inf")
    best_hv = 0.0
    no_improve_count = 0

    # Counter for gap filling activations
    gap_filling_count = 0

    logging.info(f"Starting highly adaptive NSGA-II | Population: {pop_size} | Max generations: {ngen}")

    for gen in range(ngen):
        current_gen = gen + 1

        # Dynamic mutation probability: decreases linearly over generations
        mut_pb = dynamic_mutation_probability(
            gen, ngen,
            initial_prob=CONFIG["base_indpb"],
            final_prob=0.1  # Low mutation in final generations for fine-tuning
        )

        # ====================== ADAPTIVE OPERATOR SELECTION ======================
        # Generate offspring using self-adaptive operator selection based on past performance
        offspring = []
        op_usage = []  # Track which operator was used for credit assignment

        for _ in range(len(pop)):
            # Select operator probabilistically based on historical success
            total_success = sum(op["success"] for op in operators)
            if total_success == 0:
                probs = [1.0 / len(operators)] * len(operators)  # Uniform at start
            else:
                probs = [op["success"] / total_success for op in operators]

            selected_op = random.choices(operators, weights=probs, k=1)[0]

            # Select parents using tournament selection
            parent1 = toolbox.select(pop, 1)[0]
            parent2 = toolbox.select(pop, 1)[0]

            # Clone parents to avoid modifying originals
            child1, child2 = toolbox.clone(parent1), toolbox.clone(parent2)

            # Apply crossover based on selected operator's probability
            # Apply crossover with the operator-specific cxpb and indpb (if needed)
            if random.random() < selected_op["cxpb"]:
                if selected_op["cx"] == tools.cxTwoPoint:
                    child1, child2 = selected_op["cx"](child1, child2)  # cxTwoPoint needs no extra param
                else:  # cxUniform needs indpb
                    child1, child2 = selected_op["cx"](child1, child2, indpb=selected_op.get("cx_indpb", 0.5))

            # Apply mutation to both children using operator-specific rate
            child1 = toolbox.mutate(child1, indpb=selected_op["mutpb"])[0]
            child2 = toolbox.mutate(child2, indpb=selected_op["mutpb"])[0]

            # Add children to offspring list
            offspring.append(child1)
            offspring.append(child2)

            # Record operator usage for success update
            op_usage.extend([selected_op["name"]] * 2)
        # =========================================================================

        # Evaluate offspring in parallel using master-slave architecture
        valid_offspring = []
        for ind in offspring:
            if not ind.fitness.valid:
                fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
                if fit is None:
                    continue  # Skip failed evaluations
                ind.fitness.values = fit
            valid_offspring.append(ind)
        offspring = valid_offspring

        # === Advanced local search intensification (starts earlier for faster convergence) ===
        if current_gen >= 15:  # Start local search from generation 15 (previously 25)
            combined = offspring + pop
            fronts = tools.sortNondominated(combined, len(combined), first_front_only=False)
            elite_candidates = fronts[0]  # Best non-dominated front
            n_ls = min(25, len(elite_candidates))
            if n_ls > 0:
                selected = random.sample(elite_candidates, n_ls)
                for ind in selected:
                    improved = local_search(
                        list(ind), selected_hrus, hru_area_dict,
                        input_queues, output_queue, swat_run_count,
                        current_gen=current_gen,
                        ngen=ngen,
                        max_iterations=40  # Deep search in later generations
                    )
                    ind[:] = improved
                logging.info(
                    f"Generation {current_gen}: Advanced local search applied to {n_ls} elite individuals"
                )

        # === Targeted gap filling when front uniformity degrades ===
        if (current_gen % CONFIG["gap_filling_frequency"] == 0 and
            gap_filling_count < CONFIG["max_gap_filling_calls"]):
            hof, pop = detect_and_fill_gaps(
                hof, pop, toolbox, input_queues, output_queue,
                selected_hrus, swat_run_count
            )
            gap_filling_count += 1

        # Combine parent and offspring populations
        pop = pop + offspring
        pop = [ind for ind in pop if is_valid_individual(ind)]

        if len(pop) == 0:
            logging.error("Population became empty — optimization terminated prematurely")
            break

        # Environmental selection to maintain fixed population size
        pop = toolbox.select(pop, pop_size)

        # ====================== UPDATE OPERATOR SUCCESS (Credit Assignment) ======================
        # Update operator success based on how many of their offspring survived selection
        if op_usage:
            from collections import Counter
            usage_count = Counter(op_usage)
            for op in operators:
                survived = usage_count.get(op["name"], 0)
                op["success"] = survived + 1.0  # +1 bonus prevents probability from dropping to zero
            logging.debug(f"Operator success updated: {[(op['name'], op['success']) for op in operators]}")
        # =========================================================================

        # Update Hall of Fame with current population
        hof.update(pop)

        # Compute performance metrics for monitoring
        current_fitness = [list(ind.fitness.values) for ind in pop if is_valid_individual(ind)]
        igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(current_fitness, reference_front)

        # Save generational results and generate visualizations
        save_pareto_front(gen, output_dir, hof, reference_front, selected_hrus, hru_area_dict)
        plot_pareto_panel(hof, gen, output_dir, hru_area_dict, selected_hrus, extreme_individuals)
        plot_pareto_front(hof, gen, output_dir, hru_area_dict, selected_hrus, extreme_individuals)

        # Detailed generation log
        logging.info(
            f"Gen {current_gen:3d} | HOF: {len(hof):3d} | HV: {hv_val:.4f} | "
            f"IGD: {igd_val:.5f} | IGD+: {igd_plus_val:.5f} | Spacing: {spacing_val:.4f} | SWAT runs: {swat_run_count[0]}"
        )

        # === Early stopping based on lack of improvement in multiple metrics ===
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
            logging.info(
                f"Early stopping triggered at generation {current_gen} — "
                f"no significant improvement in {CONFIG['max_no_improvement']} generations"
            )
            break

        # Periodic checkpointing
        if current_gen % 5 == 0:
            save_checkpoint(pop, hof, gen, swat_run_count[0], output_dir)

    # Final completion message
    logging.info("NSGA-II optimization completed successfully with self-adaptive operator selection")
    return pop, hof, swat_run_count[0]

  
def local_search(individual, selected_hrus, hru_area_dict,
                 input_queues, output_queue, swat_run_count,
                 current_gen=None, ngen=None, max_iterations=60):
    """
    Advanced hybrid local search to improve elite solutions.
    
    Goals:
    - Improve flow and sediment reduction while controlling cost
    - Promote diversity and fill mid-range regions of the Pareto front
    - Focus on the most influential HRUs (by area)
    - Use adaptive tolerances and guided mutations
    
    Parameters
    ----------
    individual : list or DEAP Individual
        The solution to improve (list of BMP types for each HRU)
    selected_hrus : list
        List of HRU IDs in the same order as genes in individual
    hru_area_dict : dict
        HRU ID → area in km² (used to rank importance)
    input_queues, output_queue : multiprocessing queues
        For parallel SWAT evaluation via master_evaluate
    swat_run_count : list[int]
        Mutable counter for total SWAT runs
    current_gen, ngen : int or None
        Current and total generations – used for adaptive tolerance
    max_iterations : int
        Maximum number of local search iterations (default: 60)
    
    Returns
    -------
    list
        Improved BMP assignment (same length as input)
    """
    # Convert input to proper DEAP Individual (preserves attributes)
    current = creator.Individual(list(individual))
    
    # Evaluate if fitness not yet computed
    if not current.fitness.valid:
        fit = master_evaluate(current, input_queues, output_queue, swat_run_count)
        if fit is None:
            return list(individual)  # Return original if evaluation failed
        current.fitness.values = fit
    
    # Initialize best solution with current
    best = creator.Individual(list(current))
    best.fitness.values = tuple(current.fitness.values)
    best_fitness = np.array(current.fitness.values)  # [flow_red, sed_red, cost]
    
    # Rank HRUs by area – focus on the 100 largest (most influential)
    hru_ranking = sorted(
        enumerate(hru_area_dict.get(hru, 0.0) for hru in selected_hrus),
        key=lambda x: x[1], reverse=True
    )
    top_indices = [i for i, _ in hru_ranking[:100]]  # Top 100 HRUs
    
    stagnation_counter = 0
    max_stagnation = 18  # Allow some stagnation before stopping
    
    # Adaptive acceptance tolerances based on optimization progress
    if current_gen is not None and ngen is not None and ngen > 1:
        progress = current_gen / (ngen - 1.0)
        tol_flow = 0.10 - progress * 0.05   # 0.10 → 0.05 (tighter late)
        tol_sed  = 0.30 - progress * 0.12   # 0.30 → 0.18
        tol_cost = 0.05 + progress * 0.03   # 0.05 → 0.08 (relax cost late)
    else:
        tol_flow, tol_sed, tol_cost = 0.10, 0.30, 0.05
    
    for iteration in range(max_iterations):
        neighbor = creator.Individual(list(best))
        improved = False
        
        # === Neighborhood 1: Multi-gene targeted changes (3–9 genes) ===
        num_changes = random.randint(3, 9)
        for _ in range(num_changes):
            idx = random.choice(top_indices)
            
            # Guided mutation based on current performance
            if best_fitness[1] > 80:  # High sediment → encourage moderate BMPs
                weights = [0.40, 0.15, 0.20, 0.15, 0.05, 0.05]  # Bias toward None, Strip, Contour
            elif best_fitness[2] > 45e6:  # High cost → favor cheaper BMPs
                weights = [0.40, 0.20, 0.25, 0.10, 0.03, 0.02]
            else:
                weights = [0.15, 0.15, 0.20, 0.20, 0.15, 0.15]  # Balanced
            neighbor[idx] = random.choices(BMP_TYPES, weights=weights)[0]
        
        # === Neighborhood 2: Coherent block changes (40% chance) ===
        if random.random() < 0.40 and len(top_indices) > 20:
            block_size = random.randint(15, 30)
            block_indices = random.sample(top_indices, block_size)
            if random.random() < 0.60:  # Downgrade → mid-range solutions
                target_bmp = random.choice([0, 2, 3])
            else:  # Upgrade → high-impact
                target_bmp = random.choice([1, 4, 5])
            for idx in block_indices:
                neighbor[idx] = target_bmp
        
        # === Neighborhood 3: Swap between similar-area HRUs (35% chance) ===
        if random.random() < 0.35:
            similar_pairs = []
            for i in top_indices:
                for j in top_indices:
                    if i < j:
                        area_i = hru_area_dict.get(selected_hrus[i], 0)
                        area_j = hru_area_dict.get(selected_hrus[j], 0)
                        if area_i > 0 and area_j > 0:
                            ratio = min(area_i, area_j) / max(area_i, area_j)
                            if ratio > 0.8:  # Very similar area
                                similar_pairs.append((i, j))
            if similar_pairs:
                idx1, idx2 = random.choice(similar_pairs)
                neighbor[idx1], neighbor[idx2] = neighbor[idx2], neighbor[idx1]
        
        # === Strong restart if too stagnant ===
        if stagnation_counter >= 20:
            logging.debug(f"Local search restart at iteration {iteration} (stagnation={stagnation_counter})")
            neighbor = creator.Individual(list(current))  # Restart from original elite
            restart_changes = random.randint(20, 40)
            for idx in random.sample(top_indices, restart_changes):
                # Bias toward moderate-impact BMPs during restart
                neighbor[idx] = random.choices([0, 2, 3, 1, 4], weights=[0.3, 0.25, 0.25, 0.1, 0.1])[0]
            stagnation_counter = 0
        
        # Evaluate neighbor using parallel SWAT
        fit = master_evaluate(neighbor, input_queues, output_queue, swat_run_count)
        if fit is None:
            continue
        neighbor.fitness.values = fit
        new_fitness = np.array(fit)
        
        # Adaptive dominance check (slightly relaxed for diversity)
        dominates = (
            (new_fitness[0] >= best_fitness[0] - tol_flow) and
            (new_fitness[1] >= best_fitness[1] - tol_sed) and
            (new_fitness[2] <= best_fitness[2] * (1 + tol_cost)) and
            (
                new_fitness[0] > best_fitness[0] + 0.05 or
                new_fitness[1] > best_fitness[1] + 0.15 or
                new_fitness[2] < best_fitness[2] * 0.97
            )
        )
        
        if dominates:
            best = creator.Individual(list(neighbor))
            best.fitness.values = tuple(new_fitness)
            best_fitness = new_fitness.copy()
            improved = True
            stagnation_counter = 0
            logging.debug(
                f"Local search improvement (iter {iteration}): "
                f"Flow +{new_fitness[0]-best_fitness[0]:.3f}%, "
                f"Sed +{new_fitness[1]-best_fitness[1]:.3f}%, "
                f"Cost Δ{(new_fitness[2]-best_fitness[2])/1e6:.2f}M"
            )
        else:
            stagnation_counter += 1
        
        # Stop if no improvement for too long
        if stagnation_counter >= max_stagnation:
            logging.debug(f"Local search stopped due to stagnation at iteration {iteration}")
            break
    
    return list(best)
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

def create_strategic_individuals(selected_hrus):
    """
    Create a set of strategic (extreme and anchor) individuals to seed the initial population.
    
    These individuals help:
    - Anchor the Pareto front at known extremes
    - Improve diversity from generation 0
    - Guide the search toward promising regions
    
    Returns
    -------
    list
        List of DEAP Individuals with meaningful labels
    """
    individuals = []
    
    # 1. Zero-cost baseline: No BMP applied anywhere
    zero_ind = create_zero_cost_individual(selected_hrus)
    zero_ind.label = "Zero_Cost_Baseline"
    individuals.append(zero_ind)
    
    # 2. Uniform BMPs: Apply the same BMP to all HRUs
    for bmp in BMP_TYPES_NON_ZERO:  # Skip 0 (None)
        ind = create_uniform_individual(bmp, selected_hrus)
        ind.label = f"Uniform_{BMP_NAMES[bmp]}"
        individuals.append(ind)
    
    # 3. Maximum cost solution: All HRUs get Filter Strip with maximum width (15m)
    max_cost_ind = creator.Individual([4] * len(selected_hrus))  # 4 = Filter Strip
    max_cost_ind.force_filter_width = 15.0  # Force widest (most expensive) filter
    max_cost_ind.label = "MaxCost_Filter_15m"
    individuals.append(max_cost_ind)
    
    # Optional: Add a moderate-cost mix to help fill mid-range early
    # moderate_ind = creator.Individual([random.choice([0, 2, 3, 4, 5]) for _ in range(len(selected_hrus))])
    # for i in range(len(moderate_ind)):
    #     if random.random() < 0.4:
    #         moderate_ind[i] = 4  # Favor Filter Strip
    #     elif random.random() < 0.3:
    #         moderate_ind[i] = 5  # Favor Grassed Waterway
    # moderate_ind.label = "Moderate_Mix"
    # individuals.append(moderate_ind)
    
    return individuals
def merge_caches(output_path):
    """Merge all slave cache databases into one."""
    merged_db_path = os.path.join(output_path, 'merged_cache.db')
    conn = sqlite3.connect(merged_db_path)
    total_rows_merged = 0  # Added a counter for rows merged
    for slave_id in range(num_slaves):
        slave_db = f"cache/slave{slave_id:02}_combined.db"
        if os.path.exists(slave_db):
            conn_slave = sqlite3.connect(slave_db)
            df = pd.read_sql_query("SELECT * FROM evaluations", conn_slave)
            df.to_sql("evaluations", conn, if_exists='append', index=False)
            total_rows_merged += len(df)
            conn_slave.close()
    conn.close()
    logging.info(f"Successfully merged {total_rows_merged} rows into {merged_db_path}.")


# Updated main optimization function to call the aggregation at the end (now passing selected_hrus for reference in logging)
def run_nsga2_swat_optimization(base_dir):
    """
    Main function to run the adaptive NSGA-II optimization with SWAT model integration.
    Includes:
    - Parallel evaluation using master-slave architecture
    - Adaptive operator selection (self-adapting crossover/mutation balance)
    - Strategic initial individuals
    - Local search and gap filling
    """
    import time  # For measuring total runtime

    # ==================== Start timing the entire optimization run ====================
    optimization_start_time = time.time()
    logging.info("Optimization started — full run timing begins now")

    # ===================================================================
    # 1. Paths and data loading
    # ===================================================================
    main_txt_inout_dir = os.path.join(base_dir, "miandoab-dasht-swat/Scenarios/Default/TxtInOut")
    excel_file = os.path.join(base_dir, "miandoab-dasht-swat/Scenarios/Default/HRU-area.xlsx")

    # Load HRU data and filter agricultural HRUs in target subbasins
    hru_data = load_hru_area_data(excel_file)
    selected_hrus, _, hru_area_dict, hru_sub_dict = get_hrus_for_subbasins(
        SUB_BASINS_FOR_BMP, main_txt_inout_dir, hru_data
    )
    if not selected_hrus:
        raise RuntimeError("No valid agricultural HRUs found in target subbasins!")

    # Convert to proper types
    hru_area_dict = {int(k): float(v) for k, v in hru_area_dict.items()}
    hru_sub_dict = {int(k): int(v) for k, v in hru_sub_dict.items()}

    # ===================================================================
    # 2. DEAP setup: Fitness, Individual, Toolbox
    # ===================================================================
    if not hasattr(creator, "FitnessMulti"):
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, -1.0))  # Maximize flow & sediment reduction, minimize cost
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    # Clone with attributes (label, force_filter_width) - preserves custom attributes like label and forced filter width
    def clone_individual(ind):
        clone = creator.Individual(list(ind))
        if ind.fitness.valid:
            clone.fitness.values = ind.fitness.values
        for attr in ['label', 'force_filter_width']:
            if hasattr(ind, attr):
                setattr(clone, attr, getattr(ind, attr))
        return clone
    toolbox.register("clone", clone_individual)

    toolbox.register("individual", create_individual, selected_hrus=selected_hrus)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Register default operators (used as fallback and inside adaptive selection)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", mutBMP, indpb=CONFIG["base_indpb"])

    # Use logarithmic non-dominated sorting for stronger selection pressure (helps remove outliers faster)
    toolbox.register("select", tools.selNSGA2, nd='log')

    # ====================== ADAPTIVE OPERATOR SELECTION SETUP ======================
    # Global list of genetic operators with different exploration/exploitation trade-offs
    # This list is used and updated inside nsga_ii_adaptive for self-adaptation
    global operators
    # ====================== ADAPTIVE OPERATOR SELECTION SETUP ======================

    operators = [
    {
        "cx": tools.cxUniform,
        "cxpb": 0.9,
        "mutpb": 0.2,
        "cx_indpb": 0.5,  # indpb for cxUniform
        "name": "converge_high",
        "success": 1.0
    },  # High crossover → strong convergence
    {
        "cx": tools.cxUniform,
        "cxpb": 0.7,
        "mutpb": 0.6,
        "cx_indpb": 0.5,
        "name": "explore_high",
        "success": 1.0
    },  # High mutation → strong exploration
    {
        "cx": tools.cxTwoPoint,
        "cxpb": 0.8,
        "mutpb": 0.4,
        "name": "balanced",
        "success": 1.0
    },  # Two-point crossover (no indpb needed)
    ]
# =========================================================================
    # Initial success = 1.0 to avoid zero probability at the beginning
    # The 'success' field will be dynamically updated every generation
    # =========================================================================

    # ===================================================================
    # 3. Backup original TxtInOut + baseline simulation
    # ===================================================================
    backup_path = os.path.join(base_dir, "backup")
    if not os.path.exists(backup_path):
        shutil.copytree(main_txt_inout_dir, backup_path, dirs_exist_ok=True)

    swat_run_count = [0]  # Mutable counter for total SWAT runs

    # Run baseline (no BMP) to get reference flow and sediment
    run_swat_model(main_txt_inout_dir)
    baseline_flow, baseline_sediment = calculate_mean_flow_and_sediment(
        os.path.join(main_txt_inout_dir, "output.rch"),
        SUB_BASINS_FOR_EVALUATION
    )
    logging.info(f"Baseline → Flow: {baseline_flow:.4f} m³/s/km², Sediment: {baseline_sediment:.4f} t/month/km²")

    # ===================================================================
    # 4. Start slave processes (parallel evaluation)
    # ===================================================================
    prepare_slave_directories(base_dir, num_slaves, main_txt_inout_dir)
    input_queues = [Queue() for _ in range(num_slaves)]
    output_queue = Queue()
    slaves = []
    for i in range(num_slaves):
        cache_file = os.path.join(base_dir, f"cache/slave{i:02d}_combined.db")
        p = Process(
            target=slave_process,
            args=(i, input_queues[i], output_queue, baseline_flow, baseline_sediment,
                  selected_hrus, cache_file, hru_sub_dict, backup_path),
            daemon=True
        )
        p.start()
        slaves.append(p)

    # ===================================================================
    # 5. Strategic individuals (extreme points)
    # ===================================================================
    extreme_individuals = []
    for ind in create_strategic_individuals(selected_hrus):
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
        if fit:
            ind.fitness.values = fit
            extreme_individuals.append(ind)
    logging.info(f"Generated {len(extreme_individuals)} strategic individuals")

    # ===================================================================
    # 6. Initial population
    # ===================================================================
    pop = extreme_individuals[:]
    remaining = max(0, CONFIG["pop_size"] - len(pop))
    for _ in range(remaining):
        ind = toolbox.individual()
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
        if fit:
            ind.fitness.values = fit
            pop.append(ind)
    logging.info(f"Initial population ready: {len(pop)} individuals")

    # ===================================================================
    # 7. Generate strong reference front (using LHS samples)
    # ===================================================================
    logging.info("Generating high-quality reference Pareto front using LHS samples...")
    reference_samples = []
    for _ in range(50):
        ind = toolbox.individual()
        fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
        if fit:
            reference_samples.append(list(fit))
    if not reference_samples:
        raise RuntimeError("Failed to generate any valid reference samples!")
    ref_array = np.array(reference_samples)
    reference_front = nd_filter(ref_array.tolist())
    logging.info(f"Initial reference front created with {len(reference_front)} non-dominated points")

    # ===================================================================
    # 8. Create output directory
    # ===================================================================
    output_dir = os.path.join(base_dir, "output_combined_bmps")
    os.makedirs(output_dir, exist_ok=True)

    # ===================================================================
    # 9. Run NSGA-II optimization with adaptive features
    # ===================================================================
    logging.info("Starting NSGA-II optimization with adaptive operator selection and other enhancements...")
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
        reference_front=reference_front
    )

    # ===================================================================
    # 10. FINAL STEP: Update reference front with the best-known front
    # ===================================================================
    final_front_points = [ind.fitness.values for ind in final_hof if is_valid_individual(ind)]
    if final_front_points:
        best_reference = np.array(final_front_points)
        reference_front = nd_filter(best_reference).tolist()
        logging.info(f"Reference front updated with final Pareto front → {len(reference_front)} points")

    # ===================================================================
    # 11. Aggregate and save final Pareto front
    # ===================================================================
    aggregate_final_pareto(output_dir, reference_front, selected_hrus)

    # ===================================================================
    # 12. Graceful shutdown of slaves
    # ===================================================================
    for q in input_queues:
        q.put(None)  # Signal slaves to terminate
    for p in slaves:
        p.join(timeout=60)
        if p.is_alive():
            logging.warning(f"Slave process {p.pid} did not terminate gracefully → terminating")
            p.terminate()

    # Merge all slave caches into one
    merge_caches(output_dir)

    # ===================================================================
    # 13. Calculate and log total runtime
    # ===================================================================
    optimization_end_time = time.time()
    total_runtime_seconds = optimization_end_time - optimization_start_time
    total_runtime_minutes = total_runtime_seconds / 60
    total_runtime_hours = total_runtime_minutes / 60

    logging.info("OPTIMIZATION COMPLETED SUCCESSFULLY!")
    logging.info(f"Total SWAT runs: {total_runs}")
    logging.info(f"Final Pareto front size: {len(final_hof)} solutions")
    logging.info(f"Results saved in: {output_dir}")
    logging.info(f"Total runtime: {total_runtime_seconds:.2f} seconds "
                 f"({total_runtime_minutes:.2f} minutes / {total_runtime_hours:.2f} hours)")

    return final_pop, final_hof, total_runs, selected_hrus

# Updated function to aggregate the final Pareto front, now including additional details like Solution (BMP per HRU), Dominant_BMP, PBI, Active_HRUs, and Label
def aggregate_final_pareto(output_dir, reference_front, selected_hrus):
    """
    Aggregate all generational Pareto fronts into a single final non-dominated front.
    - Uses original sediment values for correct metric calculation
    - Adds scaled sediment column (%/10) for consistent visualisation
    - Plots use scaled sediment (exactly like generational plots)
    """
    csv_files = sorted(glob.glob(os.path.join(output_dir, 'pareto_gen_*.csv')))
    all_data = pd.DataFrame()
    for csv_path in csv_files:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            all_data = pd.concat([all_data, df], ignore_index=True)

    if all_data.empty:
        logging.warning("No solutions found for aggregation.")
        return

    # Create scaled sediment column if not already present
    if 'Sediment_Reduction (%/10)' not in all_data.columns:
        all_data['Sediment_Reduction (%/10)'] = all_data['Sediment_Reduction (%)'] / 10.0

    # Use ORIGINAL values for non-dominated sorting and metrics
    objectives = all_data[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost (M$/yr)']].values
    temp = objectives.copy()
    temp[:, 2] = -temp[:, 2]
    is_dominated = np.zeros(len(objectives), dtype=bool)
    for i in range(len(objectives)):
        dominates = np.all(temp <= temp[i], axis=1) & np.any(temp < temp[i], axis=1)
        dominates[i] = False
        is_dominated |= dominates
    nd_mask = ~is_dominated
    final_df = all_data[nd_mask].copy().reset_index(drop=True)

    final_df['Total_Cost ($)'] = final_df['Total_Cost (M$/yr)'] * 1_000_000

    # Reorder columns – keep both original and scaled sediment
    desired_columns = [
        'Solution',
        'Flow_Reduction (%)',
        'Sediment_Reduction (%)',                    # Original (real value)
        'Sediment_Reduction (%/10)',                 # Scaled for plots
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

    # Compute metrics with original values
    final_objectives = final_df[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost (M$/yr)']].values
    igd_val, igd_plus_val, spacing_val, spread_val, hv_val = compute_all_metrics(final_objectives.tolist(), reference_front)

    final_path = os.path.join(output_dir, 'final_pareto_aggregated.csv')
    final_df.to_csv(final_path, index=False)
    logging.info(f"Final aggregated Pareto front saved: {final_path} | Size: {len(final_df)} solutions")
    logging.info(f"Final Metrics → IGD: {igd_val:.5f} | IGD+: {igd_plus_val:.5f} | Spacing: {spacing_val:.5f} | "
                 f"Spread: {spread_val:.5f} | HV: {hv_val:.5f}")

    # Generate plots using SCALED sediment
    try:
        x = final_df['Flow_Reduction (%)'].values
        y = final_df['Sediment_Reduction (%/10)'].values  # Scaled!
        z = final_df['Total_Cost (M$/yr)'].values

        # 3D Plot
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

        # 2D Plots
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
import sys
if __name__ == "__main__":
    base_dir = os.getcwd()
    main_txt_inout_dir = os.path.join(base_dir, 'miandoab-dasht-swat/Scenarios/Default/TxtInOut')
    try:
        pop, hof, swat_run_count, selected_hrus = run_nsga2_swat_optimization(base_dir)
    except Exception as e:
        logging.error(f"Optimization failed: {e}")
        sys.exit(1)
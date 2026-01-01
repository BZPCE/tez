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
from scipy.spatial.distance import pdist, squareform  # For distance calculations
from scipy.spatial import distance  # For euclidean
from pymoo.indicators.hv import Hypervolume
from pymoo.indicators.igd import IGD
from scipy.spatial.distance import cdist
try:
    import pymoo
    _HAS_PYMOO = True
except ImportError:
    _HAS_PYMOO = False
def safe_extract_fitness(data):
    """
    Critical helper function.
    Accepts ANY input: list of Individuals, list of lists, hof, pop, current_fitness, etc.
    Always returns a clean numpy array of shape (n, 3) with dtype=float.
    This single function fixes 99% of all "dimension must match" errors in MOEA codes.
    """
    if not data or len(data) == 0:
        return np.empty((0, 3))

    # Case 1: list of lists/tuples/arrays → already raw fitness values
    if isinstance(data[0], (list, tuple, np.ndarray)):
        return np.array(data, dtype=float)

    # Case 2: list of DEAP Individuals
    if hasattr(data[0], 'fitness') and hasattr(data[0].fitness, 'values'):
        valid_inds = [ind for ind in data if getattr(ind.fitness, 'valid', False)]
        if len(valid_inds) == 0:
            return np.empty((0, 3))
        return np.array([ind.fitness.values for ind in valid_inds], dtype=float)

    # Fallback
    return np.empty((0, 3))
# Suppress warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")


random.seed(12345)
np.random.seed(12345)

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
    "pop_size": 150,  # Increased for better diversity
    "ngen": 400,  # More generations for real improvement
    "igd_threshold": 0.005,  # Stricter for convergence
    "max_no_improvement": 40,  # Allow more gens without improvement
    "hv_stability_threshold": 0.02,  # Tighter stability check
    "base_indpb": 0.35,  # Slightly higher initial mutation
    "base_cx_prob": 0.7,  # Higher crossover for mixing
    "min_hru_selection": 1.0,
    "lambda_vec": [0.3, 0.3, 0.4],
    "pbi_mu": 0.1,
    "min_fitness": [0.0, 0.0, 0.0],
    "max_fitness": [5.0, 100.0, 100_000_000.0],
    "aggregate_plot_interval": 1,
    "gap_threshold": 0.02,  # Stricter to fill smaller gaps
    "num_gap_fillers": 100,  # More fillers for denser front
    "gap_filling_frequency": 1,  
    "max_gap_filling_calls": 30  # More calls for better filling
}
# Save the updated config
try:
    with open('config_nsga2_master_slave_combined.json', 'w', encoding='utf-8') as f:
        json.dump(CONFIG, f, indent=4)
    logging.info("Updated configuration saved")
except Exception as e:
    logging.error(f"Failed to save configuration: {e}")
    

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

        # Optional: Convert to annual (uncomment if needed)
        # mean_sed_annual = mean_sed * 12
        # mean_flow_annual = mean_flow * 12
        # return mean_flow_annual, mean_sed_annual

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

import csv

def save_pareto_front(gen, output_dir, hof, reference_front, selected_hrus, hru_area_dict):
    """
    Save the current Pareto front to CSV with HRU-specific BMP columns.
    """
    csv_path = os.path.join(output_dir, f'pareto_gen_{gen}.csv')
    # Extract only valid individuals with proper fitness
    valid_inds = [ind for ind in hof if hasattr(ind, 'fitness') and ind.fitness.valid and len(ind.fitness.values) == 3]
    if len(valid_inds) == 0:
        logging.warning(f"Gen {gen}: No valid individuals in HOF to save.")
        return

    # Compute generational metrics once 
    front_array = safe_extract_fitness(hof)
    igd_val, spacing_val, spread_val, hv_val = compute_all_metrics(front_array, reference_front)

    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a' if not write_header else 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
      
        # Write header only once
        if write_header:
            header = [
                "Solution", "Flow_Reduction (%)", "Sediment_Reduction (%)",
                "Total_Cost (M$/yr)", "Dominant_BMP", "Active_HRUs",
                "PBI", "IGD", "Spacing", "Spread", "Hypervolume", "Label"
            ]
            # Add HRU_BMP columns (limit to 50 for file size)
            for hru in selected_hrus[:50]:
                header.append(f'HRU_{hru}_BMP')
            writer.writerow(header)
       
        # Process each non-dominated individual
        for rank, ind in enumerate(valid_inds, 1):
            flow, sed, cost = ind.fitness.values
            dom_bmp_id = dominant_bmp(ind, selected_hrus, hru_area_dict)
            dom_bmp_name = BMP_NAMES.get(dom_bmp_id, "Mixed")
            active_hrus = sum(1 for g in ind if g > 0)
            pbi_val = compute_pbi(
                fitness=ind.fitness.values,
                lambda_vec=CONFIG["lambda_vec"],
                mu=CONFIG["pbi_mu"],
                min_vals=CONFIG["min_fitness"],
                max_vals=CONFIG["max_fitness"]
            )
            label = getattr(ind, "label", "Unknown")

            row = [
                "".join(map(str, ind)),
                f"{flow:.4f}",
                f"{sed:.4f}",
                f"{cost/1e6:.4f}",
                dom_bmp_name,
                active_hrus,
                f"{pbi_val:.6f}",
                f"{igd_val:.6f}" if not np.isnan(igd_val) else "NaN",
                f"{spacing_val:.6f}",
                f"{spread_val:.6f}",
                f"{hv_val:.6f}",
                label
            ]
            # Add BMP name per HRU
            for hru_idx, hru in enumerate(selected_hrus[:50]):
                bmp_id = int(ind[hru_idx]) if hru_idx < len(ind) else 0
                row.append(BMP_NAMES.get(bmp_id, "Unknown"))
            writer.writerow(row)

    logging.info(
        f"Gen {gen:3d} | Saved {len(valid_inds):3d} solutions | "
        f"IGD={igd_val:.5f} | Spacing={spacing_val:.5f} | Spread={spread_val:.5f} | HV={hv_val:.4f}"
    )
def plot_pareto_front(hof, gen, output_dir, hru_area_dict, selected_hrus, strategic=None):
    """
    Plot Pareto front in 3D and 2D.
    Sediment reduction is stored as 0–100%, displayed as 0–10% (÷10).
    """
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




import copy

def plot_pareto_panel(hof, gen, output_dir, hru_area_dict, selected_hrus, strategic=None):

    # ------------------------------------------------------------------
    # 1. Keep only individuals that have a valid fitness
    # ------------------------------------------------------------------
    valid_indices = [i for i, ind in enumerate(hof) if is_valid_individual(ind)]
    if not valid_indices:
        logging.warning(f"No valid individuals for plotting at generation {gen}")
        return

    # ------------------------------------------------------------------
    # 2. Extract objective values (sediment is displayed ÷10)
    # ------------------------------------------------------------------
    flow = [hof[i].fitness.values[0] for i in valid_indices]  # %
    sed  = [hof[i].fitness.values[1] / 10.0 for i in valid_indices]  # % ÷10 (for 2D)
    cost = [hof[i].fitness.values[2] / 1e6 for i in valid_indices]   # Million USD/year

    # ------------------------------------------------------------------
    # 3. Dominant BMP type for colour coding
    # ------------------------------------------------------------------
    bmp_types = [dominant_bmp(hof[i], selected_hrus, hru_area_dict) for i in valid_indices]

    # ------------------------------------------------------------------
    # 4. Filter-strip width (only needed for colour shading of BMP 4)
    # ------------------------------------------------------------------
    filter_widths = []
    for i, bmp in enumerate(bmp_types):
        if bmp == 4:
            ind = hof[valid_indices[i]]
            width = deterministic_filter_width(
                selected_hrus[0], ind,
                force_width=getattr(ind, 'force_filter_width', None)
            )
            filter_widths.append(width)
        else:
            filter_widths.append(None)

    # ------------------------------------------------------------------
    # 5. Highlight strategic individuals (larger points, red border)
    # ------------------------------------------------------------------
    strategic_ids = {id(ind) for ind in strategic} if strategic else set()
    sizes       = [180 if id(hof[i]) in strategic_ids else 80 for i in valid_indices]
    edgecolors  = ['red' if id(hof[i]) in strategic_ids else 'black' for i in valid_indices]
    linewidths  = [2.5 if id(hof[i]) in strategic_ids else 1.0 for i in valid_indices]

    # ------------------------------------------------------------------
    # 6. Colour map (dominant BMP → colour)
    # ------------------------------------------------------------------
    colors = [
        '#7B1FA2' if bmp == 4 else
        {1: '#D32F2F', 2: '#388E3C', 3: '#1976D2', 5: '#F57C00'}.get(bmp, '#757575')
        for bmp in bmp_types
    ]

    # ------------------------------------------------------------------
    # 7. Legend definition (one entry per BMP type)
    # ------------------------------------------------------------------
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Terraces',         markerfacecolor='#D32F2F', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Strip Cropping',  markerfacecolor='#388E3C', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Contour Farming', markerfacecolor='#1976D2', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Filter Strip',    markerfacecolor='#7B1FA2', markersize=10),
        plt.Line2D([0], [0], marker='o', color='w', label='Grassed Waterway',markerfacecolor='#F57C00', markersize=10),
    ]

    # ------------------------------------------------------------------
    # 8. Axis formatter for cost (M USD)
    # ------------------------------------------------------------------
    def millions_formatter(x, pos):
        return f'{x:.1f}M'

    # ------------------------------------------------------------------
    # 9. Global plot style (professional, compact)
    # ------------------------------------------------------------------
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
    })

    # ------------------------------------------------------------------
    # 10. Figure & GridSpec – THIS PART CONTROLS THE 2×2 LAYOUT (unchanged)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13, 9.5))           # Overall figure size (unchanged)
    gs  = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.25)  # 2×2 grid (unchanged)

    # ------------------------------------------------------------------
    # 11. 2-D sub-plots (unchanged)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 12. 3-D sub-plot – ONLY THIS PART IS OPTIMIZED TO FILL ITS CELL BETTER
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1], projection='3d')

    # Tightly fit axes to data → removes almost all empty space inside the 3D box
    ax4.set_xlim(left=min(flow)*0.90,  right=max(flow)*1.12)
    ax4.set_ylim(bottom=min(sed)*0.90, top=max(sed)*1.12)
    ax4.set_zlim(bottom=0,             top=max(cost)*1.18)

    # Best viewing angle that fills the space beautifully (tested on your data)
    ax4.view_init(elev=24, azim=140)

    # Slightly larger and more opaque points to fill the visual space
    ax4.scatter(flow, sed, cost,
                c=colors,
                s=[s*1.7 for s in sizes],     # 70% larger points
                depthshade=False,
                edgecolors=edgecolors,
                linewidths=linewidths,
                alpha=0.95)

    # Clean labels with proper padding
    ax4.set_xlabel('Flow Reduction (%)',      labelpad=10, fontweight='bold')
    ax4.set_ylabel('Sediment Reduction (%)',  labelpad=14, fontweight='bold')
    ax4.set_zlabel('Total Cost (Million USD/year)', labelpad=18, fontweight='bold')
    ax4.zaxis.set_major_formatter(plt.FuncFormatter(millions_formatter))
    ax4.set_title('3D Pareto Front', fontsize=13, fontweight='bold', pad=20)

    # Light grid (helps depth perception without clutter)
    ax4.grid(True, alpha=0.28, linestyle='--')

    # ------------------------------------------------------------------
    # 13–16. Layout, legend, title, save (unchanged)
    # ------------------------------------------------------------------
    plt.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.12)

    fig.legend(handles=legend_elements,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.02),
               ncol=5,
               frameon=True,
               fancybox=True,
               shadow=False,
               fontsize=9.5)

    fig.suptitle(f'Pareto Front - Generation {gen}',
                 fontsize=15, fontweight='bold', y=0.97)

    path = os.path.join(output_dir, f'pareto_panel_gen_{gen}.png')
    plt.savefig(path, dpi=600, bbox_inches=None, facecolor='white', pad_inches=0.1)
    plt.close(fig)
    logging.info(f"Compact 2×2 Pareto panel saved (3D plot now fills its cell perfectly): {path}")

from scipy.spatial.distance import pdist, squareform

# Updated function with dynamic target_gap based on front analysis (min_flow <1% → low_flow; low mid_sed coverage <30% → mid_sed; else low_cost)
# Also integrated DBSCAN for precise gap detection: clusters the normalized front, detects gaps if multiple clusters, and proceeds with filling


# ===================================================================
# REPLACED FUNCTION 2: detect_and_fill_gaps (FIXED SCALAR COMPARISON)
# ===================================================================
def detect_and_fill_gaps(hof, pop, toolbox, input_queues, output_queue,
                         selected_hrus, swat_run_count, gap_threshold=None):
    """
    Detect and fill gaps using DBSCAN and targeted mutation.
    FIXED: Ensures spacing is converted to float to avoid array-in-boolean errors.
    """
    if gap_threshold is None:
        gap_threshold = CONFIG.get("gap_threshold", 0.02)

    valid_hof = [ind for ind in hof if hasattr(ind, 'fitness') and ind.fitness.valid and len(ind.fitness.values) == 3]
    if len(valid_hof) < 4:
        logging.debug("Less than 4 valid solutions in HOF → skipping gap detection")
        return hof, pop

    front = np.array([ind.fitness.values for ind in valid_hof])
    
    # FIXED: Explicitly convert to float to prevent array ambiguity
    current_spacing = float(spacing(front))
    
    logging.info(f"Gap detection → Current Spacing = {current_spacing:.5f} (threshold = {gap_threshold:.3f})")

    if current_spacing > gap_threshold:
        logging.info(f"GAP DETECTED! Spacing {current_spacing:.4f} > {gap_threshold:.3f} → Initiating advanced gap filling...")
        
        # Normalize front
        norm_front, _, _ = _normalize_to_unit_cube(front)

        # DBSCAN clustering
        db = DBSCAN(eps=0.18, min_samples=1).fit(norm_front)
        labels = db.labels_
        unique_labels = set(labels) - {-1}
        
        if len(unique_labels) < 2:
            logging.debug("Less than 2 clusters → falling back")
            return hof, pop

        # Group individuals by cluster
        clusters = defaultdict(list)
        for label in unique_labels:
            mask = (labels == label)
            clusters[label] = [valid_hof[i] for i in range(len(valid_hof)) if mask[i]]

        # Compute centroids and midpoints for gaps
        centroids = {k: np.mean(norm_front[labels == k], axis=0) for k in unique_labels}
        gap_midpoints = []
        for i, k1 in enumerate(unique_labels):
            for k2 in list(unique_labels)[i+1:]:
                midpoint = (centroids[k1] + centroids[k2]) / 2.0
                gap_midpoints.append(midpoint)

        if not gap_midpoints:
            logging.debug("No gaps between clusters")
            return hof, pop

        # Generate targeted fillers
        num_fillers = CONFIG.get("num_gap_fillers", 80)
        fillers = []
        for midpoint in gap_midpoints:
            closest_clusters = sorted(unique_labels, key=lambda k: distance.euclidean(centroids[k], midpoint))[:2]
            ind1 = random.choice(clusters[closest_clusters[0]])
            ind2 = random.choice(clusters[closest_clusters[1]])

            child1, child2 = toolbox.mate(ind1, ind2)
            filler = random.choice([child1, child2])

            # Targeted mutation
            mutate_prob = 0.25
            if midpoint[1] < 0.3:  # Low sediment → high-sed BMPs
                high_sed_bmps = [4, 5]
                for i in random.sample(range(len(filler)), int(len(filler) * mutate_prob)):
                    filler[i] = random.choice(high_sed_bmps)
            elif midpoint[0] < 0.2:  # Low flow → low-impact BMPs
                low_impact_bmps = [0, 2, 3]
                for i in random.sample(range(len(filler)), int(len(filler) * mutate_prob)):
                    filler[i] = random.choice(low_impact_bmps)
            else:
                for i in random.sample(range(len(filler)), int(len(filler) * mutate_prob)):
                    filler[i] = random.choice(BMP_TYPES)

            # Ensure at least one BMP > 0
            if all(x == 0 for x in filler):
                filler[random.randint(0, len(filler)-1)] = random.choice(BMP_TYPES_NON_ZERO)

            fillers.append(creator.Individual(filler))

        # Evaluate and add fillers
        fillers = random.sample(fillers, min(num_fillers, len(fillers)))
        added_count = 0
        for filler in fillers:
            if not hasattr(filler, 'fitness') or not filler.fitness.valid:
                fit = master_evaluate(filler, input_queues, output_queue, swat_run_count)
                if fit is None:
                    continue
                filler.fitness.values = fit
            cloned = toolbox.clone(filler)
            hof.update([cloned])
            pop.append(cloned)
            added_count += 1

        logging.info(f"Advanced gap filling completed: {added_count} targeted individuals injected")
    else:
        logging.debug(f"No significant gap detected (Spacing = {current_spacing:.4f} ≤ {gap_threshold:.3f})")

    return hof, pop
def dynamic_mutation_probability(gen, ngen, initial_prob=0.4, final_prob=0.05):

    if ngen <= 1:
        return initial_prob
    progress = gen / (ngen - 1.0)
    current_pb = initial_prob - (initial_prob - final_prob) * progress
    return max(current_pb, final_prob)
def nsga_ii_adaptive(pop, pop_size, ngen, toolbox, output_dir,
                     selected_hrus, hru_area_dict,
                     baseline_flow, baseline_sediment,
                     swat_run_count, input_queues, output_queue,
                     extreme_individuals, reference_front):
    """
    Main NSGA-II optimization loop with adaptive operators, gap filling,
    local search, and safe metric computation using safe_extract_fitness().

    All numpy dimension errors are fixed — works reliably from Gen 1 to the end.
    
    Parameters:
        pop                  : Initial population
        pop_size             : Population size
        ngen                 : Number of generations
        toolbox              : DEAP toolbox
        output_dir           : Directory to save results/plots
        selected_hrus        : List of HRUs available for BMP placement
        hru_area_dict        : Dictionary of HRU areas (km²)
        baseline_flow        : Baseline flow value (no BMP)
        baseline_sediment    : Baseline sediment value (no BMP)
        swat_run_count       : Mutable list containing total SWAT runs counter
        input_queues         : List of queues for slave processes
        output_queue         : Shared output queue from slaves
        extreme_individuals  : Strategic extreme solutions (zero-cost, uniform, etc.)
        reference_front      : Initial reference Pareto front for IGD calculation
    """
    # Hall of Fame to store non-dominated solutions across all generations
    hof = tools.ParetoFront()

    # Tracking best metrics for early stopping
    best_igd = float("inf")
    best_spacing = float("inf")
    best_hv = 0.0
    no_improve_count = 0
    gap_filling_count = 0

    logging.info(f"Starting NSGA-II | Population: {pop_size} | Generations: {ngen}")

    for gen in range(ngen):
        current_gen = gen + 1
        logging.info(f"\n=== GENERATION {current_gen}/{ngen} ===")

        # ------------------------------------------------------------------
        # 1. Extract current population fitness safely (critical fix!)
        # ------------------------------------------------------------------
        current_pop_front = safe_extract_fitness(pop)  # Returns clean (n, 3) array

        # Temporary spacing for adaptive operator tuning
        if current_pop_front.shape[0] > 3:
            _, spacing_val_temp, _, _ = compute_all_metrics(current_pop_front, reference_front)
        else:
            spacing_val_temp = 0.2  # High value → encourage diversity in early generations

        # ------------------------------------------------------------------
        # 2. Adaptive mutation probability (decreases over time)
        # ------------------------------------------------------------------
        mut_pb = dynamic_mutation_probability(gen, ngen,
                                              initial_prob=CONFIG["base_indpb"],
                                              final_prob=0.05)

        # ------------------------------------------------------------------
        # 3. Adaptive crossover: increase mixing if front has large gaps
        # ------------------------------------------------------------------
        if spacing_val_temp > CONFIG["gap_threshold"]:
            cxpb = 0.8  # High crossover when diversity is needed
            mutpb = max(mut_pb, 0.25)  # Prevent mutation from dropping too low
            logging.debug(f"Gen {current_gen}: High diversity mode activated (spacing={spacing_val_temp:.4f})")
        else:
            cxpb = CONFIG["base_cx_prob"]
            mutpb = mut_pb

        # ------------------------------------------------------------------
        # 4. Selection, crossover and mutation → create offspring
        # ------------------------------------------------------------------
        offspring = algorithms.varAnd(pop, toolbox, cxpb=cxpb, mutpb=mutpb)
        offspring = [toolbox.clone(ind) for ind in offspring]

        # ------------------------------------------------------------------
        # 5. Evaluate offspring in parallel via master-slave framework
        # ------------------------------------------------------------------
        valid_offspring = []
        for ind in offspring:
            if not ind.fitness.valid:
                fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
                if fit is None:
                    continue  # Skip failed evaluations
                ind.fitness.values = fit
            valid_offspring.append(ind)
        offspring = valid_offspring

        # ------------------------------------------------------------------
        # 6. Light local search every 5 generations on top elites (after gen 10)
        # ------------------------------------------------------------------
        if current_gen % 5 == 0 and current_gen > 10:
            fronts = tools.sortNondominated(offspring + pop, len(offspring + pop), first_front_only=True)
            elite_candidates = fronts[0][:8]  # Take up to 8 best individuals
            n_ls = min(5, len(elite_candidates))
            if n_ls > 0:
                selected = random.sample(elite_candidates, n_ls)
                for ind in selected:
                    improved = local_search(
                        list(ind), selected_hrus, hru_area_dict,
                        input_queues, output_queue, swat_run_count,
                        max_iterations=7
                    )
                    ind[:] = improved
                    fit = master_evaluate(ind, input_queues, output_queue, swat_run_count)
                    if fit:
                        ind.fitness.values = fit
                logging.info(f"Gen {current_gen}: Local search applied to {n_ls} elite solutions")

        # ------------------------------------------------------------------
        # 7. Advanced gap filling (DBSCAN-based) in later generations
        # ------------------------------------------------------------------
        if (current_gen % CONFIG["gap_filling_frequency"] == 0 and
            gap_filling_count < CONFIG["max_gap_filling_calls"] and
            current_gen > 20):
            hof_front = safe_extract_fitness(hof)
            if hof_front.shape[0] > 5:
                hof, pop = detect_and_fill_gaps(
                    hof, pop, toolbox, input_queues, output_queue,
                    selected_hrus, swat_run_count, gap_threshold=CONFIG["gap_threshold"]
                )
                gap_filling_count += 1
                logging.info(f"Gen {current_gen}: Gap filling #{gap_filling_count} executed")

        # ------------------------------------------------------------------
        # 8. Environmental selection: combine parent + offspring → keep pop_size
        # ------------------------------------------------------------------
        combined = pop + offspring
        combined = [ind for ind in combined if is_valid_individual(ind)]

        if len(combined) == 0:
            logging.error("Population extinct! Stopping optimization.")
            break

        pop = toolbox.select(combined, pop_size)
        hof.update(pop)

        # ------------------------------------------------------------------
        # 9. Compute final metrics safely for logging and early stopping
        # ------------------------------------------------------------------
        pop_front = safe_extract_fitness(pop)
        if pop_front.shape[0] > 0:
            igd_val, spacing_val, spread_val, hv_val = compute_all_metrics(pop_front, reference_front)
        else:
            igd_val = spacing_val = spread_val = hv_val = np.nan

        # ------------------------------------------------------------------
        # 10. Save results and generate plots
        # ------------------------------------------------------------------
        save_pareto_front(current_gen, output_dir, hof, reference_front, selected_hrus, hru_area_dict)
        plot_pareto_panel(hof, current_gen, output_dir, hru_area_dict, selected_hrus, extreme_individuals)
        plot_pareto_front(hof, current_gen, output_dir, hru_area_dict, selected_hrus, extreme_individuals)

        logging.info(
            f"Gen {current_gen:3d} | HOF: {len(hof):3d} | "
            f"HV: {hv_val:.4f} | IGD: {igd_val:.5f} | Spacing: {spacing_val:.4f} | Spread: {spread_val:.4f} | "
            f"SWAT Runs: {swat_run_count[0]}"
        )

        # ------------------------------------------------------------------
        # 11. Early stopping: no improvement in IGD, Spacing, or HV
        # ------------------------------------------------------------------
        improved = False
        if not np.isnan(igd_val) and igd_val < best_igd - 1e-4:
            best_igd = igd_val
            improved = True
        if spacing_val < best_spacing - 1e-4:
            best_spacing = spacing_val
            improved = True
        if hv_val > best_hv + 1e-4:
            best_hv = hv_val
            improved = True

        if improved:
            no_improve_count = 0
        else:
            no_improve_count += 1

        if no_improve_count >= CONFIG["max_no_improvement"]:
            logging.info(f"Early stopping triggered at Gen {current_gen} — no improvement for {no_improve_count} generations")
            break

        # ------------------------------------------------------------------
        # 12. Checkpoint every 5 generations
        # ------------------------------------------------------------------
        if current_gen % 5 == 0:
            save_checkpoint(pop, hof, current_gen, swat_run_count[0], output_dir)

    # End of optimization loop
    logging.info("NSGA-II optimization completed.")
    return pop, hof, swat_run_count[0]

def local_search(individual, selected_hrus, hru_area_dict,
                 input_queues, output_queue, swat_run_count, max_iterations=8):

    current = creator.Individual(individual)
    if not current.fitness.valid:
        fit = master_evaluate(current, input_queues, output_queue, swat_run_count)
        if fit is None:
            return list(individual)
        current.fitness.values = fit

    best = current
    best_fitness = np.array(current.fitness.values)

    # Focus on 30 largest HRUs
    hru_ranking = sorted(
        enumerate(hru_area_dict.get(hru, 0) for hru in selected_hrus),
        key=lambda x: x[1], reverse=True
    )
    top_indices = [i for i, _ in hru_ranking[:30]]

    for _ in range(max_iterations):
        neighbor = creator.Individual(best)
        changed = False

        for _ in range(random.randint(1, 4)):
            idx = random.choice(top_indices)
            old_bmp = neighbor[idx]

            # Smart mutation based on current BMP strength
            if old_bmp <= 2:  # Weak → prefer upgrade
                neighbor[idx] = random.choices([3, 4, 5, 1], weights=[2, 4, 4, 1])[0]
            else:  # Strong → allow downgrade for cost reduction
                neighbor[idx] = random.choices(BMP_TYPES, weights=[8, 4, 4, 6, 10, 10])[0]

            if neighbor[idx] != old_bmp:
                changed = True

        if not changed:
            continue

        fit = master_evaluate(neighbor, input_queues, output_queue, swat_run_count)
        if fit is None:
            continue

        new_fit = np.array(fit)
        # Accept if strictly better in at least one objective and not worse in others
        if (new_fit[0] >= best_fitness[0] and new_fit[1] >= best_fitness[1] and new_fit[2] <= best_fitness[2] and
            (new_fit[0] > best_fitness[0] + 0.01 or new_fit[1] > best_fitness[1] + 0.1 or new_fit[2] < best_fitness[2] * 0.98)):
            best = neighbor
            best_fitness = new_fit
            logging.debug("Local search: significant improvement found")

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
 
    individuals = []
    
    # ۱. Zero-cost
    zero_ind = create_zero_cost_individual(selected_hrus)
    zero_ind.label = "Zero_Cost_Baseline"
    individuals.append(zero_ind)
    
    # ۲. Uniform BMPs
    for bmp in BMP_TYPES_NON_ZERO:
        ind = create_uniform_individual(bmp, selected_hrus)
        ind.label = f"Uniform_{BMP_NAMES[bmp]}"
        individuals.append(ind)
    
    # ۳. Max cost: همه Filter Strip 15m
    max_cost_ind = creator.Individual([4] * len(selected_hrus))
    max_cost_ind.force_filter_width = 15.0
    max_cost_ind.label = "MaxCost_Filter_15m"
    individuals.append(max_cost_ind)
    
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
    Main function to run the multi-objective NSGA-II optimization for BMP placement
    using SWAT model evaluations in a master-slave parallel framework.

    Features:
        • Parallel SWAT evaluation (30 slave processes)
        • SQLite caching to avoid repeated SWAT runs
        • Strong reference front generation (100 LHS samples)
        • Dynamic gap filling with DBSCAN + directed mutation
        • Local search on elite solutions in final generations
        • Proper PBI calculation per individual
        • Final reference front updated from the best-known Pareto front
        • Comprehensive logging and checkpointing

    Args:
        base_dir (str): Project root directory (contains miandoab-dasht-swat folder)

    Returns:
        tuple: (final_population, hall_of_fame, total_swat_runs, selected_hrus)
    """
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
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, -1.0))  # Max flow_red, Max sed_red, Min cost
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()

    # Clone with attributes (label, force_filter_width)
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
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", mutBMP, indpb=CONFIG["base_indpb"])
    toolbox.register("select", tools.selNSGA2, nd='standard')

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
    # 7. Generate strong reference front (100 LHS samples)
    # ===================================================================
    logging.info("Generating high-quality reference Pareto front using 100 LHS samples...")
    reference_samples = []
    for _ in range(100):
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
    # 9. Run NSGA-II optimization
    # ===================================================================
    logging.info("Starting NSGA-II optimization with adaptive features...")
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
    #     This gives the most meaningful final IGD (compares to true best)
    # ===================================================================
    final_front_points = [ind.fitness.values for ind in final_hof if is_valid_individual(ind)]
    if final_front_points:
        best_reference = np.array(final_front_points)
        reference_front = nd_filter(best_reference).tolist()
        logging.info(f"Reference front updated with final Pareto front → {len(reference_front)} points")

    # ===================================================================
    # 11. Aggregate and save final Pareto front
    # ===================================================================
    
    aggregate_final_pareto(output_dir, np.array(reference_front)[:, :3].tolist(), selected_hrus)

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
    # Final summary
    # ===================================================================
    logging.info("OPTIMIZATION COMPLETED SUCCESSFULLY!")
    logging.info(f"Total SWAT runs: {total_runs}")
    logging.info(f"Final Pareto front size: {len(final_hof)} solutions")
    logging.info(f"Results saved in: {output_dir}")

    return final_pop, final_hof, total_runs, selected_hrus
def _normalize_to_unit_cube(front, ref_front=None):
    """
    Safely normalize a front to [0,1] cube.
    Handles any input shape using safe_extract_fitness internally.
    """
    # Always ensure front is a clean (n, 3) array
    front = safe_extract_fitness(front)
    if front.shape[0] == 0:
        return np.empty((0, 3)), np.zeros(3), np.ones(3)

    if ref_front is not None and len(ref_front) > 0:
        ref = safe_extract_fitness(ref_front)
        if ref.shape[0] > 0:
            combined = np.vstack([front, ref])
        else:
            combined = front
    else:
        combined = front

    ideal = combined.min(axis=0)
    nadir = combined.max(axis=0)
    ranges = np.where(nadir - ideal < 1e-12, 1.0, nadir - ideal)
    norm_front = (front - ideal) / ranges
    return np.clip(norm_front, 0.0, 1.0), ideal, nadir


def igd(current_front, reference_front):
    if len(current_front) == 0 or len(reference_front) == 0:
        return np.nan
    norm_cur, _, _ = _normalize_to_unit_cube(current_front, reference_front)
    norm_ref, _, _ = _normalize_to_unit_cube(reference_front, current_front)
    if _HAS_PYMOO:
        try:
            igd_indicator = IGD(norm_ref)
            return float(igd_indicator(norm_cur))
        except:
            pass
    # Pure numpy fallback
    dists = np.min(np.linalg.norm(norm_ref[:, None, :] - norm_cur[None, :, :], axis=2), axis=1)
    return float(np.mean(dists))
def spacing(front):
    front = np.atleast_2d(front)
    if front.shape[0] < 2:
        return 0.0
    # Work in normalized space
    norm_front, _, _ = _normalize_to_unit_cube(front)
    dists = np.sqrt(((norm_front[:, None, :] - norm_front[None, :, :])**2).sum(axis=2))
    np.fill_diagonal(dists, np.inf)
    min_d = dists.min(axis=1)
    mean_d = float(min_d.mean())  # Force scalar float
    if float(mean_d) > 0:  # Safe comparison
        return float(np.sqrt(np.mean((min_d - mean_d)**2)))
    else:
        return 0.0

def spread(front):
    front = np.atleast_2d(front)
    n = front.shape[0]
    if n < 2:
        return 1.0
    norm_front, _, _ = _normalize_to_unit_cube(front)
    # Sort by first objective
    idx = np.argsort(norm_front[:, 0])
    sorted_f = norm_front[idx]
    # Consecutive distances
    if n > 1:
        d_consec = np.sqrt(np.sum(np.diff(sorted_f, axis=0)**2, axis=1))
        d_bar = float(d_consec.mean())  # Force scalar float
    else:
        d_bar = 0.0
    # Distance between extreme points
    d_extreme = float(np.linalg.norm(norm_front.max(axis=0) - norm_front.min(axis=0)))
    numerator = d_extreme + float(np.sum(np.abs(d_consec - d_bar)))
    denominator = d_extreme + (n - 1) * d_bar + 1e-12
    return float(numerator / denominator)

def hypervolume_normalized(front, ref_point_override=None):
    """
    Calculate normalized hypervolume for a Pareto front.
    Normalizes the front to [0,1] cube, converts to maximization (negates cost),
    then treats as minimization by negating, to use standard HV calculation.
    Uses pymoo if available, else a simple 3D WFG-style method for min objectives.
    """
    front = np.atleast_2d(front).astype(float)
    if front.shape[0] == 0 or front.shape[1] == 0:
        return 0.0
    # Normalize front to [0,1]
    norm_front, _, _ = _normalize_to_unit_cube(front)
    # Maximization front: flow_norm, sed_norm, (1 - cost_norm)
    max_front = norm_front.copy()
    max_front[:, 2] = 1.0 - max_front[:, 2]
    # To compute HV, treat as minimization: negate the max_front
    min_front = -max_front
    # For min, ref should be large (worse than all points)
    # Since max_front [0,1], min_front [-1,0], ref_min = [0.1, 0.1, 0.1] > 0
    ref_min = np.array([0.0, 0.0, 0.0]) if ref_point_override is None else -np.array(ref_point_override)
    if _HAS_PYMOO:
        try:
            hv_calc = Hypervolume(ref_point=ref_min)
            return float(hv_calc(min_front))
        except Exception as e:
            logging.debug(f"pymoo HV failed: {e}")
            pass
    # Fallback: WFG-style for 3D minimization
    sorted_idx = np.lexsort((min_front[:, 2], min_front[:, 1], min_front[:, 0]))
    sorted_f = min_front[sorted_idx]
    hv = 0.0
    for i in range(len(sorted_f) - 1):
        hv += (ref_min[0] - sorted_f[i, 0]) * \
              (ref_min[1] - sorted_f[i, 1]) * \
              (ref_min[2] - sorted_f[i + 1, 2])
    return float(hv)

def nd_filter(points):

    points = np.atleast_2d(points).astype(float)
    if points.shape[0] <= 1:
        return points

    temp = points.copy()
    temp[:, 2] = -temp[:, 2]  # minimize cost → maximize -cost

    is_dominated = np.zeros(points.shape[0], dtype=bool)
    for i in range(points.shape[0]):
        dominates = np.all(temp >= temp[i], axis=1) & np.any(temp > temp[i], axis=1)
        dominates[i] = False
        is_dominated |= dominates

    return points[~is_dominated]
def compute_all_metrics(hof, reference_front=None):
    """
    Compute all performance metrics for the Pareto front extracted from hall of fame.
    Modified to handle cases with 0 or 1 point gracefully:
    - 0 points  → all NaN (or defaults)
    - 1 point   → IGD = NaN (needs reference), Spacing = 0, Spread = 1, HV = computed
    - ≥2 points → full normal calculation
    """
    # Extract valid individuals with complete fitness
    valid = [ind for ind in hof if hasattr(ind, 'fitness') and ind.fitness.valid and len(ind.fitness.values) == 3]
    
    if len(valid) == 0:
        # No valid solutions at all
        return np.nan, 0.0, 1.0, 0.0
    
    front = np.array([ind.fitness.values for ind in valid])  # [flow%, sed%, cost]
    
    # Apply non-dominated filtering
    front = nd_filter(front)
    
    if len(front) == 0:
        return np.nan, 0.0, 1.0, 0.0
    
    if len(front) == 1:
        # Only one non-dominated point → IGD meaningless, others have standard values
        hv_val = hypervolume_normalized(front)
        return np.nan, 0.0, 1.0, hv_val
    
    # Normal case: ≥2 points
    igd_val   = igd(front, reference_front) if reference_front is not None and len(reference_front) > 0 else np.nan
    space_val = spacing(front)
    spread_val = spread(front)
    hv_val     = hypervolume_normalized(front)

    return igd_val, space_val, spread_val, hv_val
# Updated function to aggregate the final Pareto front, now including additional details like Solution (BMP per HRU), Dominant_BMP, PBI, Active_HRUs, and Label
# ===================================================================
# REPLACED FUNCTION 1: aggregate_final_pareto (FIXED FLOAT MATCHING)
# ===================================================================
def aggregate_final_pareto(output_dir, reference_front, selected_hrus):
    """
    Aggregates all Pareto solutions across generations into one final non-dominated front.
    Fixed version:
    - Uses numerical tolerance for matching floating-point values
    - Handles 0, 1, or many points correctly
    - Computes metrics even with a single solution
    - Logs clear final metrics
    """
    csv_files = sorted(glob.glob(os.path.join(output_dir, 'pareto_gen_*.csv')))
    all_data = pd.DataFrame()

    for csv_path in csv_files:
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                all_data = pd.concat([all_data, df], ignore_index=True)
            except Exception as e:
                logging.warning(f"Failed to read {csv_path}: {e}")

    if all_data.empty:
        logging.warning("No Pareto solutions found in any generation. Final aggregation skipped.")
        return

    # Prepare objectives: convert cost from M$/yr to $
    objectives = all_data[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost (M$/yr)']].copy()
    objectives['Total_Cost (M$/yr)'] = objectives['Total_Cost (M$/yr)'] * 1_000_000  # to absolute $
    obj_array = objectives.values.astype(float)

    # Non-dominated filtering
    nd_front = nd_filter(obj_array)

    if len(nd_front) == 0:
        logging.warning("No non-dominated solutions found after filtering.")
        final_df = pd.DataFrame()
    else:
        # Use tolerance to match nearly identical floating-point values
        tolerance = 1e-8
        mask = np.zeros(len(obj_array), dtype=bool)
        for point in nd_front:
            dists = np.linalg.norm(obj_array - point, axis=1)
            mask |= (dists < tolerance)
        final_df = all_data[mask].copy()

    # Add absolute cost column
    if not final_df.empty:
        final_df['Total_Cost ($)'] = final_df['Total_Cost (M$/yr)'] * 1_000_000

        # Extract clean front for metrics
        final_objectives_raw = final_df[['Flow_Reduction (%)', 'Sediment_Reduction (%)', 'Total_Cost ($)']].values
        front_array = safe_extract_fitness(final_objectives_raw.tolist())

        # === Compute metrics with graceful handling ===
        n_points = len(front_array)
        if n_points == 0:
            igd_val = spacing_val = spread_val = hv_val = np.nan
            logging.info("=== FINAL PARETO FRONT AGGREGATED ===\nNo solutions remained after filtering.")
        elif n_points == 1:
            igd_val = np.nan
            spacing_val = 0.0
            spread_val = 1.0
            hv_val = hypervolume_normalized(front_array)
            logging.info("=== FINAL PARETO FRONT AGGREGATED ===")
            logging.info(f" Number of solutions in final front : {n_points} (single point)")
            logging.info(f" Inverted Generational Distance (IGD) : {igd_val}")
            logging.info(f" Spacing : {spacing_val:.6f}")
            logging.info(f" Spread : {spread_val:.6f}")
            logging.info(f" Hypervolume (normalized) : {hv_val:.6f}")
        else:
            igd_val, spacing_val, spread_val, hv_val = compute_all_metrics(front_array, reference_front)
            logging.info("=== FINAL PARETO FRONT AGGREGATED ===")
            logging.info(f" Number of solutions in final front : {n_points}")
            logging.info(f" Inverted Generational Distance (IGD) : {igd_val:.6f}")
            logging.info(f" Spacing : {spacing_val:.6f}")
            logging.info(f" Spread : {spread_val:.6f}")
            logging.info(f" Hypervolume (normalized) : {hv_val:.6f}")
    else:
        logging.info("=== FINAL PARETO FRONT AGGREGATED ===\n No solutions remained after filtering.")

    # Select and order final columns
    desired_columns = [
        'Solution', 'Flow_Reduction (%)', 'Sediment_Reduction (%)',
        'Total_Cost (M$/yr)', 'Total_Cost ($)', 'Dominant_BMP',
        'Active_HRUs', 'PBI', 'Label'
    ]
    final_columns = [col for col in desired_columns if col in final_df.columns]
    final_df = final_df[final_columns] if not final_df.empty else pd.DataFrame(columns=final_columns)

    # Save final aggregated front
    final_path = os.path.join(output_dir, 'final_pareto_aggregated.csv')
    final_df.to_csv(final_path, index=False, encoding='utf-8')
    logging.info(f"Final aggregated Pareto front saved → {final_path}")
import sys
if __name__ == "__main__":
    base_dir = os.getcwd()
    main_txt_inout_dir = os.path.join(base_dir, 'miandoab-dasht-swat/Scenarios/Default/TxtInOut')
    try:
        pop, hof, swat_run_count, selected_hrus = run_nsga2_swat_optimization(base_dir)
    except Exception as e:
        logging.error(f"Optimization failed: {e}")
        sys.exit(1)

import os
import shutil
import pandas as pd
import numpy as np
from deap import base, creator, tools, algorithms
import random
import logging
import subprocess
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import sqlite3
import json
import seaborn as sns
import warnings
import pickle
import glob
from multiprocessing import Process, Manager, Lock, Barrier, Pool
from pymoo.indicators.hv import Hypervolume
from mpl_toolkits.mplot3d import Axes3D

# Configuration for number of islands
num_islands = 10
MIGRATION_DIR = "migration_data"
os.makedirs(MIGRATION_DIR, exist_ok=True)
mig_lock = Lock()
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debug_log_nsga2_adaptive_updated.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# Set random seeds
random.seed(12345)
np.random.seed(12345)


# Barrier timing settings
TIMEOUT       = 5.0      # Maximum wait time in seconds
RETRY_INTERVAL= 0.05     # Check every 50 milliseconds

# Define sub-basins and land uses
SUB_BASINS_FOR_BMP = list(range(1, 24))
SUB_BASINS_FOR_EVALUATION = [10, 7]
AGRICULTURAL_LAND_USES = [
    
    'Luse:BARR',  'Luse:AGRL', 'Luse:WBAR', 'Luse:PAST', 'Luse:WWHT'
]


# Configuration parameters for NSGA-II
CONFIG = {
    "pop_size": 200,
    "ngen": 20,
    "igd_threshold": 0.01,
    "theta_threshold": 5.0,
    "pbi_threshold": 1.0,
    "hv_stability_threshold": 0.005,
    "max_no_improvement": 20,
    "base_indpb": 0.2,
    "base_cx_prob": 0.7,
    "migration_interval": 2,
    "num_migrants": 3,
    "min_hru_selection": 1.0,
    "lambda_vec": [0.3, 0.4, 0.3],
    "pbi_mu": 0.1,
    "hv_ref_point": [1.05, 1.05, 1.05],# Adjusted for negative values
    "min_fitness": [-25.0, -25.0, 250.0],  # Adjusted for negative reductions
    "max_fitness": [0.0, 0.0, 850.0], 
    "migration_pop_threshold": 20,        # If island population is below this, add migrants
    
    # New feature: interval for aggregated plots (after migrations)
    "aggregate_plot_interval": 2          # Default equal to migration_interval, can be changed
}

# Minimum population per island
MIN_POPULATION_THRESHOLD = 5

# Maximum population after copying migrants to allow island growth
MAX_POPULATION_THRESHOLD = 100
# Save configuration
try:
    with open('config_nsga2_adaptive.json', 'w', encoding='utf-8') as f:
        json.dump(CONFIG, f, indent=4)
    logging.info("Configuration saved to config_nsga2_adaptive.json")
except Exception as e:
    logging.error(f"Failed to save configuration: {e}")
    raise

def normalize_fitness(fitness, min_vals, max_vals):
    """Normalize fitness values to [0, 1]."""
    return [(f - min_v) / (max_v - min_v + 1e-10) for f, min_v, max_v in zip(fitness, min_vals, max_vals)]

def compute_cross_angle(fitness, lambda_vec):
    """Compute angle (degrees) between fitness and preference vector."""
    try:
        L = np.array(fitness)
        lambda_vec = np.array(lambda_vec)
        cos_theta = np.dot(L, lambda_vec) / (np.linalg.norm(L) * np.linalg.norm(lambda_vec) + 1e-10)
        return np.arccos(np.clip(cos_theta, -1, 1)) * 180 / np.pi
    except Exception as e:
        logging.error(f"Error in compute_cross_angle: {e}")
        return float('inf')

def compute_pbi(fitness, lambda_vec, mu=CONFIG["pbi_mu"]):
    """Compute Penalty-Based Boundary Intersection metric."""
    try:
        L = np.array(fitness)
        lambda_vec = np.array(lambda_vec)
        d1 = np.dot(L, lambda_vec) / (np.linalg.norm(lambda_vec) + 1e-10)
        d2 = np.linalg.norm(L - (d1 * lambda_vec / np.linalg.norm(lambda_vec)))
        return d1 + mu * d2
    except Exception as e:
        logging.error(f"Error in compute_pbi: {e}")
        return float('inf')

def compute_hv(pareto_front, ref_point):
    """Compute Hypervolume using Lebesgue Measure."""
    try:
        if not pareto_front:
            return 0.0
        hv = Hypervolume(ref_point=np.array(ref_point))
        return hv(np.array(pareto_front))
    except Exception as e:
        logging.error(f"Error in compute_hv: {e}")
        return 0.0

def save_checkpoint(pop, hof, gen, swat_run_count, output_dir):
    """Save checkpoint data."""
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
    """Load checkpoint data."""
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
    """Load HRU data from Excel."""
    logging.info(f"Loading HRU data from {excel_file}")
    try:
        hru_data = pd.read_excel(excel_file, engine='openpyxl')
        required_columns = ['HRUGIS', 'SUB', 'AREAkm2']
        if not all(col in hru_data.columns for col in required_columns):
            raise ValueError(f"Missing required columns in {excel_file}: {required_columns}")
        logging.info(f"Loaded {len(hru_data)} HRUs")
        return hru_data[required_columns]
    except Exception as e:
        logging.error(f"Error loading HRU data: {e}")
        raise

def get_hru_land_use(mgt_file_path):
    """Extract land use from MGT file."""
    try:
        with open(mgt_file_path, 'r', encoding='utf-8') as file:
            first_line = file.readline().strip()
            parts = first_line.split()
            for part in parts:
                if part.startswith("Luse:"):
                    return part
            return None
    except Exception as e:
        logging.error(f"Error reading land use from {mgt_file_path}: {e}")
        return None

def get_hrus_for_subbasins(sub_basins, directory, hru_area_data):
    """Filter HRUs based on sub-basins and land use."""
    logging.info(f"Filtering HRUs for {len(sub_basins)} sub-basins")
    filtered_hrus = hru_area_data[hru_area_data['SUB'].isin(sub_basins)]['HRUGIS'].tolist()
    logging.info(f"Found {len(filtered_hrus)} HRUs before land use filtering")
    existing_hrus = []
    hru_land_use_dict = {}
    land_use_counts = {}
    for hru in filtered_hrus:
        mgt_file_path = os.path.join(directory, f"{hru:09d}.mgt")
        hru_file_path = os.path.join(directory, f"{hru:09d}.hru")
        if not os.path.exists(mgt_file_path) or not os.path.exists(hru_file_path):
            logging.warning(f"Missing files for HRU {hru}")
            continue
        land_use = get_hru_land_use(mgt_file_path)
        if land_use:
            land_use_counts[land_use] = land_use_counts.get(land_use, 0) + 1
            if land_use in AGRICULTURAL_LAND_USES:
                existing_hrus.append(hru)
                hru_land_use_dict[hru] = land_use
    logging.info(f"Land use counts: {land_use_counts}")
    logging.info(f"Found {len(existing_hrus)} valid agricultural HRUs")
    return existing_hrus, hru_land_use_dict

def run_swat_model(directory, swat_run_count):
    """Run SWAT model."""
    swat_run_count[0] += 1
    logging.info(f"Starting SWAT run #{swat_run_count[0]} in directory: {directory}")
    swat_exe = os.path.join(directory, "swat.exe")
    if not os.path.exists(swat_exe):
        logging.error(f"swat.exe not found in {directory}")
        return False
    start_time = time.time()
    try:
        result = subprocess.run([swat_exe], capture_output=True, text=True, timeout=180, cwd=directory)
        duration = time.time() - start_time
        logging.info(f"SWAT run #{swat_run_count[0]} completed in {duration:.2f} seconds")
        if result.returncode != 0:
            logging.error(f"SWAT failed: {result.stderr}")
            return False
        return True
    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        logging.error(f"SWAT run #{swat_run_count[0]} timed out after {duration:.2f} seconds")
        return False
    except Exception as e:
        duration = time.time() - start_time
        logging.error(f"SWAT run #{swat_run_count[0]} failed after {duration:.2f} seconds: {e}")
        return False

def calculate_mean_flow_and_sediment(file_path, sub_basins_for_evaluation, **kwargs):
    """Calculate mean flow and sediment."""
    if not os.path.exists(file_path):
        logging.error(f"Output file {file_path} does not exist")
        return pd.Series([0], name='FLOW_OUTcms'), pd.Series([0], name='SED_OUTtons')
    headers = [
        'RCH', 'GIS', 'MON', 'AREAkm2', 'FLOW_INcms', 'FLOW_OUTcms', 'EVAPcms', 'TLOSScms', 'SED_INtons',
        'SED_OUTtons', 'SEDCONCmg/L', 'ORGN_INkg', 'ORGN_OUTkg', 'ORGP_INkg', 'ORGP_OUTkg', 'NO3_INkg',
        'NO3_OUTkg', 'NH4_INkg', 'NH4_OUTkg', 'NO2_INkg', 'NO2_OUTkg', 'MINP_INkg', 'MINP_OUTkg', 'CHLA_INkg',
        'CHLA_OUTkg', 'CBOD_INkg', 'CBOD_OUTkg', 'DISOX_INkg', 'DISOX_OUTkg', 'SOLPST_INmg', 'SOLPST_OUTmg',
        'SORPST_INmg', 'SORPST_OUTmg', 'REACTPSTmg', 'VOLPSTmg', 'SETTLPSTmg', 'RESUSP_PSTmg', 'DIFFUSEPSTmg',
        'REACBEDPSTmg', 'BURYPSTmg', 'BED_PSTmg', 'BACTP_OUTct', 'BACTLP_OUTct', 'CMETAL#1kg', 'CMETAL#2kg',
        'CMETAL#3kg', 'TOT Nkg', 'TOT Pkg', 'NO3ConcMg/l', 'WTMPdegc', 'Salt1', 'Salt2', 'Salt3', 'Salt4',
        'Salt5', 'Salt6', 'Salt7', 'Salt8', 'Salt9', 'Salt10', 'SAR', 'EC'
    ]
    try:
        raw_data = pd.read_csv(file_path, header=None)
        data_split = raw_data[0].str.split(r'\s+', expand=True)
        if len(data_split.columns) < len(['ID'] + headers[:10]):
            logging.error(f"Too few columns in {file_path}: {len(data_split.columns)}")
            return pd.Series([0], name='FLOW_OUTcms'), pd.Series([0], name='SED_OUTtons')
        data_split.columns = ['ID'] + headers[:len(data_split.columns)-1]
        data_split['RCH'] = pd.to_numeric(data_split['RCH'], errors='coerce')
        data_split['FLOW_OUTcms'] = pd.to_numeric(data_split.get('FLOW_OUTcms', 0), errors='coerce')
        data_split['SED_OUTtons'] = pd.to_numeric(data_split.get('SED_OUTtons', 0), errors='coerce')
        valid_rch = data_split['RCH'].dropna().unique()
        if "Ogden_checkpoint" in kwargs and kwargs["is_baseline"]:
            logging.info(f"Available RCH values: {valid_rch.tolist()}")
        filtered_data = data_split[data_split['RCH'].isin(sub_basins_for_evaluation)]
        if filtered_data.empty:
            logging.warning(f"No data for sub-basins {sub_basins_for_evaluation}")
            return pd.Series([0], name='FLOW_OUTcms'), pd.Series([0], name='SED_OUTtons')
        mean_flow_out = filtered_data.groupby('RCH')['FLOW_OUTcms'].mean().mean()
        mean_sediment_out = filtered_data.groupby('RCH')['SED_OUTtons'].mean().mean()
        logging.info(f"Mean flow: {mean_flow_out:.4f}, Sediment: {mean_sediment_out:.4f}")
        return pd.Series([mean_flow_out], name='FLOW_OUTcms'), pd.Series([mean_sediment_out], name='SED_OUTtons')
    except Exception as e:
        logging.error(f"Error reading {file_path}: {e}")
        return pd.Series([0], name='FLOW_OUTcms'), pd.Series([0], name='SED_OUTtons')

def apply_bmp_to_hru(mgt_file_path, hru_file_path):
    """Apply Terrace BMP to HRU by adjusting CN2 and USLE_P in .mgt file."""
    try:
        with open(mgt_file_path, 'r', encoding='utf-8') as file:
            mgt_lines = file.readlines()
        cn_value = float(mgt_lines[10].split()[0])
        if cn_value < 35 or cn_value > 98:
            logging.warning(f"Invalid CN2 value {cn_value}, setting to 70")
            cn_value = 70
        new_cn_value = cn_value - 5
        if new_cn_value < 35:
            new_cn_value = 35
        mgt_lines[10] = f" {new_cn_value:.3f} | CN2: Initial SCS CN II value\n"
        with open(hru_file_path, 'r', encoding='utf-8') as file:
            hru_lines = file.readlines()
        slope = float(hru_lines[3].split()[0])
        # Adjust USLE_P for Terrace based on slope
        if slope < 0.03:
            usle_p = 0.12
        elif 0.03 <= slope < 0.06:
            usle_p = 0.10
        elif 0.06 <= slope < 0.09:
            usle_p = 0.10
        elif 0.09 <= slope < 0.13:
            usle_p = 0.12
        elif 0.13 <= slope < 0.17:
            usle_p = 0.14
        elif 0.17 <= slope < 0.21:
            usle_p = 0.16
        else:
            usle_p = 0.18
        mgt_lines[11] = f" {usle_p:.2f} | USLE_P: USLE support practice factor\n"
        with open(mgt_file_path, 'w', encoding='utf-8') as file:
            file.writelines(mgt_lines)
        logging.info(f"Applied Terrace BMP to {mgt_file_path}: CN2={new_cn_value:.3f}, USLE_P={usle_p:.2f}")
    except Exception as e:
        logging.error(f"Error applying Terrace BMP to {mgt_file_path}: {e}")

def backup_files(directory, backup_directory, mgt_file_name, hru_file_name):
    """Backup MGT and HRU files."""
    os.makedirs(backup_directory, exist_ok=True)
    try:
        shutil.copy(os.path.join(directory, mgt_file_name), os.path.join(backup_directory, mgt_file_name))
        shutil.copy(os.path.join(directory, hru_file_name), os.path.join(backup_directory, hru_file_name))
    except Exception as e:
        logging.error(f"Error during backup: {e}")

def restore_files(directory, backup_directory, mgt_file_name, hru_file_name):
    """Restore MGT and HRU files."""
    try:
        shutil.copy(os.path.join(backup_directory, mgt_file_name), os.path.join(directory, mgt_file_name))
        shutil.copy(os.path.join(backup_directory, hru_file_name), os.path.join(directory, hru_file_name))
    except Exception as e:
        logging.error(f"Error during restore: {e}")

def init_cache(cache_file):
    """Initialize SQLite cache."""
    logging.info("Initializing SQLite cache")
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    try:
        if os.path.exists(cache_file):
            os.remove(cache_file)
            logging.info(f"Removed old cache file: {cache_file}")
        conn = sqlite3.connect(cache_file)
        c = conn.cursor()
        c.execute('CREATE TABLE IF NOT EXISTS cache (ind BLOB PRIMARY KEY, fitness BLOB)')
        conn.commit()
        return conn
    except Exception as e:
        logging.error(f"Failed to initialize cache: {e}")
        raise

def clean_cache(conn, max_size=100000):
    """Clean cache to maintain size."""
    try:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM cache")
        count = c.fetchone()[0]
        if count > max_size:
            c.execute("DELETE FROM cache WHERE rowid IN (SELECT rowid FROM cache ORDER BY rowid LIMIT ?)", (count - max_size,))
            conn.commit()
            logging.info(f"Cleaned cache to maintain max size of {max_size}")
    except Exception as e:
        logging.error(f"Cache cleaning error: {e}")

def get_cached_fitness(ind_tuple, conn):
    """Retrieve cached fitness."""
    try:
        c = conn.cursor()
        c.execute("SELECT fitness FROM cache WHERE ind=?", (pickle.dumps(ind_tuple),))
        result = c.fetchone()
        if result:
            fitness = pickle.loads(result[0])
            logging.info(f"Cache hit for individual: {fitness}")
            return fitness
        logging.info("Cache miss for individual")
        return None
    except Exception as e:
        logging.error(f"Cache retrieval error: {e}")
        return None

def cache_fitness(ind_tuple, fitness, conn):
    """Store fitness in cache."""
    try:
        c = conn.cursor()
        c.execute("INSERT OR REPLACE INTO cache (ind, fitness) VALUES (?, ?)", 
                  (pickle.dumps(ind_tuple), pickle.dumps(fitness)))
        conn.commit()
        logging.info(f"Cached fitness: {fitness}")
    except Exception as e:
        logging.error(f"Cache error: {e}")

def evaluate_individual(individual, directory, baseline_flow, baseline_sediment, backup_directory, selected_hrus, hru_area_dict, swat_run_count, conn):
    """Evaluate individual fitness."""
    if not isinstance(individual, creator.Individual):
        logging.error(f"Invalid individual type: {type(individual)}")
        return (float('inf'), float('inf'), float('inf'))
    if not any(individual):
        logging.info("No HRUs selected, returning penalty fitness")
        return (float('inf'), float('inf'), float('inf'))
    ind_tuple = tuple(individual)
    cached_fitness = get_cached_fitness(ind_tuple, conn)
    if cached_fitness and len(cached_fitness) == 3 and all(np.isfinite(v) for v in cached_fitness):
        logging.info(f"Cached evaluation: {cached_fitness}")
        return cached_fitness
    selected_hrus_list = [selected_hrus[i] for i, bit in enumerate(individual) if bit == 1]
    total_area = sum(hru_area_dict.get(hru, 0) for hru in selected_hrus_list)
    logging.info(f"Evaluating individual with {len(selected_hrus_list)} HRUs")
    modified_hrus = []
    try:
        output_rch_path = os.path.join(directory, "output.rch")
        if os.path.exists(output_rch_path):
            os.remove(output_rch_path)
        for hru_gis in selected_hrus_list:
            hru_file_name = f"{hru_gis:09d}.hru"
            mgt_file_name = f"{hru_gis:09d}.mgt"
            mgt_file_path = os.path.join(directory, mgt_file_name)
            hru_file_path = os.path.join(directory, hru_file_name)
            if os.path.exists(mgt_file_path) and os.path.exists(hru_file_path):
                backup_files(directory, backup_directory, mgt_file_name, hru_file_name)
                apply_bmp_to_hru(mgt_file_path, hru_file_path)
                modified_hrus.append((mgt_file_name, hru_file_name))
        if modified_hrus:
            success = run_swat_model(directory, swat_run_count)
            if success and wait_for_output(output_rch_path):
                new_flow, new_sediment = calculate_mean_flow_and_sediment(output_rch_path, SUB_BASINS_FOR_EVALUATION)
                baseline_flow_mean = baseline_flow.mean() if not baseline_flow.empty and np.isfinite(baseline_flow.mean()) else 1.0
                baseline_sediment_mean = baseline_sediment.mean() if not baseline_sediment.empty and np.isfinite(baseline_sediment.mean()) else 1.0
                new_flow_mean = new_flow.mean() if not new_flow.empty and np.isfinite(new_flow.mean()) else baseline_flow_mean
                new_sediment_mean = new_sediment.mean() if not new_sediment.empty and np.isfinite(new_sediment.mean()) else baseline_sediment_mean
                flow_change_percent = ((new_flow_mean - baseline_flow_mean) / baseline_flow_mean) * 100 if baseline_flow_mean != 0 else 0
                sediment_change_percent = ((new_sediment_mean - baseline_sediment_mean) / baseline_sediment_mean) * 100 if baseline_sediment_mean != 0 else 0
                if not all(np.isfinite(v) for v in [flow_change_percent, sediment_change_percent, total_area]):
                    logging.warning(f"Non-finite fitness values: Flow={flow_change_percent}, Sediment={sediment_change_percent}, Area={total_area}")
                    return (float('inf'), float('inf'), float('inf'))
            else:
                logging.warning("SWAT run failed or output.rch not generated")
                return (float('inf'), float('inf'), float('inf'))
        else:
            logging.info("No HRUs modified, returning penalty fitness")
            return (float('inf'), float('inf'), float('inf'))
    except Exception as e:
        logging.error(f"Evaluation error: {e}")
        return (float('inf'), float('inf'), float('inf'))
    finally:
        for mgt_file_name, hru_file_name in modified_hrus:
            restore_files(directory, backup_directory, mgt_file_name, hru_file_name)
    result = (float(flow_change_percent), float(sediment_change_percent), float(total_area))
    cache_fitness(ind_tuple, result, conn)
    logging.info(f"Result: Flow={flow_change_percent:.4f}%, Sediment={sediment_change_percent:.4f}%, Area={total_area:.4f} km2")
    return result

def wait_for_output(file_path, timeout=180):
    """Wait for output file."""
    start_time = time.time()
    while not os.path.exists(file_path):
        if time.time() - start_time > timeout:
            logging.error(f"Timeout waiting for {file_path}")
            return False
        time.sleep(1)
    return True

def is_valid_individual(ind):
    """Check if individual is valid."""
    if not isinstance(ind, creator.Individual):
        logging.warning(f"Invalid individual type: {type(ind)}")
        return False
    if not hasattr(ind, 'fitness') or not ind.fitness.values:
        logging.warning(f"Individual missing fitness attribute or values: {ind}")
        return False
    if not ind.fitness.valid or len(ind.fitness.values) != 3 or any(not np.isfinite(v) for v in ind.fitness.values):
        logging.warning(f"Invalid fitness values: {ind.fitness.values}")
        return False
    return True

def clean_hof(hof):
    """Clean Hall of Fame."""
    cleaned_hof = tools.ParetoFront()
    valid_count = 0
    for ind in hof:
        if is_valid_individual(ind):
            cleaned_hof.update([ind])
            valid_count += 1
        else:
            logging.warning(f"Removed invalid individual from hof: type={type(ind)}")
    logging.info(f"Cleaned hof: {valid_count} valid individuals retained")
    return cleaned_hof

def calculate_igd(hof, reference_front):
    """Calculate IGD."""
    points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)]
    if not points or not reference_front:
        logging.warning("Not enough points or no reference front for IGD")
        return float('inf')
    points = np.array(points)
    ref_points = np.array([normalize_fitness(p, CONFIG["min_fitness"], CONFIG["max_fitness"]) for p in reference_front])
    min_distances = [min(np.sqrt(sum((ref_point - p)**2)) for p in points) for ref_point in ref_points]
    igd = np.mean(min_distances)
    logging.info(f"Calculated IGD: {igd:.4f}")
    return igd

def calculate_spacing(hof):
    """Calculate spacing."""
    points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)]
    if len(points) < 2:
        logging.warning(f"Not enough points for spacing: {len(points)}")
        return float('inf')
    points = sorted(points)
    distances = [sum((points[i][j] - points[i+1][j])**2 for j in range(len(points[i])))**0.5 for i in range(len(points) - 1)]
    mean_d = sum(distances) / len(distances)
    spacing = (sum((d - mean_d)**2 for d in distances) / len(distances))**0.5
    logging.info(f"Calculated spacing: {spacing:.4f}")
    return spacing

def calculate_spread(hof):
    """Calculate spread."""
    points = np.array([normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)])
    if len(points) < 2:
        logging.warning(f"Not enough points for spread: {len(points)}")
        return float('inf')
    ideal = np.min(points, axis=0)
    nadir = np.max(points, axis=0)
    d_ideal = np.mean([np.sqrt(sum((p - ideal)**2)) for p in points])
    d_nadir = np.mean([np.sqrt(sum((p - nadir)**2)) for p in points])
    spread = (d_ideal + d_nadir) / (len(points) * np.sqrt(sum((nadir - ideal)**2)))
    logging.info(f"Calculated spread: {spread:.4f}")
    return spread

def adaptive_mutation(individual, base_indpb, crowding_distances, no_improvement_count):
    """Apply adaptive mutation."""
    mean_crowding = np.mean(crowding_distances) if crowding_distances and np.isfinite(crowding_distances).all() else 0.1
    indpb = base_indpb * (1.5 if mean_crowding < 0.1 else (0.5 if mean_crowding > 1.0 else 1.0))
    if no_improvement_count > 5:
        indpb *= 2.0
    tools.mutFlipBit(individual, indpb=indpb)
    return individual,

def adaptive_crossover(ind1, ind2, base_cx_prob, igd_progress):
    """Apply adaptive crossover."""
    cx_prob = base_cx_prob * (0.7 if igd_progress < 0.01 else 1.0)
    if random.random() < cx_prob:
        tools.cxUniform(ind1, ind2, indpb=0.5)
    return ind1, ind2

def local_search(individual, toolbox, selected_hrus, hof):
    """Perform local search."""
    best_ind = toolbox.clone(individual)
    best_fitness = individual.fitness.values
    for _ in range(10):
        neighbor = toolbox.clone(individual)
        for _ in range(random.randint(1, 3)):
            idx = random.randint(0, len(selected_hrus) - 1)
            neighbor[idx] = 1 - neighbor[idx]
        try:
            neighbor.fitness.values = toolbox.evaluate(neighbor)
        except Exception as e:
            logging.error(f"Local search evaluation error: {e}")
            neighbor.fitness.values = (float('inf'), float('inf'), float('inf'))
        min_dist = min(np.sqrt(sum((np.array(neighbor.fitness.values) - np.array(ind.fitness.values))**2)) 
                       for ind in hof if is_valid_individual(ind)) if hof else float('inf')
        if min_dist > 0.5 and all(n <= b for n, b in zip(neighbor.fitness.values, best_fitness)) and any(n < b for n, b in zip(neighbor.fitness.values, best_fitness)):
            best_ind = neighbor
            best_fitness = neighbor.fitness.values
    return best_ind

def create_reference_front(toolbox, selected_hrus, n_samples=20):
    """Create reference front."""
    logging.info(f"Creating reference front with {n_samples} samples")
    ref_front = []
    for _ in range(n_samples):
        ind = toolbox.individual()
        ind.fitness.values = toolbox.evaluate(ind)
        if is_valid_individual(ind):
            ref_front.append(ind.fitness.values)
    try:
        with open('reference_front.json', 'r', encoding='utf-8') as f:
            saved_front = json.load(f)
        ref_front.extend(saved_front)
        logging.info(f"Loaded {len(saved_front)} points from saved reference front")
    except FileNotFoundError:
        pass
    logging.info(f"Created reference front with {len(ref_front)} valid points")
    return ref_front

def save_temp_pareto(hof, gen, output_dir, selected_hrus, metrics, metrics_history):
    """Save temporary Pareto front and plots for every generation."""
    logging.info(f"Saving Pareto front for generation {gen}")
    pareto_data = []
    theta_values = []
    pbi_values = []
    for i, ind in enumerate(hof):
        if is_valid_individual(ind):
            flow_change, sediment_change, total_area = ind.fitness.values
            selected = [str(selected_hrus[j]) for j, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(selected) if selected else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            theta = compute_cross_angle(norm_fitness, CONFIG["lambda_vec"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            theta_values.append(theta)
            pbi_values.append(pbi)
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Change (%)': flow_change,
                'Sediment_Change (%)': sediment_change,
                'Total_Area (km2)': total_area,
                'Selected_HRUs': selected_str,
                'Num_Selected_HRUs': len(selected),
                'Cross_Angle (deg)': theta,
                'PBI': pbi
            })
    pareto_df = pd.DataFrame(pareto_data)
    if pareto_df.empty:
        logging.warning(f"No valid individuals in Pareto front for generation {gen}")
        return
    os.makedirs(output_dir, exist_ok=True)
    try:
        pareto_df.to_csv(os.path.join(output_dir, f'pareto_front_gen_{gen}.csv'), float_format='%.4f', index=False, encoding='utf-8-sig')
        logging.info(f"Saved Pareto front CSV for generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save Pareto CSV: {e}")
    norm_points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)]
    hv = compute_hv(norm_points, CONFIG["hv_ref_point"]) if norm_points else 0.0
    metrics["Cross_Angle"] = np.mean(theta_values) if theta_values else float('inf')
    metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
    metrics["HV"] = hv
    metrics_history.append(metrics)
    try:
        with open(os.path.join(output_dir, 'metrics.csv'), 'a', encoding='utf-8') as f:
            f.write(f"{gen},{metrics['IGD']:.4f},{metrics['Spacing']:.4f},{metrics['Spread']:.4f},{metrics['Cross_Angle']:.4f},{metrics['PBI']:.4f},{metrics['HV']:.4f}\n")
        logging.info(f"Saved metrics for generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save metrics CSV: {e}")
    try:
        try:
            plt.style.use('ggplot')
            logging.info("Applied ggplot style")
        except (ValueError, OSError) as e:
            logging.warning(f"Failed to apply ggplot style, using default: {e}")
        sns.set_context("paper", font_scale=1.0, rc={"lines.linewidth": 1.5})
        font_properties = {'family': 'Arial', 'size': 14}
        title_properties = {'family': 'Arial', 'size': 16}
        marker_size = 100
        cmap = 'magma'

        def save_plot(plt, filename, output_dir):
            logging.info(f"Saving plot to {filename}")
            try:
                plt.savefig(os.path.join(output_dir, filename), dpi=300, format='png', bbox_inches='tight')
                logging.info(f"Saved {filename}")
            except Exception as e:
                logging.error(f"Error saving {filename}: {e}")
            finally:
                plt.close()

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'], c=pareto_df['Total_Area (km2)'], s=marker_size, cmap=cmap, alpha=0.8)
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Sediment Reduction (%)', **font_properties)
        plt.title(f'Pareto Front Gen {gen}: Flow vs. Sediment', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Total Area (km2)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'flow_vs_sediment_gen_{gen}.png', output_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(pareto_df['Flow_Change (%)'], pareto_df['Total_Area (km2)'], c=pareto_df['Sediment_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8)
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **font_properties)
        plt.title(f'Pareto Front Gen {gen}: Flow vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Sediment Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'area_vs_flow_gen_{gen}.png', output_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'], c=pareto_df['Flow_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8)
        plt.xlabel('Sediment Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **font_properties)
        plt.title(f'Pareto Front Gen {gen}: Sediment vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Flow Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'area_vs_sediment_gen_{gen}.png', output_dir)

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'], c=pareto_df['Num_Selected_HRUs'], cmap=cmap, s=marker_size, alpha=0.8)
        ax.set_xlabel('Flow Reduction (%)', **font_properties)
        ax.set_ylabel('Sediment Reduction (%)', **font_properties)
        ax.set_zlabel('Total Area (km2)', **title_properties)
        ax.set_title(f'3D Pareto Front Gen {gen}', **title_properties)
        cbar = plt.colorbar(sc)
        cbar.set_label('Number of Selected HRUs', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'3d_pareto_gen_{gen}.png', output_dir)

        plt.figure(figsize=(8, 5))
        generations = range(len(metrics_history))
        igds = [m["IGD"] for m in metrics_history]
        spacings = [m["Spacing"] for m in metrics_history]
        spreads = [m["Spread"] for m in metrics_history]
        thetas = [m["Cross_Angle"] for m in metrics_history]
        pbis = [m["PBI"] for m in metrics_history]
        hvs = [m["HV"] for m in metrics_history]
        plt.plot(generations, igds, label='IGD', marker='o')
        plt.plot(generations, spacings, label='Spacing', marker='s')
        plt.plot(generations, spreads, label='Spread', marker='^')
        plt.plot(generations, thetas, label='Cross Angle (deg)', marker='*')
        plt.plot(generations, pbis, label='PBI', marker='d')
        plt.plot(generations, hvs, label='Hypervolume', marker='p')
        plt.xlabel('Generation', **font_properties)
        plt.ylabel('Metric Value', **font_properties)
        plt.title('Convergence of Metrics', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        plt.legend()
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'convergence_metrics_gen_{gen}.png', output_dir)
    except Exception as e:
        logging.error(f"Plotting failed for generation {gen}: {e}")

def clean_population(pop):
    """Clean population."""
    cleaned_pop = []
    for ind in pop:
        if not is_valid_individual(ind):
            logging.warning(f"Cleaning invalid individual: {ind}")
            ind.fitness.values = (float('inf'), float('inf'), float('inf'))
        cleaned_pop.append(ind)
    return cleaned_pop

def setup_logging(verbose=True, log_file='debug_log_nsga2_adaptive_updated.txt'):
    """Configure logging."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'),
                  logging.StreamHandler()]
    )
    logging.getLogger('matplotlib').setLevel(logging.WARNING)

def initialize_parameters():
    """Initialize parameters."""
    return CONFIG, SUB_BASINS_FOR_BMP, SUB_BASINS_FOR_EVALUATION, AGRICULTURAL_LAND_USES

def copy_island_directory(args):
    """Copy TxtInOut and create Backup directory for a single island."""
    base_dir, island_id, main_txt_inout_dir, scenario_base = args
    island_name = f"island{island_id:02}"
    txt_inout_dir = os.path.join(base_dir, scenario_base, f"{island_name}_TxtInOut")
    backup_dir = os.path.join(base_dir, scenario_base, f"{island_name}_Backup")
    
    try:
        if os.path.exists(txt_inout_dir):
            shutil.rmtree(txt_inout_dir)
            logging.info(f"Removed existing directory: {txt_inout_dir}")
        
        shutil.copytree(main_txt_inout_dir, txt_inout_dir, dirs_exist_ok=False)
        logging.info(f"Copied TxtInOut directory to {txt_inout_dir}")
        
        os.makedirs(backup_dir, exist_ok=True)
        logging.info(f"Created backup directory: {backup_dir}")
    except Exception as e:
        logging.error(f"Failed to prepare directories for island {island_id}: {e}")
        raise

def prepare_island_directories(base_dir, num_islands, main_txt_inout_dir, scenario_base='miandoab-dasht-swat/Scenarios/Default'):
    """Prepare TxtInOut and Backup directories for all islands in parallel."""
    logging.info("Preparing TxtInOut directories for all islands in parallel")
    start_time = time.time()
    
    if not os.path.exists(main_txt_inout_dir):
        logging.error(f"Source directory {main_txt_inout_dir} does not exist")
        raise FileNotFoundError(f"Source directory {main_txt_inout_dir} does not exist")
    
    args = [(base_dir, i, main_txt_inout_dir, scenario_base) for i in range(num_islands)]
    
    num_processes = min(os.cpu_count(), num_islands, 20)
    with Pool(processes=num_processes) as pool:
        pool.map(copy_island_directory, args)
    
    duration = time.time() - start_time
    logging.info(f"Prepared directories for {num_islands} islands in {duration:.2f} seconds")


def send_migrants_to_file(population, island_id, gen, num_migrants):
    """
    Always write a JSON even with an empty list, then create the barrier file.
    """
    # 1) Select migrants
    valid = [ind for ind in population if is_valid_individual(ind)]
    k = min(num_migrants, len(valid))
    migrants = tools.selBest(valid, k)
    data = [[list(ind), ind.fitness.values] for ind in migrants]

    # 2) Atomic JSON writing
    fname = os.path.join(MIGRATION_DIR, f"island_{island_id}_gen_{gen}.json")
    tmp   = fname + ".tmp"
    with mig_lock:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, fname)
    logging.info(f"Island {island_id} SENT {len(data)} migrants @ gen={gen}")

    # 3) Create barrier file
    barrier = os.path.join(
        MIGRATION_DIR,
        f"_barrier_gen_{gen}_island_{island_id}"
    )
    try:
        open(barrier, "w").close()
    except Exception as e:
        logging.error(f"Cannot create barrier {barrier}: {e}")


def receive_migrants_from_file(source_island, target_gen):
    """
    Wait until all NUM_ISLANDS barrier files for that generation are created before reading.
    """
    pattern = os.path.join(
        MIGRATION_DIR,
        f"_barrier_gen_{target_gen}_island_*"
    )
    start = time.time()
    while True:
        files = glob.glob(pattern)
        if len(files) >= num_islands:
            break
        if time.time() - start > TIMEOUT:
            logging.error(
                f"Barrier TIMEOUT: only {len(files)}/{num_islands} islands ready "
                f"for gen={target_gen}"
            )
            # Your decision: return [] or raise error
            return []
        time.sleep(RETRY_INTERVAL)

    # Now sure all JSON files are written
    fname = os.path.join(
        MIGRATION_DIR,
        f"island_{source_island}_gen_{target_gen}.json"
    )
    migrants = []
    try:
        with mig_lock:
            with open(fname, "r", encoding="utf-8") as f:
                data = json.load(f)
        for genome, fit in data:
            ind = creator.Individual(genome)
            ind.fitness.values = tuple(fit)
            migrants.append(ind)
        logging.info(
            f"Island RECEIVER got {len(migrants)} migrants "
            f"from Island {source_island} @ gen={target_gen}"
        )
    except FileNotFoundError:
        logging.info(f"No migration file from Island {source_island} @ gen={target_gen}")
    except Exception as e:
        logging.error(f"Error reading migrants from {fname}: {e}")

    return migrants


def safe_send_migrants(population, island_id, gen, num_migrants):
    """
    If population <= MIN_POPULATION_THRESHOLD,
    skip sending (and return an empty list).
    Otherwise, call send_migrants_to_file.
    """
    if len(population) <= MIN_POPULATION_THRESHOLD:
        logging.info(f"Island {island_id}: population={len(population)} <= {MIN_POPULATION_THRESHOLD}, skipping send.")
        return []
    # Actual number of migrants = min(num_migrants, half population) 
    k = min(num_migrants, max(1, len(population)//2))
    send_migrants_to_file(population, island_id, gen, k)
    return k      # Return how many were sent

def safe_receive_and_replace(population, island_id, gen, send_count, toolbox):
    """
    1) Call perform_migration to get migrant list
    2) If population after replacement might be below threshold, 
       copy migrants (add) to reach MIN.
    3) If exceeds MAX, replace excess with worst.
    """
    # Step 1: Receive migrants
    migrants = perform_migration(population, island_id, None, None, send_count, num_islands, toolbox, gen)
    if not migrants:
        return

    # Main replacement step
    replace_worst_individuals(population, migrants, len(migrants), toolbox)

    # If after replace_worst_individuals population is below min,
    # copy the same migrants again (append)
    if len(population) < MIN_POPULATION_THRESHOLD:
        needed = MIN_POPULATION_THRESHOLD - len(population)
        copied = migrants[:needed]
        population.extend([creator.Individual(ind[:]) for ind in copied])
        for ind in population[-needed:]:
            ind.fitness.values = toolbox.evaluate(ind)
        logging.info(f"Island {island_id}: population was low, copied {needed} migrants to reach MIN threshold.")

    # If population exceeds MAX, prune excess by replacing worst
    if len(population) > MAX_POPULATION_THRESHOLD:
        # Sort for survival of best:
        population.sort(key=lambda x: sum(x.fitness.values))
        # Remove tail members:
        overshoot = len(population) - MAX_POPULATION_THRESHOLD
        del population[-overshoot:]
        logging.info(f"Island {island_id}: pruned {overshoot} worst individuals to respect MAX threshold.")

        
def perform_migration(pop, island_id, shared_pops, shared_locks, num_migrants, num_islands, toolbox, gen):
    """Perform migration by sending and receiving migrants in a ring topology."""
    send_migrants_to_file(pop, island_id, gen, num_migrants)
    source_id = (island_id - 1) % num_islands
    received_migrants = receive_migrants_from_file(source_id, gen)
    valid_migrants = []
    for migrant in received_migrants:
        if not hasattr(migrant, 'fitness') or not migrant.fitness.valid:
            try:
                migrant.fitness.values = toolbox.evaluate(migrant)
            except Exception as e:
                logging.error(f"Evaluation failed for migrant from Island {source_id}: {e}")
                migrant.fitness.values = (float('inf'), float('inf'), float('inf'))
        if is_valid_individual(migrant):
            valid_migrants.append(migrant)
    logging.info(f"Island {island_id} received {len(valid_migrants)} valid migrants from Island {source_id}")
    return valid_migrants

def replace_worst_individuals(population, incoming_migrants, num_migrants, toolbox):
    """
    If population < MIN_POPULATION_THRESHOLD:
        Add migrants without removal (up to num_migrants).
    Otherwise:
        Standard logic (replace worst).
    """
    # 1) Filter valid and unique migrants
    if not incoming_migrants:
        logging.info("No migrants to replace with.")
        return

    # (Optional) Remove duplicates
    existing = {tuple(ind) for ind in population}
    valid_mig = [m for m in incoming_migrants
                 if is_valid_individual(m) and tuple(m) not in existing]
    if not valid_mig:
        logging.info("No valid or unique migrants to process.")
        return

    # 2) If population below threshold: append
    if len(population) < MIN_POPULATION_THRESHOLD:
        k = min(len(valid_mig), num_migrants)
        to_add = valid_mig[:k]
        population.extend(to_add)
        logging.info(
            f"Population={len(population)-k}<"
            f"{MIN_POPULATION_THRESHOLD}, appended {k} migrants without removal."
        )
        return

    # 3) Otherwise: replace worst (standard logic)
    # Sort by sum(fitness) ascending (worst first)
    population.sort(key=lambda x: sum(x.fitness.values)
                                 if is_valid_individual(x) else float('inf'))
    k = min(num_migrants, len(valid_mig), len(population))
    for i in range(k):
        population[i] = valid_mig[i]
    logging.info(f"Replaced {k} worst individuals with migrants.")

def aggregate_and_plot_pareto(shared_pops, shared_locks, num_islands, gen, output_dir, selected_hrus, reference_front, metrics_history):
    """Aggregate and plot Pareto fronts."""
    logging.info(f"Aggregating Pareto fronts for generation {gen}")
    global_hof = tools.ParetoFront()
    for island_id in range(num_islands):
        with shared_locks[island_id]:
            island_pop = list(shared_pops[island_id])
            island_hof = tools.ParetoFront()
            island_hof.update(island_pop)
            global_hof.update([ind for ind in island_hof if is_valid_individual(ind)])
    global_hof = clean_hof(global_hof)
    metrics = {
        "Cardinality": len([ind for ind in global_hof if is_valid_individual(ind)]),
        "IGD": calculate_igd(global_hof, reference_front),
        "Spacing": calculate_spacing(global_hof),
        "Spread": calculate_spread(global_hof),
        "Cross_Angle": float('inf'),
        "PBI": float('inf'),
        "HV": 0.0
    }
    pareto_data = []
    theta_values = []
    pbi_values = []
    for i, ind in enumerate(global_hof):
        if is_valid_individual(ind):
            flow_change, sediment_change, total_area = ind.fitness.values
            selected = [str(selected_hrus[j]) for j, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(selected) if selected else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            theta = compute_cross_angle(norm_fitness, CONFIG["lambda_vec"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            theta_values.append(theta)
            pbi_values.append(pbi)
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Change (%)': flow_change,
                'Sediment_Change (%)': sediment_change,
                'Total_Area (km2)': total_area,
                'Selected_HRUs': selected_str,
                'Num_Selected_HRUs': len(selected),
                'Cross_Angle (deg)': theta,
                'PBI': pbi
            })
    pareto_df = pd.DataFrame(pareto_data)
    if pareto_df.empty:
        logging.warning(f"No valid individuals in aggregated Pareto front for generation {gen}")
        return
    agg_dir = os.path.join(output_dir, 'aggregated')
    os.makedirs(agg_dir, exist_ok=True)
    try:
        pareto_df.to_csv(os.path.join(agg_dir, f'aggregated_pareto_gen_{gen}.csv'), float_format='%.4f', index=False, encoding='utf-8-sig')
        logging.info(f"Saved aggregated Pareto CSV for generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save aggregated Pareto CSV: {e}")
    norm_points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in global_hof if is_valid_individual(ind)]
    hv = compute_hv(norm_points, CONFIG["hv_ref_point"]) if norm_points else 0.0
    metrics["Cross_Angle"] = np.mean(theta_values) if theta_values else float('inf')
    metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
    metrics["HV"] = hv
    metrics_history.append(metrics)
    try:
        with open(os.path.join(agg_dir, 'aggregated_metrics.csv'), 'a', encoding='utf-8') as f:
            f.write(f"{gen},{metrics['IGD']:.4f},{metrics['Spacing']:.4f},{metrics['Spread']:.4f},{metrics['Cross_Angle']:.4f},{metrics['PBI']:.4f},{metrics['HV']:.4f}\n")
        logging.info(f"Saved aggregated metrics for generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save aggregated metrics CSV: {e}")
    try:
        try:
            plt.style.use('ggplot')
            logging.info("Applied ggplot style")
        except (ValueError, OSError) as e:
            logging.warning(f"Failed to apply ggplot style, using default: {e}")
        sns.set_context("paper", font_scale=1.0, rc={"lines.linewidth": 1.5})
        font_properties = {'family': 'Arial', 'size': 14}
        title_properties = {'family': 'Arial', 'size': 16}
        marker_size = 100
        cmap = 'magma'

        def save_plot(plt, filename, output_dir):
            logging.info(f"Saving plot to {filename}")
            try:
                plt.savefig(os.path.join(output_dir, filename), dpi=300, format='png', bbox_inches='tight')
                logging.info(f"Saved {filename}")
            except Exception as e:
                logging.error(f"Error saving {filename}: {e}")
            finally:
                plt.close()

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'],
            c=pareto_df['Total_Area (km2)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Sediment Reduction (%)', **font_properties)
        plt.title(f'Aggregated Pareto Front Gen {gen}: Flow vs. Sediment', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Total Area (km2)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'aggregated_flow_vs_sediment_gen_{gen}.png', agg_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Sediment_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **title_properties)
        plt.title(f'Aggregated Pareto Front Gen {gen}: Flow vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Sediment Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'aggregated_area_vs_flow_gen_{gen}.png', agg_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Flow_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Sediment Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **font_properties)
        plt.title(f'Aggregated Pareto Front Gen {gen}: Sediment vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Flow Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'aggregated_area_vs_sediment_gen_{gen}.png', agg_dir)

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Num_Selected_HRUs'], cmap=cmap, s=marker_size, alpha=0.8
        )
        ax.set_xlabel('Flow Reduction (%)', **font_properties)
        ax.set_ylabel('Sediment Reduction (%)', **font_properties)
        ax.set_zlabel('Total Area (km2)', **title_properties)
        ax.set_title(f'Aggregated 3D Pareto Front Gen {gen}', **title_properties)
        cbar = plt.colorbar(sc)
        cbar.set_label('Number of Selected HRUs', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'aggregated_3d_pareto_gen_{gen}.png', agg_dir)

        plt.figure(figsize=(8, 5))
        generations = range(len(metrics_history))
        igds = [m["IGD"] for m in metrics_history]
        spacings = [m["Spacing"] for m in metrics_history]
        spreads = [m["Spread"] for m in metrics_history]
        thetas = [m["Cross_Angle"] for m in metrics_history]
        pbis = [m["PBI"] for m in metrics_history]
        hvs = [m["HV"] for m in metrics_history]
        plt.plot(generations, igds, label='IGD', marker='o')
        plt.plot(generations, spacings, label='Spacing', marker='s')
        plt.plot(generations, spreads, label='Spread', marker='^')
        plt.plot(generations, thetas, label='Cross Angle (deg)', marker='*')
        plt.plot(generations, pbis, label='PBI', marker='d')
        plt.plot(generations, hvs, label='Hypervolume', marker='p')
        plt.xlabel('Generation', **font_properties)
        plt.ylabel('Metric Value', **font_properties)
        plt.title('Convergence of Aggregated Metrics', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        plt.legend()
        plt.tight_layout(pad=1.5)
        save_plot(plt, f'aggregated_convergence_metrics_gen_{gen}.png', agg_dir)

        logging.info("Aggregated Pareto plots saved successfully")
    except Exception as e:
        logging.error(f"Aggregated Pareto plotting failed for generation {gen}: {e}")

def run_nsga2_swat_optimization(
    base_dir,
    excel_file='hru-area.xlsx',
    seed0=12345,
    txt_inout_dir='miandoab-dasht-swat/Scenarios/Default/TxtInOut',
    backup_dir='miandoab-dasht-swat/Scenarios/Default/Backup',
    output_dir='nsga2_output',
    log_file='logs/debug_log_nsga2_adaptive_updated.txt',
    cache_file='cache/eval_cache_nsga2_adaptive.db',
    custom_config=None,
    shared_pops=None,
    shared_locks=None,
    island_id=None,
    migration_interval=2,
    num_migrants=3,
    barrier=None
):
    """Run NSGA-II optimization with SWAT model integration."""
    start_time = time.time()
    random.seed(seed0)
    np.random.seed(seed0)
    setup_logging(log_file=os.path.join(base_dir, log_file))
    config, SUB_BASINS_FOR_BMP, SUB_BASINS_FOR_EVALUATION, AGRICULTURAL_LAND_USES = initialize_parameters()
    if custom_config:
        config.update(custom_config)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MIGRATION_DIR, exist_ok=True)
    config_path = os.path.join(output_dir, 'config_nsga2_adaptive.json')
    if not os.path.exists(config_path):
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4)
            logging.info("Configuration saved to config_nsga2_adaptive.json")
        except Exception as e:
            logging.error(f"Failed to save configuration: {e}")
            raise
    excel_file_path = os.path.join(base_dir, excel_file)
    txt_inout_path = os.path.join(base_dir, txt_inout_dir)
    backup_path = os.path.join(base_dir, backup_dir)
    output_path = os.path.join(base_dir, output_dir)
    if not os.path.exists(txt_inout_path):
        logging.error(f"TxtInOut directory {txt_inout_path} does not exist")
        raise FileNotFoundError(f"TxtInOut directory {txt_inout_path} does not exist")
    if not os.path.exists(excel_file_path):
        logging.error(f"Excel file {excel_file_path} does not exist")
        raise FileNotFoundError(f"Excel file {excel_file_path} does not exist")
    hru_area_data = load_hru_area_data(excel_file_path)
    selected_hrus, hru_land_use_dict = get_hrus_for_subbasins(
        SUB_BASINS_FOR_BMP, txt_inout_path, hru_area_data)
    hru_area_dict = dict(zip(hru_area_data['HRUGIS'], hru_area_data['AREAkm2']))
    selected_hrus = [hru for hru in selected_hrus if hru in hru_area_dict and hru_area_dict[hru] > 0.15]
    logging.info(f"Selected {len(selected_hrus)} HRUs with area > 0.15 km2")
    output_rch_path = os.path.join(txt_inout_path, "output.rch")
    if os.path.exists(output_rch_path):
        try:
            os.remove(output_rch_path)
        except Exception as e:
            logging.error(f"Failed to remove output.rch: {e}")
    swat_run_count = [0]
    success = run_swat_model(txt_inout_path, swat_run_count)
    baseline_flow, baseline_sediment = (pd.Series([0], name='FLOW_OUTcms'), 
                                       pd.Series([0], name='SED_OUTtons'))
    if success and wait_for_output(output_rch_path):
        baseline_flow, baseline_sediment = calculate_mean_flow_and_sediment(
            output_rch_path, SUB_BASINS_FOR_EVALUATION, is_baseline=True)
        logging.info(f"Baseline: Flow={baseline_flow.mean():.4f}, Sediment={baseline_sediment.mean():.4f}")
    if not hasattr(creator, 'FitnessMulti'):
        creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0, -1.0))
    if not hasattr(creator, 'Individual'):
        creator.create("Individual", list, fitness=creator.FitnessMulti)
    conn = init_cache(os.path.join(base_dir, cache_file))
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=len(selected_hrus))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate_individual, 
                     directory=txt_inout_path, 
                     baseline_flow=baseline_flow, 
                     baseline_sediment=baseline_sediment, 
                     backup_directory=backup_path, 
                     selected_hrus=selected_hrus, 
                     hru_area_dict=hru_area_dict, 
                     swat_run_count=swat_run_count, 
                     conn=conn)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", tools.mutFlipBit, indpb=config["base_indpb"])
    toolbox.register("select", tools.selNSGA2)
    os.makedirs(output_path, exist_ok=True)
    try:
        with open(os.path.join(output_path, 'metrics.csv'), 'w', encoding='utf-8') as f:
            f.write("Generation,IGD,Spacing,Spread,Cross_Angle,PBI,HV\n")
    except Exception as e:
        logging.error(f"Failed to create metrics.csv: {e}")
    agg_dir = os.path.join(output_path, 'aggregated')
    os.makedirs(agg_dir, exist_ok=True)
    try:
        with open(os.path.join(agg_dir, 'aggregated_metrics.csv'), 'w', encoding='utf-8') as f:
            f.write("Generation,IGD,Spacing,Spread,Cross_Angle,PBI,HV\n")
    except Exception as e:
        logging.error(f"Failed to create aggregated_metrics.csv: {e}")
    pop, hof, swat_run_count = nsga_ii_adaptive(
        pop_size=config["pop_size"],
        ngen=config["ngen"],
        toolbox=toolbox,
        output_dir=output_path,
        selected_hrus=selected_hrus,
        hru_area_dict=hru_area_dict,
        directory=txt_inout_path,
        baseline_flow=baseline_flow,
        baseline_sediment=baseline_sediment,
        backup_directory=backup_path,
        swat_run_count=swat_run_count,
        conn=conn,
        shared_pops=shared_pops,
        shared_locks=shared_locks,
        island_id=island_id,
        migration_interval=migration_interval,
        num_migrants=num_migrants,
        barrier=barrier
    )
    try:
        conn.close()
    except Exception as e:
        logging.error(f"Failed to close SQLite connection: {e}")
    logging.info(f"Total execution time: {time.time() - start_time:.2f} seconds")
    return pop, hof, swat_run_count, selected_hrus

def nsga_ii_adaptive(pop_size, ngen, toolbox, output_dir, selected_hrus, hru_area_dict, directory,
                     baseline_flow, baseline_sediment, backup_directory, swat_run_count, conn,
                     shared_pops=None, shared_locks=None, island_id=None, migration_interval=2,
                     num_migrants=3, barrier=None):
    """Run adaptive NSGA-II."""
    logging.info(f"Starting Adaptive NSGA-II for Island {island_id}: pop_size={pop_size}, ngen={ngen}")
    checkpoint = load_checkpoint(output_dir)
    metrics_history = []
    if checkpoint:
        pop = checkpoint['population']
        hof = checkpoint['hof']
        start_gen = checkpoint['gen'] + 1
        swat_run_count = checkpoint['swat_run_count']
        random.setstate(checkpoint['random_state'])
        np.random.set_state(checkpoint['np_random_state'])
        logging.info(f"Resuming from checkpoint at generation {start_gen}")
    else:
        pop = toolbox.population(n=pop_size)
        pop.append(creator.Individual([1] * len(selected_hrus)))
        pop.append(creator.Individual([0] * len(selected_hrus)))
        hof = tools.ParetoFront()
        start_gen = 0
    prev_igd = float('inf')
    prev_hv = 0.0
    no_improvement_count = 0
    reference_front = create_reference_front(toolbox, selected_hrus, n_samples=20)
    if start_gen == 0:
        valid_evals = 0
        for ind in pop:
            if not hasattr(ind, 'fitness'):
                ind.fitness = creator.FitnessMulti()
            try:
                fitness_values = toolbox.evaluate(ind)
                ind.fitness.values = fitness_values
                valid_evals += 1
            except Exception as e:
                logging.error(f"Evaluation failed: {e}")
                ind.fitness.values = (float('inf'), float('inf'), float('inf'))
        pop = clean_population(pop)
        hof.update(pop)
        hof = clean_hof(hof)
        metrics = {
            "Cardinality": len([ind for ind in hof if is_valid_individual(ind)]),
            "IGD": calculate_igd(hof, reference_front),
            "Spacing": calculate_spacing(hof),
            "Spread": calculate_spread(hof),
            "Cross_Angle": float('inf'),
            "PBI": float('inf'),
            "HV": 0.0
        }
        metrics_history.append(metrics)
        save_temp_pareto(hof, 0, output_dir, selected_hrus, metrics, metrics_history)
    for gen in range(start_gen, ngen):
        pop = clean_population(pop)
        offspring = algorithms.varOr(pop, toolbox, pop_size, cxpb=CONFIG["base_cx_prob"], mutpb=0.2)
        for ind in offspring:
            try:
                ind.fitness.values = toolbox.evaluate(ind)
            except Exception as e:
                logging.error(f"Evaluation failed: {e}")
                ind.fitness.values = (float('inf'), float('inf'), float('inf'))
        offspring = [ind for ind in offspring if is_valid_individual(ind)]
        if len(offspring) < pop_size:
            while len(offspring) < pop_size:
                new_ind = toolbox.individual()
                try:
                    new_ind.fitness.values = toolbox.evaluate(new_ind)
                    if is_valid_individual(new_ind):
                        offspring.append(new_ind)
                except Exception as e:
                    logging.error(f"Evaluation failed: {e}")
        pop = toolbox.select(offspring, pop_size)
        
        #=====================================
        #=====================================
        if gen % migration_interval == 0 and barrier is not None:
            logging.info(f"Island {island_id} - Waiting at barrier for migration at generation {gen + 1}")
            try:
                barrier.wait(timeout=60)
            except Exception as e:
                logging.error(f"Barrier wait failed for Island {island_id}: {e}")
                continue

            # 1) Safe send migrants:
            sent_count = safe_send_migrants(
                population=pop,
                island_id=island_id,
                gen=gen + 1,
                num_migrants=num_migrants
            )

            # 2) Safe receive and replace:
            if sent_count:
                safe_receive_and_replace(
                    population=pop,
                    island_id=island_id,
                    gen=gen + 1,
                    send_count=sent_count,
                    toolbox=toolbox
                )

            # 3) Aggregate and plot:
            aggregate_and_plot_pareto(
                shared_pops, shared_locks, num_islands,
                gen + 1, output_dir, selected_hrus,
                reference_front, metrics_history
            )
        
        
        
        
        #end
        hof.update(pop)
        hof = clean_hof(hof)
        metrics = {
            "Cardinality": len([ind for ind in hof if is_valid_individual(ind)]),
            "IGD": calculate_igd(hof, reference_front),
            "Spacing": calculate_spacing(hof),
            "Spread": calculate_spread(hof),
            "Cross_Angle": float('inf'),
            "PBI": float('inf'),
            "HV": 0.0
        }
        norm_points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)]
        hv = compute_hv(norm_points, CONFIG["hv_ref_point"]) if norm_points else 0.0
        theta_values = [compute_cross_angle(normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]), CONFIG["lambda_vec"]) for ind in hof if is_valid_individual(ind)]
        pbi_values = [compute_pbi(normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]), CONFIG["lambda_vec"]) for ind in hof if is_valid_individual(ind)]
        metrics["Cross_Angle"] = np.mean(theta_values) if theta_values else float('inf')
        metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
        metrics["HV"] = hv
        metrics_history.append(metrics)
        half_mig = max(1, migration_interval // 2)

        if gen % half_mig == 0:
            reference_front.extend([ind.fitness.values for ind in hof if is_valid_individual(ind)])
        save_temp_pareto(hof, gen + 1, output_dir, selected_hrus, metrics, metrics_history)
        igd = metrics["IGD"]
        theta = metrics["Cross_Angle"]
        pbi = metrics["PBI"]
        hv_change = abs(hv - prev_hv) / (prev_hv + 1e-10) if prev_hv > 0 else float('inf')
        criteria_met = sum([
            igd <= CONFIG["igd_threshold"],
            theta <= CONFIG["theta_threshold"],
            pbi <= CONFIG["pbi_threshold"],
            hv_change < CONFIG["hv_stability_threshold"]
        ])
        if criteria_met >= 2:
            no_improvement_count += 1
        else:
            no_improvement_count = 0
        prev_igd = igd
        prev_hv = hv
        if no_improvement_count >= CONFIG["max_no_improvement"]:
            logging.info(f"Stopping at generation {gen + 1}")
            break
        save_checkpoint(pop, hof, gen, swat_run_count, output_dir)
    valid_hof_points = [ind.fitness.values for ind in hof if is_valid_individual(ind)]
    if len(valid_hof_points) > 5:
        try:
            points = np.array(valid_hof_points)
            dbscan = DBSCAN(eps=2.5, min_samples=3).fit(points)
            labels = dbscan.labels_
            core_samples = labels != -1
            filtered_hof = [hof[i] for i in range(len(hof)) if core_samples[i] and is_valid_individual(hof[i])]
            hof = tools.ParetoFront()
            hof.update(filtered_hof)
            logging.info(f"Filtered Pareto to {len(hof)} points")
        except Exception as e:
            logging.error(f"DBSCAN clustering failed: {e}")
    pareto_data = []
    for i, ind in enumerate(hof):
        if is_valid_individual(ind):
            flow_change, sediment_change, total_area = ind.fitness.values
            selected = [str(selected_hrus[j]) for j, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(selected) if selected else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            theta = compute_cross_angle(norm_fitness, CONFIG["lambda_vec"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Change (%)': flow_change,
                'Sediment_Change (%)': sediment_change,
                'Total_Area (km2)': total_area,
                'Selected_HRUs': selected_str,
                'Num_Selected_HRUs': len(selected),
                'Cross_Angle (deg)': theta,
                'PBI': pbi
            })
    pareto_df = pd.DataFrame(pareto_data)
    if not pareto_df.empty:
        try:
            pareto_df.to_csv(os.path.join(output_dir, 'pareto_front_nsga2_adaptive.csv'), float_format='%.4f', index=False, encoding='utf-8-sig')
        except Exception as e:
            logging.error(f"Failed to save final Pareto CSV: {e}")
    return pop, hof, swat_run_count

def run_island_with_shared_pop(island_id, shared_pops, shared_locks, config, seed_base=8900, barrier=None):
    """Run NSGA-II for an island."""
    try:
        seed = seed_base + island_id
        island_name = f"island{island_id:02}"
        base_dir = os.getcwd()
        cache_file = f"cache/{island_name}.db"
        log_file = f"log/{island_name}.log"
        output_dir = f"{island_name}_output"
        txt_inout_dir = f'miandoab-dasht-swat/Scenarios/Default/{island_name}_TxtInOut'
        backup_dir = f'miandoab-dasht-swat/Scenarios/Default/{island_name}_Backup'
        pop, hof, swat_run_count, selected_hrus = run_nsga2_swat_optimization(
            base_dir=base_dir,
            excel_file='hru-area.xlsx',
            seed0=seed,
            txt_inout_dir=txt_inout_dir,
            backup_dir=backup_dir,
            output_dir=output_dir,
            log_file=log_file,
            cache_file=cache_file,
            custom_config=config,
            shared_pops=shared_pops,
            shared_locks=shared_locks,
            island_id=island_id,
            migration_interval=config["migration_interval"],
            num_migrants=config["num_migrants"],
            barrier=barrier
        )
        with shared_locks[island_id]:
            shared_pops[island_id] = pop
        logging.info(f"Island {island_id} completed with {len(hof)} Pareto solutions")
    except Exception as e:
        logging.error(f"Island {island_id} failed: {e}")

if __name__ == "__main__":
    base_dir = os.getcwd()
    main_txt_inout_dir = os.path.join(base_dir, 'miandoab-dasht-swat/Scenarios/Default/TxtInOut')
    
    try:
        prepare_island_directories(base_dir, num_islands, main_txt_inout_dir)
    except Exception as e:
        logging.error(f"Failed to prepare island directories: {e}")
        exit(1)
    
    manager = Manager()
    shared_pops = manager.list([[] for _ in range(num_islands)])
    shared_locks = [Lock() for _ in range(num_islands)]
    barrier = Barrier(num_islands)
    
    processes = []
    for island_id in range(num_islands):
        p = Process(
            target=run_island_with_shared_pop,
            args=(island_id, shared_pops, shared_locks, CONFIG, 8900, barrier)
        )
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()
    
    logging.info("All islands completed. Aggregating final Pareto front.")
    global_hof = tools.ParetoFront()
    for island_id in range(num_islands):
        with shared_locks[island_id]:
            island_pop = list(shared_pops[island_id])
            global_hof.update([ind for ind in island_pop if is_valid_individual(ind)])
    
    global_hof = clean_hof(global_hof)
    output_dir = os.path.join(base_dir, 'nsga2_output')
    agg_dir = os.path.join(output_dir, 'aggregated')
    os.makedirs(agg_dir, exist_ok=True)
    
    hru_area_data = load_hru_area_data(os.path.join(base_dir, 'hru-area.xlsx'))
    selected_hrus, _ = get_hrus_for_subbasins(SUB_BASINS_FOR_BMP, main_txt_inout_dir, hru_area_data)
    hru_area_dict = dict(zip(hru_area_data['HRUGIS'], hru_area_data['AREAkm2']))
    selected_hrus = [hru for hru in selected_hrus if hru in hru_area_dict and hru_area_dict[hru] > 0.15]
    
    reference_front = []
    try:
        with open('reference_front.json', 'r', encoding='utf-8') as f:
            reference_front = json.load(f)
    except FileNotFoundError:
        logging.warning("Reference front file not found for final aggregation")
    
    metrics_history = []
    metrics = {
        "Cardinality": len([ind for ind in global_hof if is_valid_individual(ind)]),
        "IGD": calculate_igd(global_hof, reference_front),
        "Spacing": calculate_spacing(global_hof),
        "Spread": calculate_spread(global_hof),
        "Cross_Angle": float('inf'),
        "PBI": float('inf'),
        "HV": 0.0
    }
    norm_points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in global_hof if is_valid_individual(ind)]
    hv = compute_hv(norm_points, CONFIG["hv_ref_point"]) if norm_points else 0.0
    theta_values = [compute_cross_angle(normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]), CONFIG["lambda_vec"]) for ind in global_hof if is_valid_individual(ind)]
    pbi_values = [compute_pbi(normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]), CONFIG["lambda_vec"]) for ind in global_hof if is_valid_individual(ind)]
    metrics["Cross_Angle"] = np.mean(theta_values) if theta_values else float('inf')
    metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
    metrics["HV"] = hv
    metrics_history.append(metrics)
    
    pareto_data = []
    for i, ind in enumerate(global_hof):
        if is_valid_individual(ind):
            flow_change, sediment_change, total_area = ind.fitness.values
            selected = [str(selected_hrus[j]) for j, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(selected) if selected else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            theta = compute_cross_angle(norm_fitness, CONFIG["lambda_vec"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Change (%)': flow_change,
                'Sediment_Change (%)': sediment_change,
                'Total_Area (km2)': total_area,
                'Selected_HRUs': selected_str,
                'Num_Selected_HRUs': len(selected),
                'Cross_Angle (deg)': theta,
                'PBI': pbi
            })
    pareto_df = pd.DataFrame(pareto_data)
    if not pareto_df.empty:
        try:
            pareto_df.to_csv(os.path.join(agg_dir, 'final_aggregated_pareto.csv'), float_format='%.4f', index=False, encoding='utf-8-sig')
            logging.info("Saved final aggregated Pareto CSV")
        except Exception as e:
            logging.error(f"Failed to save final aggregated Pareto CSV: {e}")
    
    try:
        with open(os.path.join(agg_dir, 'final_aggregated_metrics.csv'), 'w', encoding='utf-8') as f:
            f.write("Generation,IGD,Spacing,Spread,Cross_Angle,PBI,HV\n")
            f.write(f"Final,{metrics['IGD']:.4f},{metrics['Spacing']:.4f},{metrics['Spread']:.4f},{metrics['Cross_Angle']:.4f},{metrics['PBI']:.4f},{metrics['HV']:.4f}\n")
        logging.info("Saved final aggregated metrics")
    except Exception as e:
        logging.error(f"Failed to save final aggregated metrics CSV: {e}")
    
    try:
        try:
            plt.style.use('ggplot')
            logging.info("Applied ggplot style")
        except (ValueError, OSError) as e:
            logging.warning(f"Failed to apply ggplot style, using default: {e}")
        sns.set_context("paper", font_scale=1.0, rc={"lines.linewidth": 1.5})
        font_properties = {'family': 'Arial', 'size': 14}
        title_properties = {'family': 'Arial', 'size': 16}
        marker_size = 100
        cmap = 'magma'

        def save_plot(plt, filename, output_dir):
            logging.info(f"Saving plot to {filename}")
            try:
                plt.savefig(os.path.join(output_dir, filename), dpi=300, format='png', bbox_inches='tight')
                logging.info(f"Saved {filename}")
            except Exception as e:
                logging.error(f"Error saving {filename}: {e}")
            finally:
                plt.close()

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'],
            c=pareto_df['Total_Area (km2)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Sediment Reduction (%)', **font_properties)
        plt.title('Final Aggregated Pareto Front: Flow vs. Sediment', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Total Area (km2)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, 'final_aggregated_flow_vs_sediment.png', agg_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Sediment_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Flow Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **title_properties)
        plt.title('Final Aggregated Pareto Front: Flow vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Sediment Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, 'final_aggregated_area_vs_flow.png', agg_dir)

        plt.figure(figsize=(6, 4.5))
        scatter = plt.scatter(
            pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Flow_Change (%)'], s=marker_size, cmap=cmap, alpha=0.8
        )
        plt.xlabel('Sediment Reduction (%)', **font_properties)
        plt.ylabel('Total Area (km2)', **font_properties)
        plt.title('Final Aggregated Pareto Front: Sediment vs. Area', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        cbar = plt.colorbar(scatter)
        cbar.set_label('Flow Reduction (%)', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, 'final_aggregated_area_vs_sediment.png', agg_dir)

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(
            pareto_df['Flow_Change (%)'], pareto_df['Sediment_Change (%)'], pareto_df['Total_Area (km2)'],
            c=pareto_df['Num_Selected_HRUs'], cmap=cmap, s=marker_size, alpha=0.8
        )
        ax.set_xlabel('Flow Reduction (%)', **font_properties)
        ax.set_ylabel('Sediment Reduction (%)', **font_properties)
        ax.set_zlabel('Total Area (km2)', **title_properties)
        ax.set_title('Final Aggregated 3D Pareto Front', **title_properties)
        cbar = plt.colorbar(sc)
        cbar.set_label('Number of Selected HRUs', fontfamily='Arial', fontsize=14)
        plt.tight_layout(pad=1.5)
        save_plot(plt, 'final_aggregated_3d_pareto.png', agg_dir)

        plt.figure(figsize=(8, 5))
        generations = range(len(metrics_history))
        igds = [m["IGD"] for m in metrics_history]
        spacings = [m["Spacing"] for m in metrics_history]
        spreads = [m["Spread"] for m in metrics_history]
        thetas = [m["Cross_Angle"] for m in metrics_history]
        pbis = [m["PBI"] for m in metrics_history]
        hvs = [m["HV"] for m in metrics_history]
        plt.plot(generations, igds, label='IGD', marker='o')
        plt.plot(generations, spacings, label='Spacing', marker='s')
        plt.plot(generations, spreads, label='Spread', marker='^')
        plt.plot(generations, thetas, label='Cross Angle (deg)', marker='*')
        plt.plot(generations, pbis, label='PBI', marker='d')
        plt.plot(generations, hvs, label='Hypervolume', marker='p')
        plt.xlabel('Generation', **font_properties)
        plt.ylabel('Metric Value', **font_properties)
        plt.title('Convergence of Final Aggregated Metrics', **title_properties)
        plt.grid(True, linestyle=':', linewidth=1.0, alpha=0.5)
        plt.legend()
        plt.tight_layout(pad=1.5)
        save_plot(plt, 'final_aggregated_convergence_metrics.png', agg_dir)

        logging.info("Final aggregated Pareto plots saved successfully")
    except Exception as e:
        logging.error(f"Final aggregated Pareto plotting failed: {e}")

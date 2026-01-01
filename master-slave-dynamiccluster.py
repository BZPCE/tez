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
from sklearn.cluster import DBSCAN, KMeans  # Added KMeans for clustering
from sklearn.preprocessing import StandardScaler, OneHotEncoder  # For preprocessing
from sklearn.compose import ColumnTransformer
import sqlite3
import json
import seaborn as sns
import warnings
import pickle
import glob
from multiprocessing import Process, Manager, Lock, Queue, current_process
from pymoo.indicators.hv import Hypervolume
from mpl_toolkits.mplot3d import Axes3D
from multiprocessing import Pool
from scipy.stats import qmc  # For orthogonal sampling

# Number of slave processes for parallel evaluation
num_slaves = 30
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.cluster._kmeans")

# Configure logging to file and console
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debug_log_nsga2_master_slave.txt', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# Set random seeds for reproducibility
random.seed(12345)
np.random.seed(12345)

# Define sub-basins and agricultural land uses
SUB_BASINS_FOR_BMP = list(range(1, 24))
SUB_BASINS_FOR_EVALUATION = [10, 7]
AGRICULTURAL_LAND_USES = [
    
    'Luse:BARR',  'Luse:AGRL', 'Luse:WBAR', 'Luse:PAST', 'Luse:WWHT'
]

# NSGA-II configuration parameters
CONFIG = {
    "pop_size": 500,
    "ngen": 300,
    "igd_threshold": 0.01,
    "pbi_threshold": 1.0,
    "hv_stability_threshold": 0.005,
    "max_no_improvement": 20,  # Increased from 25 to 50
    "base_indpb": 0.2,  # Increased from 0.05 to 0.1
    "base_cx_prob": 0.7,  # Increased from 0.8 to 0.9
    "min_hru_selection": 1.0,
    "lambda_vec": [0.3, 0.5, 0.2],  # Adjusted for better area priority
    "pbi_mu": 0.1,  # Reduced for lower PBI
    "hv_ref_point": [1.05, 1.05, 1.05],# Adjusted for negative values
    "min_fitness": [-25.0, -25.0, 250.0],  # Adjusted for negative reductions
    "max_fitness": [0.0, 0.0, 850.0],    # Maximize reductions (negative) and minimize area
    "aggregate_plot_interval": 2,  # Interval for aggregated plots
    "max_clusters": 30,  # New: Maximum number of clusters for elbow method
    "recluster_interval": 10  # New: Re-cluster every X generations
}

# Save configuration to JSON file
try:
    with open('config_nsga2_master_slave.json', 'w', encoding='utf-8') as f:
        json.dump(CONFIG, f, indent=4)
    logging.info("Configuration saved to config_nsga2_master_slave.json")
except Exception as e:
    logging.error(f"Failed to save configuration: {e}")
    raise

def normalize_fitness(fitness, min_vals, max_vals):
    """Normalize fitness values to [0, 1] range, handling negative values."""
    normalized = []
    for f, min_v, max_v in zip(fitness, min_vals, max_vals):
        if max_v - min_v == 0:
            norm = 0.0
        else:
            norm = (f - min_v) / (max_v - min_v)
        # Clamp to [0,1] to avoid out-of-range due to data variations
        norm = max(0.0, min(1.0, norm))
        normalized.append(norm)
    return normalized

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
    """Load HRU data from Excel file."""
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

def get_hru_slope(hru_file_path):
    """Extract slope from HRU file."""
    try:
        with open(hru_file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()
            slope_line = lines[3].strip()  # Assuming slope is in line 4 (0-indexed)
            slope = float(slope_line.split()[0])
            return slope
    except Exception as e:
        logging.error(f"Error reading slope from {hru_file_path}: {e}")
        return None

def get_hrus_for_subbasins(sub_basins, directory, hru_area_data):
    """Filter HRUs based on sub-basins and land use, and collect features for clustering."""
    logging.info(f"Filtering HRUs for {len(sub_basins)} sub-basins")
    filtered_hrus = hru_area_data[hru_area_data['SUB'].isin(sub_basins)]['HRUGIS'].tolist()
    logging.info(f"Found {len(filtered_hrus)} HRUs before land use filtering")
    existing_hrus = []
    hru_features = []  # List to hold [hru, area, slope, land_use]
    land_use_counts = {}
    for hru in filtered_hrus:
        mgt_file_path = os.path.join(directory, f"{hru:09d}.mgt")
        hru_file_path = os.path.join(directory, f"{hru:09d}.hru")
        if not os.path.exists(mgt_file_path) or not os.path.exists(hru_file_path):
            logging.warning(f"Missing files for HRU {hru}")
            continue
        land_use = get_hru_land_use(mgt_file_path)
        slope = get_hru_slope(hru_file_path)
        area = hru_area_data[hru_area_data['HRUGIS'] == hru]['AREAkm2'].values[0]
        if land_use and slope is not None and land_use in AGRICULTURAL_LAND_USES:
            land_use_counts[land_use] = land_use_counts.get(land_use, 0) + 1
            existing_hrus.append(hru)
            hru_features.append([hru, area, slope, land_use])
    logging.info(f"Land use counts: {land_use_counts}")
    logging.info(f"Found {len(existing_hrus)} valid agricultural HRUs")
    return existing_hrus, pd.DataFrame(hru_features, columns=['HRU', 'AREA', 'SLOPE', 'LAND_USE'])

def cluster_hrus(hru_df, max_clusters=CONFIG["max_clusters"]):
    """Cluster HRUs dynamically using elbow method on area, slope, and land use."""
    logging.info(f"Clustering {len(hru_df)} HRUs dynamically (max {max_clusters})")
    if len(hru_df) < 2:
        logging.warning("Too few HRUs for clustering, returning single cluster")
        clusters = {0: hru_df['HRU'].tolist()}
        hru_df['CLUSTER'] = 0
        return clusters, hru_df
    
    # Preprocess features
    numeric_features = ['AREA', 'SLOPE']
    categorical_features = ['LAND_USE']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
        ]
    )
    
    X = preprocessor.fit_transform(hru_df)
    
    # Elbow method to find optimal number of clusters
    inertias = []
    min_clusters = 1
    max_clusters = min(max_clusters, len(X))  # Cannot exceed number of samples
    for k in range(min_clusters, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=12345, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
    
    # Find elbow point: the k where the rate of decrease sharpens
    differences = np.diff(inertias)
    accelerations = np.diff(differences)
    optimal_k = accelerations.argmin() + 2  # +2 because of double diff, and at least 2 clusters
    optimal_k = max(2, min(optimal_k, max_clusters))  # Clamp to reasonable range
    
    logging.info(f"Optimal number of clusters found by elbow method: {optimal_k}")
    
    # Final clustering with optimal_k
    kmeans = KMeans(n_clusters=optimal_k, random_state=12345, n_init=10)
    labels = kmeans.fit_predict(X)
    
    hru_df['CLUSTER'] = labels
    clusters = {}  # cluster_id: list of HRUs
    for cluster_id in range(optimal_k):
        clusters[cluster_id] = hru_df[hru_df['CLUSTER'] == cluster_id]['HRU'].tolist()
    
    logging.info(f"Clustered into {len(clusters)} groups")
    return clusters, hru_df

def save_clusters(clusters, clustered_df, output_dir, gen=None):
    """Save clusters and HRU details to files, optionally with generation number."""
    os.makedirs(output_dir, exist_ok=True)
    prefix = f"gen_{gen}_" if gen is not None else ""
    # Save clustered_df to CSV
    clustered_csv_path = os.path.join(output_dir, f'{prefix}clustered_hrus.csv')
    clustered_df.to_csv(clustered_csv_path, index=False, encoding='utf-8-sig')
    logging.info(f"Saved clustered HRUs to {clustered_csv_path}")
    
    # Save clusters dict to JSON, ensuring HRU names are strings formatted as 09d
    clusters_json = {str(k): [f"{hru:09d}" for hru in v] for k, v in clusters.items()}
    clusters_json_path = os.path.join(output_dir, f'{prefix}clusters.json')
    with open(clusters_json_path, 'w', encoding='utf-8') as f:
        json.dump(clusters_json, f, indent=4)
    logging.info(f"Saved clusters to {clusters_json_path}")

def run_swat_model(directory, swat_run_count):
    """Run SWAT model in the specified directory."""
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
    """Calculate mean flow and sediment from SWAT output."""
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
    """Apply Strip Cropping BMP to HRU by adjusting CN2 and USLE_P in .mgt file, and SLSUBBSN in .hru file."""
    try:
        with open(mgt_file_path, 'r', encoding='utf-8') as file:
            mgt_lines = file.readlines()
        cn_value = float(mgt_lines[10].split()[0])
        if cn_value < 35 or cn_value > 98:
            logging.warning(f"Invalid CN2 value {cn_value}, setting to 70")
            cn_value = 70
        new_cn_value = cn_value - 3
        if new_cn_value < 35:
            new_cn_value = 35
        mgt_lines[10] = f" {new_cn_value:.3f} | CN2: Initial SCS CN II value\n"
        with open(hru_file_path, 'r', encoding='utf-8') as file:
            hru_lines = file.readlines()
        slope = float(hru_lines[3].split()[0])  # Slope from line 4 (index 3)
        # Adjust USLE_P for Strip Cropping based on slope
        if slope < 0.03:
            usle_p = 0.30
        elif 0.03 <= slope < 0.06:
            usle_p = 0.25
        elif 0.06 <= slope < 0.09:
            usle_p = 0.25
        elif 0.09 <= slope < 0.13:
            usle_p = 0.30
        elif 0.13 <= slope < 0.17:
            usle_p = 0.35
        elif 0.17 <= slope < 0.21:
            usle_p = 0.40
        elif 0.21 <= slope < 0.25:
            usle_p = 0.45
        else:
            usle_p = 1.0
        mgt_lines[11] = f" {usle_p:.2f} | USLE_P: USLE support practice factor\n"
        # Adjust SLSUBBSN (slope length) in .hru file (reduce by 50% for strip cropping)
        slsubbsn_line_index = 4  # Assuming SLSUBBSN is on line 5 (index 4)
        slsubbsn_value = float(hru_lines[slsubbsn_line_index].split()[0])
        new_slsubbsn_value = slsubbsn_value * 0.5  # Reduce by 50%
        hru_lines[slsubbsn_line_index] = f" {new_slsubbsn_value:.3f} | SLSUBBSN: Average slope length (m)\n"
        # Save changes
        with open(mgt_file_path, 'w', encoding='utf-8') as file:
            file.writelines(mgt_lines)
        with open(hru_file_path, 'w', encoding='utf-8') as file:
            file.writelines(hru_lines)
        logging.info(f"Applied Strip Cropping BMP to {mgt_file_path}: CN2={new_cn_value:.3f}, USLE_P={usle_p:.2f}, SLSUBBSN={new_slsubbsn_value:.3f}")
    except Exception as e:
        logging.error(f"Error applying Strip Cropping BMP to {mgt_file_path}: {e}")
def backup_files(directory, backup_directory, mgt_file_name, hru_file_name):
    """Backup MGT and HRU files before modification."""
    os.makedirs(backup_directory, exist_ok=True)
    try:
        shutil.copy(os.path.join(directory, mgt_file_name), os.path.join(backup_directory, mgt_file_name))
        shutil.copy(os.path.join(directory, hru_file_name), os.path.join(backup_directory, hru_file_name))
    except Exception as e:
        logging.error(f"Error during backup: {e}")

def restore_files(directory, backup_directory, mgt_file_name, hru_file_name):
    """Restore MGT and HRU files from backup after evaluation."""
    try:
        shutil.copy(os.path.join(backup_directory, mgt_file_name), os.path.join(directory, mgt_file_name))
        shutil.copy(os.path.join(backup_directory, hru_file_name), os.path.join(directory, hru_file_name))
    except Exception as e:
        logging.error(f"Error during restore: {e}")

def init_cache(cache_file):
    """Initialize SQLite cache for fitness values."""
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
    """Clean cache to maintain maximum size."""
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
    """Retrieve cached fitness from database."""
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
    """Store fitness in cache database."""
    try:
        c = conn.cursor()
        c.execute("INSERT OR REPLACE INTO cache (ind, fitness) VALUES (?, ?)", 
                  (pickle.dumps(ind_tuple), pickle.dumps(fitness)))
        conn.commit()
        logging.info(f"Cached fitness: {fitness}")
    except Exception as e:
        logging.error(f"Cache error: {e}")

def evaluate_individual(individual_list, directory, baseline_flow, baseline_sediment, backup_directory, clusters, hru_area_dict, swat_run_count, conn):
    """Evaluate fitness for an individual (as list), applying BMP to entire clusters."""
    if not any(individual_list):
        logging.info("No clusters selected, returning penalty fitness")
        return (float('inf'), float('inf'), float('inf'))
    ind_tuple = tuple(individual_list)
    cached_fitness = get_cached_fitness(ind_tuple, conn)
    if cached_fitness and len(cached_fitness) == 3 and all(np.isfinite(v) for v in cached_fitness):
        logging.info(f"Cached evaluation: {cached_fitness}")
        return cached_fitness
    selected_clusters = [cluster_id for cluster_id, bit in enumerate(individual_list) if bit == 1]
    selected_hrus_list = []
    for cluster_id in selected_clusters:
        selected_hrus_list.extend(clusters.get(cluster_id, []))
    total_area = sum(hru_area_dict.get(hru, 0) for hru in selected_hrus_list)
    logging.info(f"Evaluating individual with {len(selected_clusters)} clusters ({len(selected_hrus_list)} HRUs)")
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
    """Wait for SWAT output file to be generated."""
    start_time = time.time()
    while not os.path.exists(file_path):
        if time.time() - start_time > timeout:
            logging.error(f"Timeout waiting for {file_path}")
            return False
        time.sleep(1)
    return True

def is_valid_individual(ind):
    """Check if individual is valid with finite fitness values."""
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
    """Clean Hall of Fame by removing invalid individuals."""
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
    """Calculate Inverted Generational Distance (IGD)."""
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
    """Calculate spacing metric for Pareto front."""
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
    """Calculate spread metric for Pareto front."""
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

def chaotic_logistic_map(x, r=4.0):
    """Logistic chaotic map for generating chaotic values."""
    return r * x * (1 - x)

def chaotic_mutation(individual, indpb, mu=4.0):
    """Chaotic mutation using logistic map."""
    for i in range(len(individual)):
        if random.random() < indpb:
            chaos_val = chaotic_logistic_map(random.random(), mu)
            individual[i] = 1 - individual[i] if chaos_val > 0.5 else individual[i]  # Flip based on chaos
    return individual,

def hybrid_sbax_crossover(ind1, ind2, eta=20, alpha_range=(-1.6, 1.6)):
    """Hybrid SBAX crossover: combination of SBX and improved arithmetic crossover."""
    # SBX part
    child1, child2 = tools.cxSimulatedBinaryBounded(ind1, ind2, eta, 0, 1)
    
    # Improved arithmetic part
    alpha = random.uniform(*alpha_range)
    for i in range(len(ind1)):
        child1[i] = alpha * ind1[i] + (1 - alpha) * ind2[i]
        child2[i] = alpha * ind2[i] + (1 - alpha) * ind1[i]
        # Clamp to binary
        child1[i] = 1 if child1[i] > 0.5 else 0
        child2[i] = 1 if child2[i] > 0.5 else 0
    return child1, child2

def orthogonal_init(n_vars, pop_size):
    """Orthogonal initialization using Latin Hypercube Sampling as approximation for OA."""
    sampler = qmc.LatinHypercube(d=n_vars)
    sample = sampler.random(n=pop_size)
    # Convert to binary (threshold 0.5)
    binary_sample = np.where(sample > 0.5, 1, 0)
    return binary_sample.tolist()

def adaptive_mutation(individual, base_indpb, crowding_distances=None, no_improvement_count=0):
    """Apply adaptive mutation based on crowding and improvement count."""
    if crowding_distances is None:
        mean_crowding = 0.1
    else:
        mean_crowding = np.mean(crowding_distances) if crowding_distances and np.isfinite(crowding_distances).all() else 0.1
    indpb = base_indpb * (1.5 if mean_crowding < 0.1 else (0.5 if mean_crowding > 1.0 else 1.0))
    if no_improvement_count > 5:
        indpb *= 2.0
    return chaotic_mutation(individual, indpb)

def adaptive_crossover(ind1, ind2, base_cx_prob, igd_progress=1.0):
    """Apply adaptive crossover based on IGD progress."""
    cx_prob = base_cx_prob * (0.7 if igd_progress < 0.01 else 1.0)
    if random.random() < cx_prob:
        return hybrid_sbax_crossover(ind1, ind2)
    return ind1, ind2

def local_search(individual, toolbox, clusters, hof):
    """Perform local search to improve individual."""
    best_ind = toolbox.clone(individual)
    best_fitness = individual.fitness.values
    for _ in range(10):
        neighbor = toolbox.clone(individual)
        for _ in range(random.randint(1, 3)):
            idx = random.randint(0, len(clusters) - 1)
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

def master_evaluate(ind, input_queues, output_queue):
    """Evaluate individual using a random slave."""
    queue_idx = random.randint(0, len(input_queues)-1)
    input_queues[queue_idx].put(list(ind))  # Send as list
    ind_list, fitness = output_queue.get()
    return fitness

def create_reference_front(toolbox, clusters, input_queues, output_queue, n_samples=20):
    """Create reference Pareto front by evaluating random individuals."""
    logging.info(f"Creating reference front with {n_samples} samples")
    ref_front = []
    for _ in range(n_samples):
        ind = toolbox.individual()
        fitness = master_evaluate(ind, input_queues, output_queue)
        ind.fitness.values = fitness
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

def save_temp_pareto(hof, gen, output_dir, clusters, metrics, metrics_history):
    """Save temporary Pareto front and generate plots for the generation."""
    logging.info(f"Saving Pareto front for generation {gen}")
    pareto_data = []
    pbi_values = []
    for i, ind in enumerate(hof):
        if is_valid_individual(ind):
            flow_change, sediment_change, total_area = ind.fitness.values
            # Convert changes to positive reductions for plotting
            flow_reduction = -flow_change  # Since change is negative for reduction
            sediment_reduction = -sediment_change
            selected_clusters_list = [cluster_id for cluster_id, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(str(c) for c in selected_clusters_list) if selected_clusters_list else 'None'
            # Get HRUs for selected clusters
            selected_hrus = []
            for c in selected_clusters_list:
                selected_hrus.extend([f"{hru:09d}" for hru in clusters.get(c, [])])
            selected_hrus_str = ','.join(selected_hrus) if selected_hrus else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            pbi_values.append(pbi)
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Reduction (%)': flow_reduction,
                'Sediment_Reduction (%)': sediment_reduction,
                'Total_Area (km2)': total_area,
                'Selected_Clusters': selected_str,
                'Selected_HRUs': selected_hrus_str,
                'Num_Selected_Clusters': len(selected_clusters_list),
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
    metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
    metrics["HV"] = hv
    metrics_history.append(metrics)
    try:
        with open(os.path.join(output_dir, 'metrics.csv'), 'a', encoding='utf-8') as f:
            f.write(f"{gen},{metrics['IGD']:.4f},{metrics['Spacing']:.4f},{metrics['Spread']:.4f},{metrics['PBI']:.4f},{metrics['HV']:.4f}\n")
        logging.info(f"Saved metrics for generation {gen}")
    except Exception as e:
        logging.error(f"Failed to save metrics CSV: {e}")

    # Set professional plotting style suitable for ISI articles
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'figure.figsize': (8, 6),
        'axes.grid': True,
        'grid.linestyle': '--',
        'grid.alpha': 0.5,
        'lines.linewidth': 1.5,
        'scatter.marker': 'o',
        'axes.prop_cycle': plt.cycler(color=plt.cm.viridis(np.linspace(0, 1, 10)))
    })
    sns.set_style("whitegrid", {
        "grid.linestyle": "--",
        "grid.color": "0.8",
        "axes.edgecolor": "0.2"
    })
    marker_size = 80
    cmap = 'viridis'  # Modern and perceptually uniform colormap

    def save_plot(plt, filename, output_dir):
        logging.info(f"Saving plot to {filename}")
        try:
            plt.savefig(os.path.join(output_dir, filename), dpi=600, format='png', bbox_inches='tight', pad_inches=0.1)
            logging.info(f"Saved {filename}")
        except Exception as e:
            logging.error(f"Error saving {filename}: {e}")
        finally:
            plt.close()

    # Plot 1: Flow Reduction vs. Sediment Reduction
    fig, ax = plt.subplots()
    scatter = ax.scatter(pareto_df['Flow_Reduction (%)'], pareto_df['Sediment_Reduction (%)'], 
                         c=pareto_df['Total_Area (km2)'], s=marker_size, cmap=cmap, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_xlabel('Flow Reduction (%)')
    ax.set_ylabel('Sediment Reduction (%)')
    #ax.set_title(f'Pareto Front (Generation {gen}): Flow vs. Sediment Reduction')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Total Area (km²)', rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    save_plot(plt, f'flow_vs_sediment_gen_{gen}.png', output_dir)

    # Plot 2: Flow Reduction vs. Total Area
    fig, ax = plt.subplots()
    scatter = ax.scatter(pareto_df['Flow_Reduction (%)'], pareto_df['Total_Area (km2)'], 
                         c=pareto_df['Sediment_Reduction (%)'], s=marker_size, cmap=cmap, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_xlabel('Flow Reduction (%)')
    ax.set_ylabel('Total Area (km²)')
    #ax.set_title(f'Pareto Front (Generation {gen}): Flow Reduction vs. Area')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Sediment Reduction (%)', rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    save_plot(plt, f'area_vs_flow_gen_{gen}.png', output_dir)

    # Plot 3: Sediment Reduction vs. Total Area
    fig, ax = plt.subplots()
    scatter = ax.scatter(pareto_df['Sediment_Reduction (%)'], pareto_df['Total_Area (km2)'], 
                         c=pareto_df['Flow_Reduction (%)'], s=marker_size, cmap=cmap, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_xlabel('Sediment Reduction (%)')
    ax.set_ylabel('Total Area (km²)')
    #ax.set_title(f'Pareto Front (Generation {gen}): Sediment Reduction vs. Area')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Flow Reduction (%)', rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    save_plot(plt, f'area_vs_sediment_gen_{gen}.png', output_dir)

    # Plot 4: 3D Pareto Front
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(pareto_df['Flow_Reduction (%)'], pareto_df['Sediment_Reduction (%)'], pareto_df['Total_Area (km2)'], 
                    c=pareto_df['Num_Selected_Clusters'], cmap=cmap, s=marker_size, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_xlabel('Flow Reduction (%)')
    ax.set_ylabel('Sediment Reduction (%)')
    ax.set_zlabel('Total Area (km²)')
    #ax.set_title(f'3D Pareto Front (Generation {gen})')
    cbar = plt.colorbar(sc, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label('Number of Selected Clusters', rotation=270, labelpad=15)
    cbar.ax.tick_params(labelsize=12)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    save_plot(plt, f'3d_pareto_gen_{gen}.png', output_dir)

    # Plot 5: Convergence Metrics
    fig, ax = plt.subplots()
    generations = list(range(1, len(metrics_history) + 1))
    igds = [m["IGD"] for m in metrics_history]
    spacings = [m["Spacing"] for m in metrics_history]
    spreads = [m["Spread"] for m in metrics_history]
    pbis = [m["PBI"] for m in metrics_history]
    hvs = [m["HV"] for m in metrics_history]
    ax.plot(generations, igds, label='IGD', marker='o', linestyle='-')
    ax.plot(generations, spacings, label='Spacing', marker='s', linestyle='-')
    ax.plot(generations, spreads, label='Spread', marker='^', linestyle='-')
    ax.plot(generations, pbis, label='PBI', marker='d', linestyle='-')
    ax.plot(generations, hvs, label='Hypervolume', marker='p', linestyle='-')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Metric Value')
    #ax.set_title('Convergence of Performance Metrics')
    ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    save_plot(plt, f'convergence_metrics_gen_{gen}.png', output_dir)

def clean_population(pop):
    """Clean population by setting invalid fitness."""
    cleaned_pop = []
    for ind in pop:
        if not is_valid_individual(ind):
            logging.warning(f"Cleaning invalid individual: {ind}")
            ind.fitness.values = (float('inf'), float('inf'), float('inf'))
        cleaned_pop.append(ind)
    return cleaned_pop

def setup_logging(verbose=True, log_file='debug_log_nsga2_master_slave.txt'):
    """Configure logging to file and console."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'),
                  logging.StreamHandler()]
    )
    logging.getLogger('matplotlib').setLevel(logging.WARNING)

def initialize_parameters():
    """Initialize configuration parameters."""
    return CONFIG, SUB_BASINS_FOR_BMP, SUB_BASINS_FOR_EVALUATION, AGRICULTURAL_LAND_USES

def copy_slave_directory(args):
    """Copy TxtInOut and create Backup directory for a single slave."""
    base_dir, slave_id, main_txt_inout_dir, scenario_base = args
    slave_name = f"slave{slave_id:02}"
    txt_inout_dir = os.path.join(base_dir, scenario_base, f"{slave_name}_TxtInOut")
    backup_dir = os.path.join(base_dir, scenario_base, f"{slave_name}_Backup")
    
    try:
        if os.path.exists(txt_inout_dir):
            shutil.rmtree(txt_inout_dir)
            logging.info(f"Removed existing directory: {txt_inout_dir}")
        
        shutil.copytree(main_txt_inout_dir, txt_inout_dir, dirs_exist_ok=False)
        logging.info(f"Copied TxtInOut directory to {txt_inout_dir}")
        
        os.makedirs(backup_dir, exist_ok=True)
        logging.info(f"Created backup directory: {backup_dir}")
    except Exception as e:
        logging.error(f"Failed to prepare directories for slave {slave_id}: {e}")
        raise

def prepare_slave_directories(base_dir, num_slaves, main_txt_inout_dir, scenario_base='miandoab-dasht-swat/Scenarios/Default'):
    """Prepare directories for slaves in parallel."""
    logging.info("Preparing TxtInOut directories for all slaves in parallel")
    start_time = time.time()
    
    if not os.path.exists(main_txt_inout_dir):
        logging.error(f"Source directory {main_txt_inout_dir} does not exist")
        raise FileNotFoundError(f"Source directory {main_txt_inout_dir} does not exist")
    
    args = [(base_dir, i, main_txt_inout_dir, scenario_base) for i in range(num_slaves)]
    
    num_processes = min(os.cpu_count(), num_slaves, 20)
    with Pool(processes=num_processes) as pool:
        pool.map(copy_slave_directory, args)
    
    duration = time.time() - start_time
    logging.info(f"Prepared directories for {num_slaves} slaves in {duration:.2f} seconds")


def slave_process(slave_id, input_queue, output_queue, baseline_flow, baseline_sediment, clusters, hru_area_dict, swat_run_count, cache_file):
    """Slave process to evaluate individuals received as lists."""
    slave_name = f"slave{slave_id:02}"
    directory = f'miandoab-dasht-swat/Scenarios/Default/{slave_name}_TxtInOut'
    backup_directory = f'miandoab-dasht-swat/Scenarios/Default/{slave_name}_Backup'
    conn = init_cache(cache_file)  # Each slave has its own cache for simplicity
    while True:
        individual_list = input_queue.get()
        if individual_list is None:  # Poison pill to stop
            break
        fitness = evaluate_individual(individual_list, directory, baseline_flow, baseline_sediment, backup_directory, clusters, hru_area_dict, swat_run_count, conn)
        output_queue.put((individual_list, fitness))
    conn.close()

def run_nsga2_swat_optimization(
    base_dir,
    excel_file='hru-area.xlsx',
    seed0=12345,
    txt_inout_dir='miandoab-dasht-swat/Scenarios/Default/TxtInOut',
    backup_dir='miandoab-dasht-swat/Scenarios/Default/Backup',
    output_dir='nsga2_output',
    log_file='logs/debug_log_nsga2_master_slave.txt',
    cache_file='cache/eval_cache_nsga2_master_slave.db',
    custom_config=None
):
    """Run NSGA-II with SWAT in master-slave parallel mode, with HRU clustering."""
    start_time = time.time()
    random.seed(seed0)
    np.random.seed(seed0)
    setup_logging(log_file=os.path.join(base_dir, log_file))
    config, SUB_BASINS_FOR_BMP, SUB_BASINS_FOR_EVALUATION, AGRICULTURAL_LAND_USES = initialize_parameters()
    if custom_config:
        config.update(custom_config)
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, 'config_nsga2_master_slave.json')
    if not os.path.exists(config_path):
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4)
            logging.info("Configuration saved to config_nsga2_master_slave.json")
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
    existing_hrus, hru_df = get_hrus_for_subbasins(
        SUB_BASINS_FOR_BMP, txt_inout_path, hru_area_data)
    clusters, clustered_df = cluster_hrus(hru_df)  # Initial clustering
    save_clusters(clusters, clustered_df, output_path)  # Save initial clusters
    hru_area_dict = dict(zip(hru_area_data['HRUGIS'], hru_area_data['AREAkm2']))
    # Filter clusters to those with HRUs > 0.1 km2 average or something, but simplified
    clusters = {k: [hru for hru in v if hru in hru_area_dict and hru_area_dict[hru] > 0.1] for k, v in clusters.items()}
    clusters = {k: v for k, v in clusters.items() if v}  # Remove empty clusters
    logging.info(f"Clustered into {len(clusters)} valid clusters")
    output_rch_path = os.path.join(txt_inout_path, "output.rch")
    if os.path.exists(output_rch_path):
        try:
            os.remove(output_rch_path)
        except Exception as e:
            logging.error(f"Failed to remove output.rch: {e}")
    manager = Manager()
    swat_run_count = manager.list([0])  # Shared counter for SWAT runs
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
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    # Orthogonal initialization for individuals, now based on number of clusters
    def orthogonal_individual():
        return creator.Individual(orthogonal_init(len(clusters), 1)[0])
    toolbox.register("individual", orthogonal_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", adaptive_crossover, base_cx_prob=CONFIG["base_cx_prob"])
    toolbox.register("mutate", adaptive_mutation, base_indpb=CONFIG["base_indpb"])
    toolbox.register("select", tools.selNSGA2)
    os.makedirs(output_path, exist_ok=True)
    try:
        with open(os.path.join(output_path, 'metrics.csv'), 'w', encoding='utf-8') as f:
            f.write("Generation,IGD,Spacing,Spread,PBI,HV\n")
    except Exception as e:
        logging.error(f"Failed to create metrics.csv: {e}")

    # Start slave processes
    input_queues = [Queue() for _ in range(num_slaves)]
    output_queue = Queue()
    slaves = []
    for slave_id in range(num_slaves):
        cache_file_slave = f"cache/slave{slave_id:02}.db"
        p = Process(target=slave_process, args=(slave_id, input_queues[slave_id], output_queue, baseline_flow, baseline_sediment, clusters, hru_area_dict, swat_run_count, cache_file_slave))
        p.start()
        slaves.append(p)

    # Master runs NSGA-II
    pop, hof, swat_run_count = nsga_ii_adaptive(
        pop_size=config["pop_size"],
        ngen=config["ngen"],
        toolbox=toolbox,
        output_dir=output_path,
        clusters=clusters,  # Changed from selected_hrus
        hru_df=hru_df,  # Pass hru_df for re-clustering
        hru_area_dict=hru_area_dict,
        baseline_flow=baseline_flow,
        baseline_sediment=baseline_sediment,
        swat_run_count=swat_run_count,
        input_queues=input_queues,
        output_queue=output_queue
    )

    # Stop slaves
    for q in input_queues:
        q.put(None)
    for p in slaves:
        p.join()

    logging.info(f"Total execution time: {time.time() - start_time:.2f} seconds")
    return pop, hof, swat_run_count, clusters

def nsga_ii_adaptive(pop_size, ngen, toolbox, output_dir, clusters, hru_df, hru_area_dict, 
                     baseline_flow, baseline_sediment, swat_run_count,
                     input_queues, output_queue):
    """Run adaptive NSGA-II algorithm in master process, with clusters."""
    logging.info(f"Starting Adaptive NSGA-II (Master): pop_size={pop_size}, ngen={ngen}")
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
        pop.append(creator.Individual([1] * len(clusters)))
        pop.append(creator.Individual([0] * len(clusters)))
        hof = tools.ParetoFront()
        start_gen = 0
    prev_igd = float('inf')
    prev_hv = 0.0
    no_improvement_count = 0
    reference_front = create_reference_front(toolbox, clusters, input_queues, output_queue, n_samples=20)
    if start_gen == 0:
        # Evaluate initial population using slaves
        evaluate_population_using_slaves(pop, input_queues, output_queue)
        pop = clean_population(pop)
        hof.update(pop)
        hof = clean_hof(hof)
        metrics = {
            "Cardinality": len([ind for ind in hof if is_valid_individual(ind)]),
            "IGD": calculate_igd(hof, reference_front),
            "Spacing": calculate_spacing(hof),
            "Spread": calculate_spread(hof),
            "PBI": float('inf'),
            "HV": 0.0
        }
        metrics_history.append(metrics)
        save_temp_pareto(hof, 0, output_dir, clusters, metrics, metrics_history)
    for gen in range(start_gen, ngen):
        # Re-cluster every recluster_interval generations
        if gen % CONFIG["recluster_interval"] == 0 and gen > 0:
            logging.info(f"Re-clustering HRUs at generation {gen}")
            clusters, clustered_df = cluster_hrus(hru_df)
            save_clusters(clusters, clustered_df, output_dir, gen=gen)
            # Update toolbox individual length if number of clusters changed
            def orthogonal_individual():
                return creator.Individual(orthogonal_init(len(clusters), 1)[0])
            toolbox.register("individual", orthogonal_individual)
            # Note: Existing population may need adjustment if len(clusters) changes, but for simplicity, assume it doesn't change drastically or handle separately
        pop = clean_population(pop)
        offspring = algorithms.varOr(pop, toolbox, pop_size, cxpb=CONFIG["base_cx_prob"], mutpb=0.1)  # Changed mutpb from 0.2 to 0.1
        # Evaluate offspring using slaves
        evaluate_population_using_slaves(offspring, input_queues, output_queue)
        offspring = [ind for ind in offspring if is_valid_individual(ind)]
        if len(offspring) < pop_size:
            while len(offspring) < pop_size:
                new_ind = toolbox.individual()
                fitness = master_evaluate(new_ind, input_queues, output_queue)
                new_ind.fitness.values = fitness
                if is_valid_individual(new_ind):
                    offspring.append(new_ind)
        pop = toolbox.select(offspring, pop_size)
        hof.update(pop)
        hof = clean_hof(hof)
        metrics = {
            "Cardinality": len([ind for ind in hof if is_valid_individual(ind)]),
            "IGD": calculate_igd(hof, reference_front),
            "Spacing": calculate_spacing(hof),
            "Spread": calculate_spread(hof),
            "PBI": float('inf'),
            "HV": 0.0
        }
        norm_points = [normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]) for ind in hof if is_valid_individual(ind)]
        hv = compute_hv(norm_points, CONFIG["hv_ref_point"]) if norm_points else 0.0
        pbi_values = [compute_pbi(normalize_fitness(ind.fitness.values, CONFIG["min_fitness"], CONFIG["max_fitness"]), CONFIG["lambda_vec"]) for ind in hof if is_valid_individual(ind)]
        metrics["PBI"] = np.mean(pbi_values) if pbi_values else float('inf')
        metrics["HV"] = hv
        metrics_history.append(metrics)
        if gen % CONFIG["aggregate_plot_interval"] == 0:
            reference_front.extend([ind.fitness.values for ind in hof if is_valid_individual(ind)])
        save_temp_pareto(hof, gen + 1, output_dir, clusters, metrics, metrics_history)
        igd = metrics["IGD"]
        pbi = metrics["PBI"]
        hv_change = abs(hv - prev_hv) / (prev_hv + 1e-10) if prev_hv > 0 else float('inf')
        criteria_met = sum([
            igd <= CONFIG["igd_threshold"],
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
            # Dynamic eps for DBSCAN
            from sklearn.metrics.pairwise import euclidean_distances
            dists = euclidean_distances(points)
            eps = np.mean(dists[dists > 0]) * 0.5 if np.any(dists > 0) else 1.0
            dbscan = DBSCAN(eps=eps, min_samples=3).fit(points)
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
            flow_reduction = -flow_change
            sediment_reduction = -sediment_change
            selected_clusters_list = [cluster_id for cluster_id, bit in enumerate(ind) if bit == 1]
            selected_str = ','.join(str(c) for c in selected_clusters_list) if selected_clusters_list else 'None'
            # Get HRUs for selected clusters
            selected_hrus = []
            for c in selected_clusters_list:
                selected_hrus.extend([f"{hru:09d}" for hru in clusters.get(c, [])])
            selected_hrus_str = ','.join(selected_hrus) if selected_hrus else 'None'
            norm_fitness = normalize_fitness([flow_change, sediment_change, total_area], CONFIG["min_fitness"], CONFIG["max_fitness"])
            pbi = compute_pbi(norm_fitness, CONFIG["lambda_vec"])
            pareto_data.append({
                'Solution': i + 1,
                'Flow_Reduction (%)': flow_reduction,
                'Sediment_Reduction (%)': sediment_reduction,
                'Total_Area (km2)': total_area,
                'Selected_Clusters': selected_str,
                'Selected_HRUs': selected_hrus_str,
                'Num_Selected_Clusters': len(selected_clusters_list),
                'PBI': pbi
            })
    pareto_df = pd.DataFrame(pareto_data)
    if not pareto_df.empty:
        try:
            pareto_df.to_csv(os.path.join(output_dir, 'pareto_front_nsga2_master_slave.csv'), float_format='%.4f', index=False, encoding='utf-8-sig')
        except Exception as e:
            logging.error(f"Failed to save final Pareto CSV: {e}")
    return pop, hof, swat_run_count

def evaluate_population_using_slaves(pop, input_queues, output_queue):
    """Distribute individuals to slaves for parallel evaluation."""
    # Simple round-robin distribution
    for i, ind in enumerate(pop):
        if not hasattr(ind, 'fitness'):
            ind.fitness = creator.FitnessMulti()
        queue_idx = i % len(input_queues)
        input_queues[queue_idx].put(list(ind))  # Send as list
    
    # Collect results
    evaluated = 0
    while evaluated < len(pop):
        ind_list, fitness = output_queue.get()
        for p in pop:
            if list(p) == ind_list:
                p.fitness.values = fitness
                break
        evaluated += 1

if __name__ == "__main__":
    base_dir = os.getcwd()
    main_txt_inout_dir = os.path.join(base_dir, 'miandoab-dasht-swat/Scenarios/Default/TxtInOut')
    
    try:
        prepare_slave_directories(base_dir, num_slaves, main_txt_inout_dir)
    except Exception as e:
        logging.error(f"Failed to prepare slave directories: {e}")
        exit(1)
    
    run_nsga2_swat_optimization(base_dir)

import os
import json
import glob
import gc
from tqdm import tqdm
import pandas as pd
import numpy as np
import pyedflib
from pathlib import Path
from scipy import signal, stats
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy as scipy_entropy
import warnings
warnings.filterwarnings('ignore')

# Configuration
I0002_FOLDER = "/dgx001/dsamantaai/scholars/deepak/data/HEEDB/bids/I0002"
CSV_FILE = "/dgx001/dsamantaai/scholars/deepak/students/21EC39006_ArghaKS/HEEDB_preprocessing/HEEDB_ICD10_for_Neurology_filtered.csv"
OUTPUT_BASE = "eeg_features_bipolar"
FEATURES_DIR = os.path.join(OUTPUT_BASE, "features")
WINDOW_SIZE = 60  # seconds for windowed features
WINDOW_OVERLAP = 0.0  # 0% overlap

DISORDER_COLUMNS = [
    'Behavioral/Cognitive Syndromes',
    'Cerebral Degeneration',
    'Cerebral Lobe Dysfunction',
    'Cerebrovascular Diseases',
    'Cranial Nerve Disorders',
    'Developmental Delay',
    'Genetic Disorders',
    'Headache Disorders',
    'Infections',
    'Intracranial And Spinal Tumors',
    'Motor Neuron Diseases',
    'Movement And Cerebellar Disorders',
    'Muscular Dystrophies And Other Myopathies',
    'Other Neurological Disorders',
    'Peripheral Nervous System Disorders',
    'Seizure Disorders',
    'Sleep Disorders',
    'Miscellaneous'
]

# Bipolar channel configuration
C1 = ['Fp1', 'F7', 'T3', 'T5', 'Fp2', 'F8', 'T4', 'T6', 'Fp1', 'F3', 'C3', 'P3', 'Fp2', 'F4', 'C4', 'P4']
C2 = ['F7', 'T3', 'T5', 'O1', 'F8', 'T4', 'T6', 'O2', 'F3', 'C3', 'P3', 'O1', 'F4', 'C4', 'P4', 'O2']

# Get unique channels needed
REQUIRED_CHANNELS = list(set(C1 + C2))

# Frequency bands
FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45)
}

def check_bipolar_channels_available(edf_path):
    """Check if all required channels for bipolar montage are available."""
    try:
        f = pyedflib.EdfReader(edf_path)
        n_channels = f.signals_in_file
        channel_labels = [f.getLabel(i).strip() for i in range(n_channels)]
        f.close()
        
        available_channels = set(channel_labels)
        missing_channels = [ch for ch in REQUIRED_CHANNELS if ch not in available_channels]
        
        return len(missing_channels) == 0, missing_channels, channel_labels
    except Exception as e:
        print(f"Error checking channels in {edf_path}: {e}")
        return False, [], []

def collect_valid_edf_files():
    """Collect all EDF files that have all required bipolar channels."""
    print("Scanning for EDF files with all required bipolar channels...")
    all_edf_files = glob.glob(os.path.join(I0002_FOLDER, "sub-*", "ses-*", "eeg", "*.edf"))
    
    valid_files = []
    for edf_path in tqdm(all_edf_files, desc="Checking EDF files"):
        has_all_channels, missing, _ = check_bipolar_channels_available(edf_path)
        if has_all_channels:
            valid_files.append(edf_path)
    
    print(f"\nFound {len(valid_files)} valid EDF files out of {len(all_edf_files)} total files.")
    return valid_files

def extract_patient_session_from_path(edf_path):
    """Extract patient ID and session ID from EDF file path."""
    parts = edf_path.split(os.sep)
    patient_folder = [p for p in parts if p.startswith('sub-I0002')][0]
    session_folder = [p for p in parts if p.startswith('ses-')][0]
    
    patient_id = patient_folder.replace('sub-I0002', '')
    session_id = session_folder.replace('ses-', '')
    
    return patient_id, session_id

def is_already_processed(patient_id, session_id):
    """Check if features for this patient-session combination already exist."""
    feature_filename = f"features_{patient_id}_{session_id}.npz"
    feature_path = os.path.join(FEATURES_DIR, feature_filename)
    return os.path.exists(feature_path)

def load_bipolar_montage(edf_path):
    """
    Load entire EDF file and compute bipolar montage.
    Returns array of shape (n_bipolar_channels, n_samples) and sampling frequency.
    """
    f = None
    try:
        f = pyedflib.EdfReader(edf_path)
        n_channels = f.signals_in_file
        channel_labels = [f.getLabel(i).strip() for i in range(n_channels)]
        sfreq = f.getSampleFrequency(0)
        
        # Create channel name to index mapping
        channel_map = {label: idx for idx, label in enumerate(channel_labels)}
        
        # Read all required channels
        channel_data = {}
        for ch_name in REQUIRED_CHANNELS:
            ch_idx = channel_map[ch_name]
            data = f.readSignal(ch_idx)
            channel_data[ch_name] = data
        
        f.close()
        
        # Compute bipolar montage
        bipolar_signals = []
        for i in range(len(C1)):
            ch1 = C1[i]
            ch2 = C2[i]
            bipolar_signal = channel_data[ch1] - channel_data[ch2]
            bipolar_signals.append(bipolar_signal)
        
        # Stack into array (n_bipolar_channels, n_samples)
        bipolar_array = np.array(bipolar_signals, dtype=np.float32)
        bipolar_array = bipolar_array[:, ::4]  # downsample 4x
        sfreq = sfreq / 4
        
        return bipolar_array, sfreq
        
    except Exception as e:
        if f is not None:
            f.close()
        print(f"Error loading bipolar montage from {edf_path}: {e}")
        return None, None

# ==================== Feature Computation Functions ====================

def compute_basic_statistical_features(signal_data):
    """Compute basic statistical features for a signal."""
    features = {}
    
    # Mean
    features['mean'] = np.mean(signal_data)
    
    # Standard deviation
    features['std'] = np.std(signal_data)
    
    # Skewness
    features['skewness'] = stats.skew(signal_data)
    
    # Kurtosis
    features['kurtosis'] = stats.kurtosis(signal_data)
    
    # Interquartile range
    features['iqr'] = stats.iqr(signal_data)
    
    # Percentiles
    features['percentile_5'] = np.percentile(signal_data, 5)
    features['percentile_25'] = np.percentile(signal_data, 25)
    features['percentile_50'] = np.percentile(signal_data, 50)
    features['percentile_75'] = np.percentile(signal_data, 75)
    features['percentile_95'] = np.percentile(signal_data, 95)
    
    # Zero-crossing rate
    zero_crossings = np.where(np.diff(np.sign(signal_data)))[0]
    features['zero_crossing_rate'] = len(zero_crossings) / len(signal_data)
    
    return features

def compute_energy_power_features(signal_data, sfreq):
    """Compute energy and power features."""
    features = {}
    
    # Total signal energy
    features['total_energy'] = np.sum(signal_data ** 2)
    
    # Root Mean Square (RMS)
    features['rms'] = np.sqrt(np.mean(signal_data ** 2))
    
    # Line length
    features['line_length'] = np.sum(np.abs(np.diff(signal_data)))
    
    # Shannon entropy
    # Create histogram for probability distribution
    hist, _ = np.histogram(signal_data, bins=50, density=True)
    hist = hist[hist > 0]  # Remove zero bins
    features['shannon_entropy'] = -np.sum(hist * np.log2(hist + 1e-10))
    
    # Hjorth parameters
    # Activity (variance)
    features['hjorth_activity'] = np.var(signal_data)
    
    # Mobility
    first_deriv = np.diff(signal_data)
    features['hjorth_mobility'] = np.sqrt(np.var(first_deriv) / np.var(signal_data))
    
    # Complexity
    second_deriv = np.diff(first_deriv)
    mobility_deriv = np.sqrt(np.var(second_deriv) / np.var(first_deriv))
    features['hjorth_complexity'] = mobility_deriv / features['hjorth_mobility']
    
    return features

def compute_spectral_features(signal_data, sfreq):
    """Compute spectral/frequency domain features."""
    features = {}
    
    # Compute Power Spectral Density using Welch's method
    freqs, psd = signal.welch(signal_data, fs=sfreq, nperseg=min(len(signal_data), int(sfreq * 4)))
    
    # Total power
    total_power = np.trapz(psd, freqs)
    
    # Band powers
    for band_name, (low_freq, high_freq) in FREQ_BANDS.items():
        # Find indices for this band
        idx_band = np.logical_and(freqs >= low_freq, freqs <= high_freq)
        
        # Absolute band power
        band_power = np.trapz(psd[idx_band], freqs[idx_band])
        features[f'{band_name}_absolute_power'] = band_power
        
        # Relative band power
        features[f'{band_name}_relative_power'] = band_power / (total_power + 1e-10)
    
    # Band power ratios
    theta_power = features['theta_absolute_power']
    alpha_power = features['alpha_absolute_power']
    beta_power = features['beta_absolute_power']
    gamma_power = features['gamma_absolute_power']
    
    features['theta_alpha_ratio'] = theta_power / (alpha_power + 1e-10)
    features['beta_alpha_ratio'] = beta_power / (alpha_power + 1e-10)
    features['beta_gamma_alpha_ratio'] = (beta_power + gamma_power) / (alpha_power + 1e-10)
    
    # Spectral centroid
    features['spectral_centroid'] = np.sum(freqs * psd) / (np.sum(psd) + 1e-10)
    
    # Spectral entropy
    psd_norm = psd / (np.sum(psd) + 1e-10)
    features['spectral_entropy'] = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
    
    # Spectral edge frequency (SEF95)
    cumsum_psd = np.cumsum(psd)
    sef95_idx = np.where(cumsum_psd >= 0.95 * cumsum_psd[-1])[0]
    if len(sef95_idx) > 0:
        features['sef95'] = freqs[sef95_idx[0]]
    else:
        features['sef95'] = freqs[-1]
    
    return features

def approximate_entropy(signal_data, m=2, r=None):
    """Compute Approximate Entropy."""
    N = len(signal_data)
    
    if r is None:
        r = 0.2 * np.std(signal_data)
    
    def _maxdist(x_i, x_j):
        return max([abs(ua - va) for ua, va in zip(x_i, x_j)])
    
    def _phi(m):
        x = [[signal_data[j] for j in range(i, i + m)] for i in range(N - m + 1)]
        C = [len([1 for x_j in x if _maxdist(x_i, x_j) <= r]) / (N - m + 1.0) for x_i in x]
        return (N - m + 1.0) ** (-1) * sum(np.log(C))
    
    return abs(_phi(m) - _phi(m + 1))

def sample_entropy(signal_data, m=2, r=None):
    """Compute Sample Entropy."""
    N = len(signal_data)
    
    if r is None:
        r = 0.2 * np.std(signal_data)
    
    def _maxdist(x_i, x_j):
        return max([abs(ua - va) for ua, va in zip(x_i, x_j)])
    
    def _phi(m):
        x = [[signal_data[j] for j in range(i, i + m)] for i in range(N - m + 1)]
        B = 0
        for i in range(len(x)):
            for j in range(len(x)):
                if i != j and _maxdist(x[i], x[j]) <= r:
                    B += 1
        return B
    
    B = _phi(m)
    A = _phi(m + 1)
    
    if B == 0:
        return 0
    
    return -np.log(A / B)

def permutation_entropy(signal_data, order=3, delay=1):
    """Compute Permutation Entropy."""
    n = len(signal_data)
    permutations = {}
    
    for i in range(n - delay * (order - 1)):
        # Extract pattern
        pattern = []
        for j in range(order):
            pattern.append(signal_data[i + j * delay])
        
        # Get rank permutation
        sorted_indices = tuple(np.argsort(pattern))
        
        if sorted_indices in permutations:
            permutations[sorted_indices] += 1
        else:
            permutations[sorted_indices] = 1
    
    # Compute entropy
    total = sum(permutations.values())
    probabilities = [count / total for count in permutations.values()]
    
    return -np.sum([p * np.log2(p) for p in probabilities if p > 0])

def hurst_exponent(signal_data):
    """Compute Hurst Exponent using R/S method."""
    lags = range(2, min(len(signal_data) // 2, 100))
    tau = []
    
    for lag in lags:
        # Divide into chunks
        n_chunks = len(signal_data) // lag
        if n_chunks == 0:
            continue
            
        rs_values = []
        for i in range(n_chunks):
            chunk = signal_data[i * lag:(i + 1) * lag]
            
            # Mean centered cumulative sum
            mean_chunk = np.mean(chunk)
            cumsum = np.cumsum(chunk - mean_chunk)
            
            # Range
            R = np.max(cumsum) - np.min(cumsum)
            
            # Standard deviation
            S = np.std(chunk)
            
            if S > 0:
                rs_values.append(R / S)
        
        if len(rs_values) > 0:
            tau.append(np.mean(rs_values))
        else:
            tau.append(0)
    
    # Fit log-log plot
    if len(tau) > 0 and all(t > 0 for t in tau):
        log_lags = np.log(list(lags[:len(tau)]))
        log_tau = np.log(tau)
        
        # Linear regression
        poly = np.polyfit(log_lags, log_tau, 1)
        return poly[0]
    
    return 0.5

def detrended_fluctuation_analysis(signal_data):
    """Compute DFA scaling exponent."""
    N = len(signal_data)
    
    # Mean center
    y = np.cumsum(signal_data - np.mean(signal_data))
    
    # Box sizes (scales)
    scales = np.unique(np.logspace(1, np.log10(N // 4), 20).astype(int))
    
    F = []
    for scale in scales:
        # Divide into boxes
        n_boxes = N // scale
        
        fluctuations = []
        for i in range(n_boxes):
            box = y[i * scale:(i + 1) * scale]
            
            # Fit polynomial (detrend)
            t = np.arange(len(box))
            coeffs = np.polyfit(t, box, 1)
            fit = np.polyval(coeffs, t)
            
            # Compute fluctuation
            fluctuation = np.sqrt(np.mean((box - fit) ** 2))
            fluctuations.append(fluctuation)
        
        if len(fluctuations) > 0:
            F.append(np.mean(fluctuations))
    
    # Fit log-log plot
    if len(F) > 0 and all(f > 0 for f in F):
        log_scales = np.log(scales[:len(F)])
        log_F = np.log(F)
        
        # Linear regression
        poly = np.polyfit(log_scales, log_F, 1)
        return poly[0]
    
    return 1.0

def higuchi_fractal_dimension(signal_data, k_max=10):
    """Compute Higuchi Fractal Dimension."""
    N = len(signal_data)
    L = []
    
    for k in range(1, k_max + 1):
        Lk = []
        
        for m in range(k):
            Lmk = 0
            n_max = (N - m - 1) // k
            
            for i in range(1, n_max + 1):
                Lmk += abs(signal_data[m + i * k] - signal_data[m + (i - 1) * k])
            
            Lmk = Lmk * (N - 1) / (n_max * k * k)
            Lk.append(Lmk)
        
        L.append(np.mean(Lk))
    
    # Fit log-log plot
    if len(L) > 0 and all(l > 0 for l in L):
        log_k = np.log(range(1, k_max + 1))
        log_L = np.log(L)
        
        # Linear regression
        poly = np.polyfit(log_k, log_L, 1)
        return -poly[0]
    
    return 1.0

def compute_nonlinear_features(signal_data):
    """Compute temporal dynamics and nonlinear features."""
    features = {}
    
    # Approximate entropy
    try:
        features['approximate_entropy'] = approximate_entropy(signal_data)
    except:
        features['approximate_entropy'] = 0
    
    # Sample entropy
    try:
        features['sample_entropy'] = sample_entropy(signal_data)
    except:
        features['sample_entropy'] = 0
    
    # Permutation entropy
    try:
        features['permutation_entropy'] = permutation_entropy(signal_data)
    except:
        features['permutation_entropy'] = 0
    
    # Hurst exponent
    try:
        features['hurst_exponent'] = hurst_exponent(signal_data)
    except:
        features['hurst_exponent'] = 0.5
    
    # DFA
    try:
        features['dfa_alpha'] = detrended_fluctuation_analysis(signal_data)
    except:
        features['dfa_alpha'] = 1.0
    
    # Fractal dimension (Higuchi)
    try:
        features['fractal_dimension'] = higuchi_fractal_dimension(signal_data)
    except:
        features['fractal_dimension'] = 1.0
    
    return features

def compute_peak_spike_features(signal_data, sfreq):
    """Compute peak and spike sensitive features."""
    features = {}
    
    # Determine dynamic threshold for peak detection
    threshold = np.percentile(np.abs(signal_data), 95)
    
    # Find peaks
    peaks, properties = signal.find_peaks(np.abs(signal_data), height=threshold)
    
    # Peak count (normalize to per hour)
    duration_hours = len(signal_data) / (sfreq * 3600)
    features['peak_count_per_hour'] = len(peaks) / (duration_hours + 1e-10)
    
    # Peak amplitude statistics
    if len(peaks) > 0:
        peak_amplitudes = np.abs(signal_data[peaks])
        features['peak_amplitude_mean'] = np.mean(peak_amplitudes)
        features['peak_amplitude_std'] = np.std(peak_amplitudes)
        features['peak_amplitude_max'] = np.max(peak_amplitudes)
        
        # Inter-spike intervals
        if len(peaks) > 1:
            inter_spike_intervals = np.diff(peaks) / sfreq  # in seconds
            features['mean_inter_spike_interval'] = np.mean(inter_spike_intervals)
            features['std_inter_spike_interval'] = np.std(inter_spike_intervals)
        else:
            features['mean_inter_spike_interval'] = 0
            features['std_inter_spike_interval'] = 0
    else:
        features['peak_amplitude_mean'] = 0
        features['peak_amplitude_std'] = 0
        features['peak_amplitude_max'] = 0
        features['mean_inter_spike_interval'] = 0
        features['std_inter_spike_interval'] = 0
    
    # Max slope
    first_deriv = np.diff(signal_data)
    features['max_slope'] = np.max(np.abs(first_deriv))
    features['mean_abs_slope'] = np.mean(np.abs(first_deriv))
    
    # Teager-Kaiser Energy Operator
    if len(signal_data) > 2:
        tkeo = signal_data[1:-1] ** 2 - signal_data[:-2] * signal_data[2:]
        features['tkeo_mean'] = np.mean(tkeo)
        features['tkeo_std'] = np.std(tkeo)
        features['tkeo_max'] = np.max(tkeo)
    else:
        features['tkeo_mean'] = 0
        features['tkeo_std'] = 0
        features['tkeo_max'] = 0
    
    return features

def compute_windowed_aggregated_features(signal_data, sfreq):
    """
    Compute features on windows, then aggregate across the entire signal.
    Returns aggregated statistics of windowed features.
    """
    window_samples = int(WINDOW_SIZE * sfreq)
    overlap_samples = int(window_samples * WINDOW_OVERLAP)
    step_samples = window_samples - overlap_samples
    
    # Check if signal is long enough for at least one window
    if len(signal_data) < window_samples:
        # Signal is too short, compute features on entire signal instead
        basic_stats = compute_basic_statistical_features(signal_data)
        energy_feats = compute_energy_power_features(signal_data, sfreq)
        spectral_feats = compute_spectral_features(signal_data, sfreq)
        
        # Return as single window (no aggregation needed)
        aggregated_features = {}
        
        for key, value in basic_stats.items():
            aggregated_features[f'{key}_mean'] = value
            aggregated_features[f'{key}_std'] = 0.0
            aggregated_features[f'{key}_median'] = value
            aggregated_features[f'{key}_p5'] = value
            aggregated_features[f'{key}_p95'] = value
        
        for key, value in energy_feats.items():
            aggregated_features[f'{key}_mean'] = value
            aggregated_features[f'{key}_std'] = 0.0
            aggregated_features[f'{key}_median'] = value
            aggregated_features[f'{key}_p5'] = value
            aggregated_features[f'{key}_p95'] = value
        
        for key, value in spectral_feats.items():
            aggregated_features[f'{key}_mean'] = value
            aggregated_features[f'{key}_std'] = 0.0
            aggregated_features[f'{key}_median'] = value
            aggregated_features[f'{key}_p5'] = value
            aggregated_features[f'{key}_p95'] = value
        
        return aggregated_features
    
    # Storage for windowed features
    windowed_basic_stats = []
    windowed_energy = []
    windowed_spectral = []
    
    # Extract windows
    start = 0
    while start + window_samples <= len(signal_data):
        window = signal_data[start:start + window_samples]
        
        # Compute features for this window
        basic_stats = compute_basic_statistical_features(window)
        energy_feats = compute_energy_power_features(window, sfreq)
        spectral_feats = compute_spectral_features(window, sfreq)
        
        windowed_basic_stats.append(basic_stats)
        windowed_energy.append(energy_feats)
        windowed_spectral.append(spectral_feats)
        
        start += step_samples
    
    # Aggregate windowed features
    aggregated_features = {}
    
    # Aggregate basic statistical features
    for key in windowed_basic_stats[0].keys():
        values = [w[key] for w in windowed_basic_stats]
        aggregated_features[f'{key}_mean'] = np.mean(values)
        aggregated_features[f'{key}_std'] = np.std(values)
        aggregated_features[f'{key}_median'] = np.median(values)
        aggregated_features[f'{key}_p5'] = np.percentile(values, 5)
        aggregated_features[f'{key}_p95'] = np.percentile(values, 95)
    
    # Aggregate energy features
    for key in windowed_energy[0].keys():
        values = [w[key] for w in windowed_energy]
        aggregated_features[f'{key}_mean'] = np.mean(values)
        aggregated_features[f'{key}_std'] = np.std(values)
        aggregated_features[f'{key}_median'] = np.median(values)
        aggregated_features[f'{key}_p5'] = np.percentile(values, 5)
        aggregated_features[f'{key}_p95'] = np.percentile(values, 95)
    
    # Aggregate spectral features
    for key in windowed_spectral[0].keys():
        values = [w[key] for w in windowed_spectral]
        aggregated_features[f'{key}_mean'] = np.mean(values)
        aggregated_features[f'{key}_std'] = np.std(values)
        aggregated_features[f'{key}_median'] = np.median(values)
        aggregated_features[f'{key}_p5'] = np.percentile(values, 5)
        aggregated_features[f'{key}_p95'] = np.percentile(values, 95)
    
    return aggregated_features

def compute_all_features_for_channel(channel_data, sfreq):
    """
    Compute all features for a single channel.
    Combines windowed-aggregated features with global features.
    """
    all_features = {}
    
    # 1. Windowed-aggregated features (basic stats, energy, spectral)
    windowed_agg = compute_windowed_aggregated_features(channel_data, sfreq)
    all_features.update(windowed_agg)
    
    # 2. Global nonlinear features (computed on entire signal)
    # nonlinear_feats = compute_nonlinear_features(channel_data)
    # all_features.update(nonlinear_feats)
    
    # 3. Global peak/spike features (computed on entire signal)
    peak_feats = compute_peak_spike_features(channel_data, sfreq)
    all_features.update(peak_feats)
    
    return all_features

def compute_connectivity_features(bipolar_data):
    """
    Compute cross-channel connectivity features.
    Input: bipolar_data of shape (n_channels, n_samples)
    """
    n_channels = bipolar_data.shape[0]
    
    # Correlation coefficient matrix
    corr_matrix = np.corrcoef(bipolar_data)
    
    # Extract upper triangle (excluding diagonal)
    triu_indices = np.triu_indices(n_channels, k=1)
    corr_values = corr_matrix[triu_indices]
    
    features = {}
    features['mean_correlation'] = np.mean(corr_values)
    features['std_correlation'] = np.std(corr_values)
    features['max_correlation'] = np.max(corr_values)
    features['min_correlation'] = np.min(corr_values)
    
    return features

def extract_features_from_edf(edf_path):
    """
    Extract all features from an EDF file.
    Returns feature array of shape (n_channels, n_features).
    """
    # Load bipolar montage
    bipolar_data, sfreq = load_bipolar_montage(edf_path)
    
    if bipolar_data is None:
        return None, None, None
    
    n_channels = bipolar_data.shape[0]
    
    # Compute features for each channel
    channel_features_list = []
    feature_names = None
    
    for ch_idx in range(n_channels):
        channel_data = bipolar_data[ch_idx, :]
        
        # Compute all features for this channel
        features_dict = compute_all_features_for_channel(channel_data, sfreq)
        
        # Store feature names (only once)
        if feature_names is None:
            feature_names = sorted(features_dict.keys())
        
        # Convert to array
        feature_vector = np.array([features_dict[key] for key in feature_names])
        channel_features_list.append(feature_vector)
    
    # Stack into array (n_channels, n_features)
    feature_array = np.array(channel_features_list)
    
    # Add connectivity features (computed across all channels)
    connectivity_feats = compute_connectivity_features(bipolar_data)
    
    # Clean up
    del bipolar_data
    gc.collect()
    
    return feature_array, feature_names, connectivity_feats

def process_all_edf_files(valid_files, df):
    """Process all valid EDF files and extract features."""
    print(f"\nExtracting features from {len(valid_files)} EDF files...")
    
    # Create features directory
    os.makedirs(FEATURES_DIR, exist_ok=True)
    
    metadata = []
    feature_names_global = None
    
    # Count already processed files
    already_processed = 0
    skipped_no_patient = 0
    skipped_errors = 0
    
    for edf_path in tqdm(valid_files, desc="Processing EDF files"):
        # Extract patient and session info
        patient_id, session_id = extract_patient_session_from_path(edf_path)
        
        # Check if already processed
        if is_already_processed(patient_id, session_id):
            already_processed += 1
            
            # Still need to add to metadata if we want complete metadata
            # Try to load existing features to get metadata
            try:
                feature_filename = f"features_{patient_id}_{session_id}.npz"
                feature_path = os.path.join(FEATURES_DIR, feature_filename)
                loaded_data = np.load(feature_path)
                
                # Get patient info from CSV
                patient_row = df[df['BDSPPatientID'] == int(patient_id)]
                if not patient_row.empty:
                    patient_row = patient_row.iloc[0]
                    
                    # Create disorder labels
                    labels = {}
                    for disorder in DISORDER_COLUMNS:
                        labels[disorder] = 0 if pd.isna(patient_row[disorder]) else 1
                    
                    # Get connectivity features
                    connectivity_feats = dict(loaded_data['connectivity'].item())
                    
                    metadata.append({
                        'patient_id': patient_id,
                        'session_id': session_id,
                        'edf_path': edf_path,
                        'feature_file': feature_filename,
                        'labels': labels,
                        'n_channels': loaded_data['features'].shape[0],
                        'n_features': loaded_data['features'].shape[1],
                        'connectivity_features': connectivity_feats
                    })
                    
                    if feature_names_global is None:
                        feature_names_global = list(loaded_data['feature_names'])
            except:
                pass
            
            continue
        
        # Get patient info from CSV
        patient_row = df[df['BDSPPatientID'] == int(patient_id)]
        if patient_row.empty:
            skipped_no_patient += 1
            continue
        
        patient_row = patient_row.iloc[0]
        
        # Create disorder labels
        labels = {}
        for disorder in DISORDER_COLUMNS:
            labels[disorder] = 0 if pd.isna(patient_row[disorder]) else 1
        
        # Extract features
        try:
            feature_array, feature_names, connectivity_feats = extract_features_from_edf(edf_path)
            
            if feature_array is None:
                skipped_errors += 1
                continue
            
            # Store feature names globally
            if feature_names_global is None:
                feature_names_global = feature_names
            
            # Save features as npz
            feature_filename = f"features_{patient_id}_{session_id}.npz"
            feature_path = os.path.join(FEATURES_DIR, feature_filename)
            
            np.savez_compressed(
                feature_path,
                features=feature_array,
                feature_names=feature_names,
                connectivity=connectivity_feats
            )
            
            # Store metadata
            metadata.append({
                'patient_id': patient_id,
                'session_id': session_id,
                'edf_path': edf_path,
                'feature_file': feature_filename,
                'labels': labels,
                'n_channels': feature_array.shape[0],
                'n_features': feature_array.shape[1],
                'connectivity_features': connectivity_feats
            })

            # Clean up
            del feature_array
            gc.collect()
            
        except Exception as e:
            print(f"\nError processing {edf_path}: {e}")
            skipped_errors += 1
            continue

    # Save metadata
    metadata_path = os.path.join(OUTPUT_BASE, 'features_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Save feature names
    if feature_names_global is not None:
        feature_names_path = os.path.join(OUTPUT_BASE, 'feature_names.json')
        with open(feature_names_path, 'w') as f:
            json.dump({
                'per_channel_features': feature_names_global,
                'connectivity_features': list(metadata[0]['connectivity_features'].keys()) if len(metadata) > 0 else []
            }, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Processing Summary:")
    print(f"  Total files: {len(valid_files)}")
    print(f"  Already processed (skipped): {already_processed}")
    print(f"  Newly processed: {len(metadata) - already_processed}")
    print(f"  Skipped (no patient data): {skipped_no_patient}")
    print(f"  Skipped (errors): {skipped_errors}")
    print(f"  Total in metadata: {len(metadata)}")
    print(f"{'='*70}")
    
    if len(metadata) > 0:
        print(f"\nFeatures saved to: {FEATURES_DIR}/")
        print(f"Metadata saved to: {metadata_path}")
        if feature_names_global is not None:
            print(f"Feature names saved to: {feature_names_path}")

        # Create summary
        create_summary_statistics(metadata, feature_names_global)

    return metadata

def create_summary_statistics(metadata, feature_names):
    """Create and save summary statistics."""
    summary = {
        'total_edf_files_processed': len(metadata),
        'n_bipolar_channels': len(C1),
        'n_features_per_channel': len(feature_names) if feature_names else 0,
        'window_size_seconds': WINDOW_SIZE,
        'window_overlap': WINDOW_OVERLAP,
        'bipolar_montage': {
            'C1': C1,
            'C2': C2
        },
        'frequency_bands': FREQ_BANDS,
        'disorder_statistics': {}
    }

    # Count unique patients
    unique_patients = set(meta['patient_id'] for meta in metadata)
    summary['unique_patients'] = len(unique_patients)

    # Disorder statistics
    for disorder in DISORDER_COLUMNS:
        labels = [meta['labels'][disorder] for meta in metadata]
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count

        summary['disorder_statistics'][disorder] = {
            'positive_files': positive_count,
            'negative_files': negative_count,
            'positive_ratio': positive_count / len(labels) if len(labels) > 0 else 0
        }

    # Feature categories
    summary['feature_categories'] = {
        'basic_statistical': 'mean, std, skewness, kurtosis, iqr, percentiles, zero_crossing_rate',
        'energy_power': 'total_energy, rms, line_length, shannon_entropy, hjorth_parameters',
        'spectral': 'band_powers (delta, theta, alpha, beta, gamma), ratios, centroid, entropy, sef95',
        'nonlinear': 'approximate_entropy, sample_entropy, permutation_entropy, hurst_exponent, dfa_alpha, fractal_dimension',
        'peak_spike': 'peak_count, peak_amplitude_stats, inter_spike_intervals, max_slope, tkeo',
        'connectivity': 'correlation_statistics (mean, std, max, min)'
    }

    # Save summary
    summary_path = os.path.join(OUTPUT_BASE, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary statistics saved to: {summary_path}")

    # Print summary to console
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    print(f"Total EDF files processed: {summary['total_edf_files_processed']}")
    print(f"Unique patients: {summary['unique_patients']}")
    print(f"Bipolar channels: {summary['n_bipolar_channels']}")
    print(f"Features per channel: {summary['n_features_per_channel']}")
    print(f"Window size: {WINDOW_SIZE} seconds")
    print(f"Window overlap: {WINDOW_OVERLAP * 100}%")

    print("\nFeature Categories:")
    for category, description in summary['feature_categories'].items():
        print(f"  {category}: {description}")

    print("\nDisorder Distribution:")
    for disorder, stats in summary['disorder_statistics'].items():
        print(f"  {disorder}:")
        print(f"    Positive: {stats['positive_files']} ({stats['positive_ratio']*100:.1f}%)")
        print(f"    Negative: {stats['negative_files']}")

def main():
    """Main execution function."""
    # Create output directory
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    
    # Load CSV
    print("Loading patient data...")
    df = pd.read_csv(CSV_FILE)
    print(f"Loaded {len(df)} patient records.")

    # Step 1: Collect valid EDF files with required bipolar channels
    valid_files = collect_valid_edf_files()

    if len(valid_files) == 0:
        print("No valid EDF files found. Exiting.")
        return

    # Step 2: Process all EDF files and extract features
    metadata = process_all_edf_files(valid_files, df)

    if len(metadata) == 0:
        print("No features extracted. Exiting.")
        return

    print("\n✓ Feature extraction complete!")
    print(f"\nOutput structure:")
    print(f"  {OUTPUT_BASE}/")
    print(f"    ├── features/")
    print(f"    │   ├── features_<patient_id>_<session_id>.npz")
    print(f"    │   └── ...")
    print(f"    ├── features_metadata.json")
    print(f"    ├── feature_names.json")
    print(f"    └── summary.json")

    print("\nTo load features:")
    print("  data = np.load('features/<filename>.npz')")
    print("  features = data['features']  # shape: (n_channels, n_features)")
    print("  feature_names = data['feature_names']")
    print("  connectivity = data['connectivity']")

if __name__ == "__main__":
    main()
import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage


def recover_phase1(mixture: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Phase 1 Signal Recovery: Blind / Single-Channel Denoising.
    
    Suppresses narrowband / frequency-varying tonal interference (sweeps,
    chirps, harmonics) that corrupt the message signal by using Adaptive
    Time-Frequency Spectral Ridge & Peak Suppression (TF-SRS).
    
    Parameters:
        mixture (np.ndarray): 1D array of noisy mixture samples (float32).
        sr (int): Sampling rate in Hz (default 16000).
        
    Returns:
        np.ndarray: 1D array of recovered clean message samples (float32, 80000 samples).
    """
    target_len = len(mixture) if len(mixture) > 0 else 80000
    x = np.asarray(mixture, dtype=np.float32).flatten()
    
    # Handle edge case of silence or extreme signals
    if len(x) == 0 or np.all(x == 0):
        return np.zeros(target_len, dtype=np.float32)
        
    # Replace any non-finite values safely
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # STFT parameters: 2048 window (~128ms) gives 7.8 Hz frequency resolution,
    # 75% overlap (hop = 512 samples / 32ms) ensures seamless time tracking.
    nperseg = 2048
    noverlap = 1536
    
    f, t, Zxx = signal.stft(x, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    
    # Estimate local spectral median floor across frequency bins (15-bin median filter)
    # Speech formants span hundreds of Hz (many bins), whereas interference tones
    # appear as sharp, localized spectral spikes (> 6 dB above the local formant floor).
    med_mag = ndimage.median_filter(mag, size=(15, 1))
    ratio = mag / (med_mag + 1e-12)
    ratio_db = 20.0 * np.log10(ratio + 1e-12)
    
    # Identify anomaly peak bins that strongly exceed the local floor
    thresh_db = 6.0
    spike_mask = ratio_db > thresh_db
    
    # Replace the anomalous interference spikes with the smooth local spectral floor
    clean_mag = np.where(spike_mask, med_mag, mag)
    
    # Invert back to time domain with Inverse STFT
    Zxx_clean = clean_mag * np.exp(1j * phase)
    _, x_rec = signal.istft(Zxx_clean, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    # Ensure exact sample duration match (80,000 samples)
    if len(x_rec) < target_len:
        x_rec = np.pad(x_rec, (0, target_len - len(x_rec)))
    else:
        x_rec = x_rec[:target_len]
        
    # Ensure finite float32 values within original dynamic range
    x_rec = np.nan_to_num(x_rec, nan=0.0, posinf=1.0, neginf=-1.0)
    x_rec = np.clip(x_rec, -1.0, 1.0)
    return np.asarray(x_rec, dtype=np.float32)


def recover_phase2(mixture: np.ndarray, reference: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Phase 2 Signal Recovery: Reference-Assisted Adaptive Noise Cancellation.
    (To be expanded in Phase 2)
    """
    raise NotImplementedError("Phase 2 will be implemented next.")


def recover_signal(mixture: np.ndarray, reference: np.ndarray = None, sr: int = 16000) -> np.ndarray:
    """
    Unified entry point for both phases.
    Auto-detects whether an auxiliary reference signal is provided.
    """
    if reference is None:
        return recover_phase1(mixture, sr=sr)
    else:
        return recover_phase2(mixture, reference, sr=sr)

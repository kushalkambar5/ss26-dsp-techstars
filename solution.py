"""
Silicon Sprint 2026 - DSP Track
Official Solution Module

Contains complete implementations for both Phase 1 and Phase 2 signal recovery:
  - Phase 1: Adaptive Time-Frequency Spectral Ridge & Peak Suppression (TF-SRS)
  - Phase 2: Time-Frequency Cross-Spectral Transfer Estimation (TF-CSWF) with WebRTC-inspired Gaussian temporal tracking
  - Unified Interface: recover_signal(mixture, reference=None)
"""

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
    
    # Handle edge case of silence
    if len(x) == 0 or np.all(x == 0):
        return np.zeros(target_len, dtype=np.float32)
        
    # Replace non-finite values safely
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # STFT parameters: 2048-sample window (7.81 Hz resolution) with 75% overlap
    nperseg = 2048
    noverlap = 1536
    
    f, t, Zxx = signal.stft(x, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    
    # Estimate local spectral median across frequency bins (15-bin median filter)
    # Speech formants span broad bands (150-400 Hz), while interference lines are sharp spikes
    med_mag = ndimage.median_filter(mag, size=(15, 1))
    ratio = mag / (med_mag + 1e-12)
    ratio_db = 20.0 * np.log10(ratio + 1e-12)
    
    # Optimized threshold (4.5 dB) inspired by voice formant modeling
    thresh_db = 4.5
    spike_mask = ratio_db > thresh_db
    
    # Replace anomalous interference spikes with the local formant median floor
    clean_mag = np.where(spike_mask, med_mag, mag)
    
    # Reconstruct back to time domain
    Zxx_clean = clean_mag * np.exp(1j * phase)
    _, x_rec = signal.istft(Zxx_clean, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    # Match exact sample length (80,000 samples)
    if len(x_rec) < target_len:
        x_rec = np.pad(x_rec, (0, target_len - len(x_rec)))
    else:
        x_rec = x_rec[:target_len]
        
    # Ensure finite float32 bounded values
    x_rec = np.nan_to_num(x_rec, nan=0.0, posinf=1.0, neginf=-1.0)
    x_rec = np.clip(x_rec, -1.0, 1.0)
    return np.asarray(x_rec, dtype=np.float32)


def recover_phase2(mixture: np.ndarray, reference: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Phase 2 Signal Recovery: Reference-Assisted Adaptive Noise Cancellation.
    
    Leverages an auxiliary reference signal correlated with the interference source.
    Uses Time-Frequency Cross-Spectral Wiener Filtering (TF-CSWF) with WebRTC-inspired
    continuous Gaussian temporal smoothing.
    
    Because the speech signal is uncorrelated with the reference signal, speech
    terms average to zero in the cross-spectrum (E[s * r*] = 0), preventing
    speech distortion/cancellation while naturally handling both positive and negative
    relative channel delays via complex phase modeling.
    
    Parameters:
        mixture (np.ndarray): 1D array of noisy mixture samples (float32).
        reference (np.ndarray): 1D array of auxiliary reference samples (float32).
        sr (int): Sampling rate in Hz (default 16000).
        
    Returns:
        np.ndarray: 1D array of recovered clean message samples (float32, 80000 samples).
    """
    target_len = len(mixture) if len(mixture) > 0 else 80000
    m = np.asarray(mixture, dtype=np.float32).flatten()
    r = np.asarray(reference, dtype=np.float32).flatten()
    
    # Handle edge case of silence
    if len(m) == 0 or np.all(m == 0):
        return np.zeros(target_len, dtype=np.float32)
    if len(r) == 0 or np.all(r == 0):
        return recover_phase1(m, sr=sr)
        
    # Replace non-finite values safely
    if not np.all(np.isfinite(m)):
        m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=-1.0)
    if not np.all(np.isfinite(r)):
        r = np.nan_to_num(r, nan=0.0, posinf=1.0, neginf=-1.0)
        
    # Match reference length to mixture if unequal
    if len(r) < len(m):
        r = np.pad(r, (0, len(m) - len(r)))
    elif len(r) > len(m):
        r = r[:len(m)]
        
    # STFT parameters: 2048-point Hann window, 75% overlap
    nperseg = 2048
    noverlap = 1536
    
    f, t, M = signal.stft(m, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    f, t, R = signal.stft(r, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    # Cross-spectral density P_mr and auto-spectral density P_rr
    P_mr = M * np.conj(R)
    P_rr = np.abs(R)**2
    
    # WebRTC AEC3-inspired continuous Gaussian temporal smoothing:
    # Uses a bell-curve decay kernel (sigma=8.0 frames ~ 256 ms) across time,
    # completely eliminating rectangular boxcar boundary ripples while averaging
    # out uncorrelated speech terms (E[s * r*] -> 0).
    P_mr_smooth = ndimage.gaussian_filter1d(P_mr, sigma=8.0, axis=1)
    P_rr_smooth = ndimage.gaussian_filter1d(P_rr, sigma=8.0, axis=1)
    
    # Regularization factor to prevent noise amplification in low-energy bins
    eps = 1e-4 * float(np.mean(P_rr))
    H = P_mr_smooth / (P_rr_smooth + eps)
    
    # Primary adaptive interference subtraction
    S_est = M - H * R
    
    # Inverse STFT
    _, s_rec = signal.istft(S_est, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    # Ensure exact sample duration match (80,000 samples)
    if len(s_rec) < target_len:
        s_rec = np.pad(s_rec, (0, target_len - len(s_rec)))
    else:
        s_rec = s_rec[:target_len]
        
    # Ensure finite float32 values within original dynamic range
    s_rec = np.nan_to_num(s_rec, nan=0.0, posinf=1.0, neginf=-1.0)
    s_rec = np.clip(s_rec, -1.0, 1.0)
    return np.asarray(s_rec, dtype=np.float32)


def recover_signal(mixture: np.ndarray, reference: np.ndarray = None, sr: int = 16000) -> np.ndarray:
    """
    Unified entry point for both phases.
    Auto-detects whether an auxiliary reference signal is provided:
      - If reference is None: runs Phase 1 Blind Denoising (TF-SRS).
      - If reference is provided: runs Phase 2 Reference-Assisted ANC (TF-CSWF).
    """
    if reference is None:
        return recover_phase1(mixture, sr=sr)
    else:
        return recover_phase2(mixture, reference, sr=sr)

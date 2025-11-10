import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io.wavfile import read
import librosa
from librosa.filters import mel as librosa_mel_fn
from librosa.util import normalize

MAX_WAV_VALUE = 32768.0
# Define an accent map to convert accent strings to integer labels
ACCENT_MAP = {"native": 0, "foreign": 1}  # native - english, foreign - indian

class AccentDataset(Dataset):
    def __init__(self, encoder_dir, wav_dir, file_list, accent_tags,
                 sample_rate=16000, 
                 n_fft=1280, 
                 num_mels=80, 
                 hop_length=1280, 
                 win_length=1280):
        """
        Args:
            encoder_dir (str): Directory with encoder output .npy files.
            wav_dir (str): Directory with corresponding wav files.
            file_list (list of str): List of file base names (without extension).
            accent_tags (list of str): List of accent tags (e.g., "native", "foreign").
            sample_rate (int): Expected sample rate.
            n_fft (int): FFT size.
            num_mels (int): Number of mel bands.
            hop_length (int): Hop length for STFT.
            win_length (int): Window length for STFT.
        """
        self.encoder_dir = encoder_dir
        self.wav_dir = wav_dir
        self.file_list = file_list
        self.accent_tags = accent_tags
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.num_mels = num_mels
        self.hop_length = hop_length
        self.win_length = win_length
        # Precompute mel filter bank (if needed)
        self.mel_basis = librosa_mel_fn(sr=sample_rate, n_fft=n_fft, n_mels=num_mels)

    def __len__(self):
        return len(self.file_list)

    def compute_mel(self, wav):
        mel_spec = librosa.feature.melspectrogram(
            y=wav,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.num_mels,
            power=1.0
        )
        mel_spec = np.log(np.clip(mel_spec, a_min=1e-5, a_max=None))
        return mel_spec

    def __getitem__(self, idx):
        base_name = self.file_list[idx]
        accent = self.accent_tags[idx]
        accent_label = torch.tensor(ACCENT_MAP[accent], dtype=torch.long)
        
        # Load encoder output
        encoder_path = os.path.join(self.encoder_dir, base_name + "_encoder_output.npy")
        encoder_output = np.load(encoder_path)
        # Convert to tensor and transpose to (D, T)
        encoder_output = torch.tensor(encoder_output, dtype=torch.float32).transpose(0, 1) # (D, 1, T) 
        encoder_output = encoder_output.squeeze(1)
        
        
        # Load waveform
        wav_path = os.path.join(self.wav_dir, base_name + ".wav")
        sr, wav = read(wav_path)
        if wav.dtype == np.int16:
            wav = wav.astype(np.float32) / MAX_WAV_VALUE
        wav = normalize(wav)
        if sr != self.sample_rate:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sample_rate)
        
        # Compute mel spectrogram and convert to tensor (shape: (n_mels, T))
        mel_spec = self.compute_mel(wav)
        mel_spec = torch.tensor(mel_spec, dtype=torch.float32)
        
        inputs = (encoder_output, mel_spec)
        targets = (mel_spec, accent_label)
        return inputs, targets
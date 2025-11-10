import torch
from torch.nn.utils.rnn import pad_sequence

def collate_accent_batch(batch):
    """
    Collate function to pad variable-length sequences for a batch.
    Each sample in the batch is a tuple: ((encoder_output, mel_in), (mel_target, accent))
    The encoder output and mel spectrograms are assumed to be torch.Tensors.
    """
    encoder_outs, mels_in, mels_out, accents = [], [], [], []

    for (enc, mel_in), (mel_out, accent) in batch:
        # enc: (D, T), mel: (n_mels, T)
        # For padding, transpose to (T, D) and (T, n_mels)
        encoder_outs.append(enc.t())   # becomes (T, D)
        mels_in.append(mel_in.t())       # becomes (T, n_mels)
        mels_out.append(mel_out.t())     # becomes (T, n_mels)
        accents.append(accent)

    # Pad sequences along the time dimension (T)
    padded_enc = pad_sequence(encoder_outs, batch_first=True)   # (B, T, D)
    padded_mel_in = pad_sequence(mels_in, batch_first=True)       # (B, T, n_mels)
    padded_mel_out = pad_sequence(mels_out, batch_first=True)     # (B, T, n_mels)
    
    # Transpose back to (B, D, T) and (B, n_mels, T)
    padded_enc = padded_enc.transpose(1, 2)
    padded_mel_in = padded_mel_in.transpose(1, 2)
    padded_mel_out = padded_mel_out.transpose(1, 2)
    
    accents = torch.stack(accents)
    
    return (padded_enc, padded_mel_in), (padded_mel_out, accents)
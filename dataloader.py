from torch.utils.data import DataLoader
from dataset import AccentDataset
from collate import collate_accent_batch

def get_train_dataloader(config):
    dataset = AccentDataset(
        encoder_dir=config["train_dataset"]["encoder_dir"],
        wav_dir=config["train_dataset"]["wav_dir"],
        file_list=config["train_dataset"]["file_list"],
        accent_tags=config["train_dataset"]["accent_tags"],
        sample_rate=config["audio"]["sample_rate"],
        n_fft=config["audio"]["n_fft"],
        num_mels=config["audio"]["num_mels"],
        hop_length=config["audio"]["hop_length"],
        win_length=config["audio"]["win_length"]
    )

    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_accent_batch
    )
    return loader

def get_val_dataloader(config):
    dataset = AccentDataset(
        encoder_dir=config["val_dataset"]["encoder_dir"],
        wav_dir=config["val_dataset"]["wav_dir"],
        file_list=config["val_dataset"]["file_list"],
        accent_tags=config["val_dataset"]["accent_tags"],
        sample_rate=config["audio"]["sample_rate"],
        n_fft=config["audio"]["n_fft"],
        num_mels=config["audio"]["num_mels"],
        hop_length=config["audio"]["hop_length"],
        win_length=config["audio"]["win_length"]
    )

    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_accent_batch
    )
    return loader
import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

from AccentConversion import AccentConversionModel
from utils.dataloader import get_train_dataloader, get_val_dataloader  # Implement these to load your data

def train_loop(model, dataloader, optimizer, criterion_recon, criterion_classif, device):
    model.train()
    running_loss = 0.0
    for batch in dataloader:
        # Expect batch = ((content_emb, audio_signal), (target_mel, accent_label))
        (content_emb, audio_signal), (target_mel, accent_label) = batch

        content_emb = content_emb.to(device)         # Shape: (B, feat, T)
        audio_signal = audio_signal.to(device)         # Shape: (B, T, mel)
        target_mel = target_mel.to(device)             # Shape: (B, mel, T)
        accent_label = accent_label.to(device)         # Shape: (B,)
        
        batch_size = content_emb.size(0)
        lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=device)

        optimizer.zero_grad()
        final_output, accent_pred, _ = model(content_emb, audio_signal, lengths)
        loss_recon = criterion_recon(final_output, target_mel)
        loss_classif = criterion_classif(accent_pred, accent_label)
        loss = loss_recon + loss_classif
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    return running_loss / len(dataloader)

def validate_loop(model, dataloader, criterion_recon, criterion_classif, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            (content_emb, audio_signal), (target_mel, accent_label) = batch

            content_emb = content_emb.to(device)
            audio_signal = audio_signal.to(device)
            target_mel = target_mel.to(device)
            accent_label = accent_label.to(device)

            batch_size = content_emb.size(0)
            lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=device)

            final_output, accent_pred, _ = model(content_emb, audio_signal, lengths)
            loss_recon = criterion_recon(final_output, target_mel)
            loss_classif = criterion_classif(accent_pred, accent_label)
            loss = loss_recon + loss_classif

            val_loss += loss.item()
    return val_loss / len(dataloader)

def save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pt")
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")

def load_checkpoint(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint['val_loss']
    print(f"Loaded checkpoint from {checkpoint_path} (epoch {checkpoint['epoch']})")
    return start_epoch, best_val_loss

def main():
    # Load configuration from YAML
    with open("accent_conversion_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    print("Config loaded:", config)

    # Instantiate the model
    model = AccentConversionModel(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Create optimizer and loss functions
    optimizer = optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"])
    criterion_recon = nn.L1Loss()
    criterion_classif = nn.CrossEntropyLoss()

    # Create dataloaders (you need to implement these functions)
    train_dataloader = get_train_dataloader(config)
    val_dataloader = get_val_dataloader(config)

    num_epochs = config["training"]["epochs"]
    checkpoint_dir = config["training"].get("checkpoint_dir", "./checkpoints")
    best_val_loss = float('inf')
    start_epoch = 1

    # Optionally, load from a checkpoint
    # checkpoint_path = "./checkpoints/model_epoch_10.pt"
    # if os.path.exists(checkpoint_path):
    #     start_epoch, best_val_loss = load_checkpoint(model, optimizer, checkpoint_path, device)

    for epoch in range(start_epoch, num_epochs + 1):
        train_loss = train_loop(model, train_dataloader, optimizer, criterion_recon, criterion_classif, device)
        val_loss = validate_loop(model, val_dataloader, criterion_recon, criterion_classif, device)
        print(f"Epoch {epoch}/{num_epochs} -- Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save checkpoint if validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_dir)

if __name__ == "__main__":
    main()
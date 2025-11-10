import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import ConformerDecoder, StyleEncoder, AdversarialAccentModel, AuxiliaryEncoder

class AccentConversionModel(nn.Module):
    def __init__(self, config):
        super(AccentConversionModel, self).__init__()
        
        # Content encoder parameters
        self.content_encoder = ConformerDecoder(
            feat_in = config["content_encoder"]["feat_in"],          # e.g., 512
            n_layers = config["content_encoder"]["n_layers"],        # e.g., 3
            d_model = config["content_encoder"]["d_model"],          # e.g., 512
            feat_out = config["content_encoder"]["feat_out"],        # e.g., -1 (default)
            self_attention_model = config["content_encoder"]["self_attention_model"],  # e.g., "mha"
            n_heads = config["content_encoder"]["n_heads"],          # e.g., 4
            conv_kernel_size = config["content_encoder"]["conv_kernel_size"],  # e.g., 9
            conv_norm_type = config["content_encoder"]["conv_norm_type"],      # e.g., 'batch_norm'
            conv_context_size = config["content_encoder"]["conv_context_size"],  # e.g., "causal"
            att_context_size = config["content_encoder"]["att_context_size"],    # e.g., [70, 0]
        )
        
        # Style encoder parameters
        self.style_encoder = StyleEncoder(
            idim = config["style_encoder"]["idim"],                    # e.g., 80
            gst_tokens = config["style_encoder"]["gst_tokens"],        # e.g., 20
            gst_token_dim = config["style_encoder"]["gst_token_dim"],    # e.g., 256
            gst_heads = config["style_encoder"]["gst_heads"],          # e.g., 4
            conv_layers = config["style_encoder"]["conv_layers"],      # e.g., 4
            conv_chans_list = config["style_encoder"]["conv_chans_list"],  # e.g., [16, 32, 64, 128]
            conv_kernel_size = config["style_encoder"]["conv_kernel_size"],  # e.g., 3
            conv_stride = config["style_encoder"]["conv_stride"],      # e.g., 2
            gru_layers = config["style_encoder"]["gru_layers"],        # e.g., 1
            gru_units = config["style_encoder"]["gru_units"]           # e.g., 256
        )
        
        # Accent classifier parameters
        self.accent_classifier = AdversarialAccentModel(
            output_dim = config["accent_classifier"]["output_dim"],    # e.g., 512
            num_accents = config["accent_classifier"]["num_accents"],  # e.g., 2
            grl_alpha = config["accent_classifier"]["grl_alpha"]       # e.g., 1.0
        )
        
        # Accent decoder parameters
        self.accent_decoder = ConformerDecoder(
            feat_in = config["accent_decoder"]["feat_in"],            # e.g., 768
            n_layers = config["accent_decoder"]["n_layers"],          # e.g., 3
            d_model = config["accent_decoder"]["d_model"],            # e.g., 512
            feat_out = config["accent_decoder"]["feat_out"],          # e.g., 80
            self_attention_model = config["accent_decoder"]["self_attention_model"],  # e.g., "mha"
            n_heads = config["accent_decoder"]["n_heads"],            # e.g., 4
            conv_kernel_size = config["accent_decoder"]["conv_kernel_size"],  # e.g., 9
            conv_norm_type = config["accent_decoder"]["conv_norm_type"],      # e.g., 'batch_norm'
            conv_context_size = config["accent_decoder"]["conv_context_size"],  # e.g., "causal"
            att_context_size = config["accent_decoder"]["att_context_size"]     # e.g., [70, 0]
        )
        
        # Auxiliary encoder parameters
        self.auxiliary_encoder = AuxiliaryEncoder(
            in_channels = config["auxiliary_encoder"]["in_channels"],   # e.g., 80
            hidden_sizes = config["auxiliary_encoder"]["hidden_sizes"],  # e.g., [128, 128, 128, 16]
            kernel_size = config["auxiliary_encoder"]["kernel_size"]     # e.g., 3
        )
        
        # Auxiliary decoder parameters
        self.auxiliary_decoder = ConformerDecoder(
            feat_in = config["auxiliary_decoder"]["feat_in"],           # e.g., 768+16 = 784 (or adjust as needed)
            n_layers = config["auxiliary_decoder"]["n_layers"],         # e.g., 3
            d_model = config["auxiliary_decoder"]["d_model"],           # e.g., 512
            feat_out = config["auxiliary_decoder"]["feat_out"],         # e.g., 80
            self_attention_model = config["auxiliary_decoder"]["self_attention_model"],  # e.g., "mha"
            n_heads = config["auxiliary_decoder"]["n_heads"],           # e.g., 4
            conv_kernel_size = config["auxiliary_decoder"]["conv_kernel_size"],  # e.g., 9
            conv_norm_type = config["auxiliary_decoder"]["conv_norm_type"],      # e.g., 'batch_norm'
            conv_context_size = config["auxiliary_decoder"]["conv_context_size"],  # e.g., "causal"
            att_context_size = config["auxiliary_decoder"]["att_context_size"]     # e.g., [70, 0]
        )
        
    def forward(self, content_emb, audio_signal, lengths):
        """
        Args:
          content_emb: Tensor of shape (B, feat, T) containing content features.
          audio_signal: Tensor of shape (B, T, mel) for mel-spectrogram (for style extraction).
          lengths: Tensor of shape (B,) with lengths of sequences.
          
        Returns:
          final_output: Output mel spectrogram (accent converted).
          accent_pred: Accent classification prediction.
          lengths: Updated lengths.
        """
        # 1. Content encoding (expects input shape: (B, feat, T))
        content_out, lengths = self.content_encoder(content_emb, lengths)
        
        # content_out shape: (B, T, d_model) or similar
        
        # 2. Accent classification on the content representation
        accent_pred = self.accent_classifier(content_out)
        
        
        # 3. Style encoding: extract style representation from the audio signal
        # audio_signal shape: (B, T, mel)
        
        ref_emb, style_emb = self.style_encoder(audio_signal.transpose(1, 2))
        # style_emb shape: (B, style_dim)
        style_emb_exp = style_emb.unsqueeze(1).expand(-1, content_out.size(1), -1)
        
        
        # 4. Concatenate content representation with style embedding
        accent_emb = torch.cat((content_out, style_emb_exp), dim=-1)  # shape: (B, T, d_model + style_dim)
        accent_emb = accent_emb.transpose(1, 2)  # shape: (B, feature, T) for the decoder
        
        
        # 5. Pass through accent decoder
        accent_out, lengths = self.accent_decoder(accent_emb, lengths)
        # accent_out shape: (B, C, T) where C is the output feature dimension
        
        # 6. Auxiliary stream: process audio signal through auxiliary encoder
        # Auxiliary encoder expects input of shape (B, in_channels, T)
        auxiliary_emb = self.auxiliary_encoder(audio_signal)
        # auxiliary_emb shape: (B, aux_dim, T)
  
        # 7. Concatenate accent decoder output with auxiliary encoder output (along channel dimension)
        combined_emb = torch.cat((accent_emb, auxiliary_emb), dim=1)  # shape: (B, C + aux_dim, T)

        # 8. Pass through auxiliary decoder to produce the final mel spectrogram
        auxiliary_out, lengths = self.auxiliary_decoder(combined_emb, lengths)
        # final_output shape: (B, mel, T) -- should match the target mel spectrogram
   
        return accent_out.transpose(1, 2), auxiliary_out.transpose(1,2), accent_pred, lengths

    def train_epoch(self, dataloader, optimizer, criterion_recon, criterion_classif, device):
        """
        Performs one epoch of training.
        
        Args:
          dataloader: DataLoader yielding batches of (inputs, targets)
            where inputs = (content_emb, audio_signal) and
                  targets = (target_mel, accent_label).
          optimizer: Optimizer.
          criterion_recon: Reconstruction loss (e.g., L1Loss) for mel spectrogram.
          criterion_classif: Classification loss (e.g., CrossEntropyLoss) for accent.
          device: torch.device on which to run.
          
        Returns:
          Average loss over the epoch.
        """
        self.train()
        epoch_loss = 0.0
        for batch in dataloader:
            (content_emb, audio_signal), (target_mel, accent_label) = batch
            content_emb = content_emb.to(device)       # Shape: (B, feat, T)
            audio_signal = audio_signal.to(device)       # Shape: (B, T, mel)
            target_mel = target_mel.to(device)           # Shape: (B, mel, T)
            accent_label = accent_label.to(device)       # Shape: (B,)
            batch_size = content_emb.size(0)
            lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=device)
            
            optimizer.zero_grad()
            final_output, accent_pred, lengths = self.forward(content_emb, audio_signal, lengths)
            loss_recon = criterion_recon(final_output, target_mel)
            loss_classif = criterion_classif(accent_pred, accent_label)
            loss = loss_recon + loss_classif
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        return epoch_loss / len(dataloader)
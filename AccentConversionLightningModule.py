import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim

from AccentConversion import AccentConversionModel

class AccentConversionLightningModule(pl.LightningModule):
    def __init__(self, config):
        """
        Args:
            config (dict): Configuration dictionary containing hyperparameters.
        """
        super(AccentConversionLightningModule, self).__init__()
        self.save_hyperparameters(config)
        self.model = AccentConversionModel(config)
        self.criterion_recon = nn.L1Loss()
        self.criterion_classif = nn.CrossEntropyLoss()

    def forward(self, content_emb, audio_signal, lengths):
        return self.model(content_emb, audio_signal, lengths)

    def compute_recon_loss(self, accent_out, auxilary_out, target_mel, accent_label):
        """
        Compute reconstruction loss conditioned on accent label:
        - If accent_label == 0 (native), use accent_out
        - Else, use auxilary_out
        """
        # Create a mask: (B, 1, 1) for broadcasting
        mask = accent_label.unsqueeze(1).unsqueeze(2).float()  # shape: (B, 1, 1)

        # Compute per-sample loss using both outputs
        loss_native = self.criterion_recon(accent_out, target_mel)
        loss_foreign = self.criterion_recon(auxilary_out, target_mel)

        # Combine the losses based on mask
        recon_loss = (1 - mask) * loss_native + loss_foreign 
        #                ^-- native accent       ^-- for all data
        return recon_loss.mean()

    def training_step(self, batch, batch_idx):
        (content_emb, audio_signal), (target_mel, accent_label) = batch
        batch_size = content_emb.size(0)
        lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=self.device)

        accent_out, auxilary_out, accent_pred, _ = self.model(content_emb, audio_signal, lengths)

        # Compute adaptive reconstruction loss
        loss_recon = self.compute_recon_loss(accent_out, auxilary_out, target_mel, accent_label)
        loss_classif = self.criterion_classif(accent_pred, accent_label)

        loss = loss_recon + loss_classif

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_loss_recon", loss_recon, prog_bar=False)
        self.log("train_loss_classif", loss_classif, prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        (content_emb, audio_signal), (target_mel, accent_label) = batch
        batch_size = content_emb.size(0)
        lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=self.device)

        accent_out, auxilary_out, accent_pred, _ = self.model(content_emb, audio_signal, lengths)

        loss_recon = self.compute_recon_loss(accent_out, auxilary_out, target_mel, accent_label)
        loss_classif = self.criterion_classif(accent_pred, accent_label)
        loss = loss_recon + loss_classif

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_loss_recon", loss_recon, prog_bar=False)
        self.log("val_loss_classif", loss_classif, prog_bar=False)
        return loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=self.hparams["training"]["learning_rate"])
        return optimizer


# import pytorch_lightning as pl
# import torch
# import torch.nn as nn
# import torch.optim as optim

# from AccentConversion import AccentConversionModel

# class AccentConversionLightningModule(pl.LightningModule):
#     def __init__(self, config):
#         """
#         Args:
#             config (dict): Configuration dictionary containing hyperparameters.
#         """
#         super(AccentConversionLightningModule, self).__init__()
#         self.save_hyperparameters(config)
#         self.model = AccentConversionModel(config)
#         self.criterion_recon = nn.L1Loss()
#         self.criterion_classif = nn.CrossEntropyLoss()

#     def forward(self, content_emb, audio_signal, lengths):
#         return self.model(content_emb, audio_signal, lengths)

#     def training_step(self, batch, batch_idx):
#         # Expect batch to be ((content_emb, audio_signal), (target_mel, accent_label))
#         (content_emb, audio_signal), (target_mel, accent_label) = batch
#         batch_size = content_emb.size(0)
#         # Create lengths tensor (assuming all samples in the batch have the same length)
#         lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=self.device)

#         accent_out, auxilary_out, accent_pred, _ = self.model(content_emb, audio_signal, lengths)
        
#         # print(final_output.shape, target_mel.shape)
#         # print(accent_pred.shape, accent_label.shape)
        
#         loss_recon = self.criterion_recon(final_output, target_mel)
#         loss_classif = self.criterion_classif(accent_pred, accent_label)
#         loss = loss_recon + loss_classif

#         self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
#         return loss

#     def validation_step(self, batch, batch_idx):
#         (content_emb, audio_signal), (target_mel, accent_label) = batch
#         batch_size = content_emb.size(0)
#         lengths = torch.full((batch_size,), content_emb.size(2), dtype=torch.long, device=self.device)

#         final_output, accent_pred, _ = self.model(content_emb, audio_signal, lengths)
#         loss_recon = self.criterion_recon(final_output, target_mel)
#         loss_classif = self.criterion_classif(accent_pred, accent_label)
#         loss = loss_recon + loss_classif

#         self.log("val_loss", loss, prog_bar=True)
#         return loss

#     def configure_optimizers(self):
#         optimizer = optim.AdamW(self.model.parameters(), lr=self.hparams["training"]["learning_rate"])
#         return optimizer
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from tqdm import tqdm
from e2cnn import gspaces
from e2cnn import nn as enn
from torch.utils.data import Dataset
import h5py
import os
from torch.utils.data import Dataset



class TemporalEncoder(nn.Module):
    """
    A TCN that preserves the time dimension.
    Input:  (B, 1, T)
    Output: (B, C_t, T)
    """
    def __init__(self, channels=8):
        super().__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(8, channels, kernel_size=5, padding=2),
            nn.ReLU()
        )

    def forward(self, x):
        # x: (B,1,T)
        #print('TCN encoder 0:', x.size())
        x = self.tcn(x)   # (B,C_t,T)
        #print('TCN encoder 1:', x.size())
        return x

class TemporalDecoder(nn.Module):
    """
    TCN decoder to reconstruct full time dimension.
    Input:  (B, C_t, T)
    Output: (B, 1, T)
    """
    def __init__(self, channels=8):
        super().__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(channels, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(8, 1, kernel_size=5, padding=2)
        )

    def forward(self, x):
        #print('TCN decoder 0:', x.size())
        x = self.tcn(x)   # (B,C_t,T)
        #print('TCN decoder 1:', x.size())
        return x


class GCNNEncoder(nn.Module):
    def __init__(self, in_channels, hidden=32):
        super().__init__()
        self.r2_act = gspaces.Rot2dOnR2(N=4)   # C4 symmetry

        #in_type  = enn.FieldType(self.r2_act, in_channels * [self.r2_act.trivial_repr])
        #h_type   = enn.FieldType(self.r2_act, hidden * [self.r2_act.regular_repr])
        #h2_type  = enn.FieldType(self.r2_act, (hidden*2) * [self.r2_act.regular_repr])
        #out_type = enn.FieldType(self.r2_act, (hidden*4) * [self.r2_act.regular_repr])

        in_type  = enn.FieldType(self.r2_act, in_channels * [self.r2_act.trivial_repr])
        h_type   = enn.FieldType(self.r2_act, (hidden*4) * [self.r2_act.regular_repr])
        h2_type  = enn.FieldType(self.r2_act, (hidden*2) * [self.r2_act.regular_repr])
        out_type = enn.FieldType(self.r2_act, (hidden) * [self.r2_act.regular_repr])


        self.block1 = enn.SequentialModule(
            enn.R2Conv(in_type, h_type, kernel_size=3, padding=1),
            enn.ReLU(h_type)
        )

        self.block2 = enn.SequentialModule(
            enn.R2Conv(h_type, h2_type, kernel_size=3, padding=1, stride=2),
            enn.ReLU(h2_type)
        )

        self.block3 = enn.SequentialModule(
            enn.R2Conv(h2_type, out_type, kernel_size=3, padding=1),
            enn.ReLU(out_type)
        )

        self.out_type = out_type

    def forward(self, x):
        """
        x: enn.GeometricTensor of shape (B, in_channels, H, W)
        """
        #print('GCNN block 0:', x.size())
        x = self.block1(x)
        #print('GCNN block 1:', x.size())
        x = self.block2(x)
        #print('GCNN block 2:', x.size())
        x = self.block3(x)
        #print('GCNN block 3:', x.size())
        return x

class GCNNDecoder(nn.Module):
    def __init__(self, in_type, Ct=8, T=100, hidden=32):
        super().__init__()
        self.r2_act = in_type.gspace

        # number of output channels = Ct * T
        out_channels = Ct * T

        h2_type  = enn.FieldType(self.r2_act, (hidden*2) * [self.r2_act.regular_repr])
        h_type   = enn.FieldType(self.r2_act, (hidden*4) * [self.r2_act.regular_repr])
        out_type = enn.FieldType(self.r2_act, out_channels * [self.r2_act.trivial_repr])
        
        #h2_type  = enn.FieldType(self.r2_act, (hidden*2) * [self.r2_act.regular_repr])
        #h_type   = enn.FieldType(self.r2_act, hidden * [self.r2_act.regular_repr])
        #out_type = enn.FieldType(self.r2_act, out_channels * [self.r2_act.trivial_repr])

        self.block1 = enn.SequentialModule(
            enn.R2Conv(in_type, h2_type, kernel_size=3, padding=1),
            enn.ReLU(h2_type)
        )
        
        self.block2 = enn.SequentialModule(
             enn.R2Upsampling(h2_type, scale_factor=2),
        #    enn.R2Conv(h2_type, h_type, kernel_size=3, padding=1),
             #enn.ReLU(h_type)
        )

        self.block3 = enn.SequentialModule(
            enn.R2Conv(h2_type, out_type, kernel_size=3, padding=1)
        )

        self.out_type = out_type

    def forward(self, x):
        #print('GCNN-d block 0:', x.size())
        x = self.block1(x)
        #print('GCNN-d block 1:', x.size())
        x = self.block2(x)
        #print('GCNN-d block 2:', x.size())
        x = self.block3(x)
        #print('GCNN-d block 3:', x.size())
        return x
        
class SpatioTemporalAutoencoderFull(nn.Module):
    def __init__(self, tcn_channels=8, hidden=32, T=100):
        super().__init__()
        
        self.T = T
        self.Ct = tcn_channels

        self.temporal_encoder = TemporalEncoder(channels=tcn_channels)
        self.temporal_decoder = TemporalDecoder(channels=tcn_channels)

        # Build C4 space
        self.r2_act = gspaces.Rot2dOnR2(N=4)
        in_type  = enn.FieldType(self.r2_act, (tcn_channels*T) * [self.r2_act.trivial_repr])

        # Spatial GCNN encoder/decoder
        self.encoder = GCNNEncoder(in_channels=tcn_channels*T, hidden=hidden)
        self.decoder = GCNNDecoder(self.encoder.out_type, hidden=hidden)

        self.in_type = in_type

    def forward(self, x):
        """
        x: (B,24,24,100)
        """

        B,H,W,T = x.shape

        # --- Temporal encode per pixel ---
        x = x.reshape(B*H*W, 1, T)
        t_feat = self.temporal_encoder(x)   # (B*H*W, Ct, T)
        t_feat = t_feat.reshape(B, H, W, self.Ct, T)

        # reorder to (B, Ct*T, H, W)
        t_feat = t_feat.permute(0,3,4,1,2).reshape(B, self.Ct*self.T, H, W)

        ##print('temporal encoded size:', t_feat.size())

        # --- Wrap for GCNN ---
        g_x = enn.GeometricTensor(t_feat, self.in_type)

        # --- Spatial GCNN encoder ---
        latent = self.encoder(g_x)
        ##print('latent GCNN encoded size:', latent.size())

        # --- Spatial GCNN decoder ---
        dec = self.decoder(latent)
        dec = dec.tensor  # (B, Ct*T, H, W)

        # --- reshape back to temporal format ---
        dec = dec.reshape(B, self.Ct, self.T, H, W)
        dec = dec.permute(0,3,4,1,2)  # (B,H,W,Ct,T)
        dec = dec.reshape(B*H*W, self.Ct, T)

        # --- Temporal decoder ---
        rec = self.temporal_decoder(dec)  # (B*H*W,1,T)

        # reshape back to original grid
        rec = rec.reshape(B,H,W,T).unsqueeze(1)  # (B,1,24,24,100)
        return rec

def masked_mse_loss(recon, batch, mask_exp):
    """
    recon, batch: (B,24,24,100)
    mask_exp: (1,24,24,1) where 1 = good channel, 0 = bad channel
    """
    # broadcast mask over batch and time
    mask = mask_exp  # (1,24,24,1)
    
    # MSE only on good channels
    diff = (recon - batch)**2
    masked_diff = diff * mask  # bad channels contribute 0

    # Avoid dividing by zero in case mask has no good channel
    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=recon.device)

    return masked_diff.sum() / denom

def bad_channel_balance_loss(recon, mask_exp, alpha=0.1):
    """
    recon: (B,24,24,100)
    mask_exp: (1,24,24,1) where 1 = good, 0 = bad
    alpha: weight of penalty
    """
    # good mask (1=good, 0=bad)
    good_mask = mask_exp
    # bad mask (1=bad, 0=good)
    bad_mask = 1 - good_mask

    # Broadcast over batch
    good_mask = good_mask.expand_as(recon)
    bad_mask  = bad_mask.expand_as(recon)

    # Avoid edge cases
    if good_mask.sum() == 0 or bad_mask.sum() == 0:
        return torch.tensor(0.0, device=recon.device)

    good_mean = (recon * good_mask).sum() / good_mask.sum()
    bad_mean  = (recon * bad_mask).sum()  / bad_mask.sum()

    # Penalty only if bad channels have LOWER mean than good channels
    penalty = torch.relu(good_mean - bad_mean)

    return alpha * penalty


def train_autoencoder_masked(
        model,
        train_loader,
        bad_channels,       # list of (i,j) tuples to ignore in loss
        num_epochs=20,
        lr=1e-3,
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_mask_prob=0.1,
        save_every=5,
        save_path="checkpoints/ae_epoch"):

    model = model.to(device)
    model.train()

    optimizer = Adam(model.parameters(), lr=lr)

    # Precompute mask for all batches
    mask = torch.ones((1, 24, 24), device=device)  # (1,H,W)
    mask_full = torch.ones((1, 24, 24, 100), device=device)  # (1,H,W)
    for (i,j) in bad_channels:
        mask[:, i, j] = 0  # ignore these channels

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}")

        for batch in pbar:
            # batch shape: (B,24,24,100)
            batch = batch.to(device)*mask_full
            batch_t = batch.to(device)*mask_full

            if random_mask_prob > 0:
                rand_mask = (torch.rand_like(batch) > random_mask_prob).float()
                batch_t = batch_t * rand_mask


            optimizer.zero_grad()

            # Forward pass
            recon = model(batch_t)            # (B,1,24,24,100)
            recon = recon.squeeze(1)        # (B,24,24,100)

            # Expand mask to include time dimension
            mask_exp = mask.unsqueeze(-1)   # (1,24,24,1)

            # Main reconstruction loss (ignores bad channels)
            loss_rec = masked_mse_loss(recon, batch, mask_exp)

            # New penalty to prevent collapsing bad channels
            loss_bal = bad_channel_balance_loss(recon, mask_exp, alpha=0.01)

            # Total loss
            loss = loss_rec + loss_bal
            
            #masked_loss = criterion(recon, batch) * mask_exp  # (B,24,24,T)
            #loss = masked_loss.mean()

            # Backpropagation
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch}: mean loss = {epoch_loss:.6f}")

        # Save checkpoint
        if epoch % save_every == 0:
            save_file = f"{save_path}{epoch}.pt"
            torch.save(model.state_dict(), save_file)
            print(f"Saved checkpoint: {save_file}")



class H5FullDataset(Dataset):
    def __init__(self, h5_file_path, dataset_name=None, transform=None):
        """
        Args:
            h5_file_path (str): path to the HDF5 file
            dataset_name (str, optional): top-level dataset name; if None, use the first key
            transform (callable, optional): optional transform to apply to each sample
        """
        self.h5_file_path = h5_file_path
        self.transform = transform

        # Open h5 file and load data into memory
        with h5py.File(h5_file_path, 'r') as f:
            if dataset_name is None:
                # take first dataset in the file
                dataset_name = list(f.keys())[0]
            self.data = f[dataset_name][()] 

        #print(f"Loaded dataset '{dataset_name}' from {h5_file_path} with shape {self.data.shape}")

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        sample = self.data[idx]  # shape: (24,24,100)
        if self.transform:
            sample = self.transform(sample)
        return torch.tensor(sample, dtype=torch.float32)


class npArrayDataset(Dataset):
    def __init__(self, data):
        """
        Args:
            data : np.array shape (N, 24, 24, 100)
        """
        self.data = data

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        sample = self.data[idx]  # shape: (24,24,100)
        return torch.tensor(sample, dtype=torch.float32)

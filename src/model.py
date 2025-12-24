import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder3D(nn.Module):
    """
    Encodes a 3D CT volume into a tri-plane representation.
    Input: (B, 1, D, H, W) CT volume
    Output: A dictionary of three planes {'xy': (B, C, H', W'), 'xz': (B, C, H', D'), 'yz': (B, C, W', D')}
    """
    def __init__(self, in_channels=1, out_channels=32, input_resolution=256):
        super().__init__()
        # Simplified 3D CNN for feature extraction.
        # This model dynamically adjusts based on input resolution.
        self.conv_in = nn.Conv3d(in_channels, 16, kernel_size=3, padding=1)

        # Determine strides to downsample to a feature volume of roughly size 16
        s1 = 2 if input_resolution > 64 else 1
        s2 = 2 if input_resolution > 32 else 1
        s3 = 2 # Last stride to go from 32 -> 16 or 64 -> 32

        self.conv_blocks = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, stride=s1),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, stride=s2),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, stride=s3),
            nn.ReLU(),
        )

        final_res = input_resolution // (s1 * s2 * s3)

        # Final layers to project to the desired tri-plane channel dimension
        self.proj_xy = nn.Conv2d(64 * final_res, out_channels, kernel_size=1) # Projecting depth to channels
        self.proj_xz = nn.Conv2d(64 * final_res, out_channels, kernel_size=1) # Projecting height to channels
        self.proj_yz = nn.Conv2d(64 * final_res, out_channels, kernel_size=1) # Projecting width to channels

        print(f"Encoder3D initialized for input resolution {input_resolution}, final feature res: {final_res}")

    def forward(self, x):
        # x: (B, 1, D, H, W), assuming D=H=W=256
        B = x.shape[0]
        x = F.relu(self.conv_in(x))
        x = self.conv_blocks(x) # Should be (B, C, D', H', W') -> (B, 64, 64, 64, 64)

        # Inferred dimensions: B, C, D, H, W
        # After conv_blocks: x.shape = (B, 64, 64, 64, 64)
        _, C, D, H, W = x.shape

        # Project to tri-planes by merging one spatial dim with the channel dim

        # XY plane: merge features along the D axis
        # Reshape from (B, C, D, H, W) to (B, C*D, H, W)
        xy_plane_features = x.reshape(B, C * D, H, W)
        xy_plane = self.proj_xy(xy_plane_features)

        # XZ plane: merge features along the H axis
        # Permute from (B, C, D, H, W) to (B, C, H, D, W) then reshape to (B, C*H, D, W)
        xz_plane_features = x.permute(0, 1, 3, 2, 4).reshape(B, C * H, D, W)
        xz_plane = self.proj_xz(xz_plane_features)

        # YZ plane: merge features along the W axis
        # Permute from (B, C, D, H, W) to (B, C, W, D, H) then reshape to (B, C*W, D, H)
        yz_plane_features = x.permute(0, 1, 4, 2, 3).reshape(B, C * W, D, H)
        yz_plane = self.proj_yz(yz_plane_features)

        return {'xy': xy_plane, 'xz': xz_plane, 'yz': yz_plane}

class VectorQuantizer(nn.Module):
    """
    Vector Quantizer Layer
    - Separate codebooks for each plane ('xy', 'xz', 'yz').
    - Monitors codebook usage, perplexity, and top1 usage.
    """
    def __init__(self, num_embeddings, embedding_dim, plane_keys=['xy', 'xz', 'yz']):
        super().__init__()
        self.plane_keys = plane_keys
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        self.codebooks = nn.ModuleDict({
            key: nn.Embedding(num_embeddings, embedding_dim)
            for key in self.plane_keys
        })

        for key in self.codebooks:
            self.codebooks[key].weight.data.uniform_(-1.0 / self.num_embeddings, 1.0 / self.num_embeddings)

        print("VectorQuantizer initialized")

    def forward(self, tri_plane_features):
        quantized_planes = {}
        vq_loss = 0
        perplexity_log = {}

        for key in self.plane_keys:
            plane = tri_plane_features[key] # (B, C, H, W)
            B, C, H, W = plane.shape

            # Reshape plane for VQ
            plane_reshaped = plane.permute(0, 2, 3, 1).contiguous().view(-1, C)

            # Find nearest codebook vectors
            codebook = self.codebooks[key].weight
            distances = (
                torch.sum(plane_reshaped**2, dim=1, keepdim=True) +
                torch.sum(codebook**2, dim=1) -
                2 * torch.matmul(plane_reshaped, codebook.t())
            )
            encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1) # (B*H*W, 1)

            # Create quantized vectors
            quantized = self.codebooks[key](encoding_indices.squeeze(1))
            quantized = quantized.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

            # VQ Loss (Commitment Loss)
            commitment_loss = F.mse_loss(quantized.detach(), plane)
            codebook_loss = F.mse_loss(quantized, plane.detach())
            vq_loss += commitment_loss + 0.25 * codebook_loss

            # Make the gradients of quantized pass-through to the encoder
            quantized = plane + (quantized - plane).detach()
            quantized_planes[key] = quantized

            # Logging (placeholders for now)
            # These should be calculated and logged in the training loop
            with torch.no_grad():
                # Usage, PPL, Top1
                # This is a simplified calculation
                avg_probs = torch.histc(encoding_indices.float(), bins=self.num_embeddings, min=0, max=self.num_embeddings-1) / encoding_indices.numel()
                perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
                perplexity_log[f'ppl_{key}'] = perplexity.item()
                # More detailed stats would be needed in a real trainer

        return quantized_planes, vq_loss, perplexity_log

class ImplicitDecoder(nn.Module):
    """
    Decodes a 3D point using tri-plane features.
    Samples features from the 3 planes and uses an MLP to predict the value.
    """
    def __init__(self, feature_dim=32, num_planes=3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim * num_planes, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # Output density/value
        )
        print("ImplicitDecoder initialized")

    def sample_features(self, coords, planes):
        # coords: (B, N, 3) in range [-1, 1]
        # planes: dictionary of {'xy': (B, C, H, W), ...}
        B, N, _ = coords.shape
        coords = coords.unsqueeze(1) # (B, 1, N, 3) for grid_sample

        # grid_sample expects coordinates in (x, y) format
        xy_coords = coords[..., [0, 1]] # (B, 1, N, 2)
        xz_coords = coords[..., [0, 2]]
        yz_coords = coords[..., [1, 2]]

        # Sample from each plane
        xy_features = F.grid_sample(planes['xy'], xy_coords, mode='bilinear', padding_mode='border', align_corners=False).squeeze(2).permute(0, 2, 1) # (B, N, C)
        xz_features = F.grid_sample(planes['xz'], xz_coords, mode='bilinear', padding_mode='border', align_corners=False).squeeze(2).permute(0, 2, 1) # (B, N, C)
        yz_features = F.grid_sample(planes['yz'], yz_coords, mode='bilinear', padding_mode='border', align_corners=False).squeeze(2).permute(0, 2, 1) # (B, N, C)

        # Concatenate features
        # (B, N, C*3)
        return torch.cat([xy_features, xz_features, yz_features], dim=-1)

    def forward(self, coords, planes):
        # Sample features from planes based on coordinates
        sampled_features = self.sample_features(coords, planes)

        # Decode features with MLP
        predicted_values = self.mlp(sampled_features)
        return predicted_values

class VQReconstructionModel(nn.Module):
    """
    The complete model for CT self-reconstruction.
    CT -> Encoder3D -> Tri-plane -> VQ -> Quantized Tri-plane -> ImplicitDecoder -> Reconstructed CT points
    """
    def __init__(self, encoder_args, vq_args, decoder_args):
        super().__init__()
        self.encoder = Encoder3D(**encoder_args)
        self.quantizer = VectorQuantizer(**vq_args)
        self.decoder = ImplicitDecoder(**decoder_args)
        print("VQReconstructionModel initialized")

    def forward(self, ct_volume, sample_coords):
        # Encode CT to tri-plane
        tri_plane_features = self.encoder(ct_volume)

        # Quantize tri-planes
        quantized_planes, vq_loss, vq_logs = self.quantizer(tri_plane_features)

        # Decode sampled points from quantized planes
        reconstructed_values = self.decoder(sample_coords, quantized_planes)

        return reconstructed_values, vq_loss, vq_logs

if __name__ == '__main__':
    # Example usage (for verification)

    # Configuration
    batch_size = 2
    ct_dim = 64 # Using a smaller dimension for local testing
    feature_dim = 32
    num_codes = 512
    num_samples = 1024 # Number of points to sample for reconstruction loss

    # Model components args
    encoder_args = {'in_channels': 1, 'out_channels': feature_dim, 'input_resolution': ct_dim}
    vq_args = {'num_embeddings': num_codes, 'embedding_dim': feature_dim}
    decoder_args = {'feature_dim': feature_dim, 'num_planes': 3}

    # Create model
    model = VQReconstructionModel(encoder_args, vq_args, decoder_args)

    # Create dummy data
    dummy_ct = torch.randn(batch_size, 1, ct_dim, ct_dim, ct_dim)
    dummy_coords = torch.rand(batch_size, num_samples, 3) * 2 - 1 # Coords in [-1, 1]

    print(f"Input CT shape: {dummy_ct.shape}")
    print(f"Sample coords shape: {dummy_coords.shape}")

    # Forward pass
    try:
        recon_values, vq_loss, vq_logs = model(dummy_ct, dummy_coords)
        print(f"Reconstructed values shape: {recon_values.shape}")
        print(f"VQ Loss: {vq_loss.item()}")
        print(f"VQ Logs: {vq_logs}")
        print("\nModel forward pass successful!")
    except Exception as e:
        print(f"\nError during model forward pass: {e}")

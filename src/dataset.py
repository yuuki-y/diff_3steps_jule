import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

class DummyCTDataset(Dataset):
    """
    A dummy dataset that generates random CT volumes and sampling coordinates.
    This is a placeholder until real data loading is implemented.
    """
    def __init__(self, num_samples=100, ct_dim=64, num_points_per_sample=4096):
        """
        Args:
            num_samples (int): The total number of samples in the dataset.
            ct_dim (int): The dimension of the cubic CT volume (D, H, W).
            num_points_per_sample (int): The number of points to sample from each volume.
        """
        self.num_samples = num_samples
        self.ct_dim = ct_dim
        self.num_points_per_sample = num_points_per_sample
        print(f"DummyCTDataset initialized with {num_samples} samples.")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Generates a single data sample.

        Returns:
            dict: A dictionary containing:
                'ct_volume': A random tensor simulating a CT scan. Shape: (1, D, H, W)
                'coords': Random coordinates for sampling. Shape: (N, 3)
                'gt_values': Ground truth values at the sampled coordinates. Shape: (N, 1)
        """
        # Generate a dummy CT volume
        ct_volume = torch.randn(1, self.ct_dim, self.ct_dim, self.ct_dim)

        # Generate random coordinates in the range [-1, 1]
        coords = torch.rand(self.num_points_per_sample, 3) * 2 - 1

        # Sample the ground truth values from the CT volume at the given coordinates.
        # coords is (N, 3) in [-1, 1], grid_sample expects (1, N, 1, 1, 3) for 3D sampling.
        # The output of grid_sample will be (1, 1, N, 1, 1), which needs reshaping.
        coords_for_sampling = coords.view(1, self.num_points_per_sample, 1, 1, 3)
        gt_values = F.grid_sample(
            ct_volume.unsqueeze(1), # Add channel dim: (B, C, D, H, W) -> (1, 1, D, H, W)
            coords_for_sampling,
            mode='bilinear',
            align_corners=False
        )
        gt_values = gt_values.view(self.num_points_per_sample, 1) # Reshape to (N, 1)

        return {
            'ct_volume': ct_volume,
            'coords': coords,
            'gt_values': gt_values
        }

if __name__ == '__main__':
    # --- Verification ---
    # This block demonstrates how to use the dataset and verifies its output.

    # Configuration
    batch_size = 4
    dataset_size = 10

    # Create dataset instance
    dummy_dataset = DummyCTDataset(num_samples=dataset_size)

    # Create DataLoader instance
    # The DataLoader will batch the individual dictionaries from the dataset.
    data_loader = DataLoader(dummy_dataset, batch_size=batch_size, shuffle=True)

    print(f"\nCreated a DataLoader with batch_size={batch_size}.")

    # Get one batch of data
    try:
        first_batch = next(iter(data_loader))

        # Print the shapes of the tensors in the batch
        print("\n--- Verifying batch shapes ---")
        ct_volume_batch = first_batch['ct_volume']
        coords_batch = first_batch['coords']
        gt_values_batch = first_batch['gt_values']

        print(f"Shape of 'ct_volume' batch: {ct_volume_batch.shape}")
        print(f"Shape of 'coords' batch: {coords_batch.shape}")
        print(f"Shape of 'gt_values' batch: {gt_values_batch.shape}")

        # Check if shapes match expectations
        ct_dim = dummy_dataset.ct_dim
        expected_ct_shape = (batch_size, 1, ct_dim, ct_dim, ct_dim)
        expected_coords_shape = (batch_size, 4096, 3)
        expected_gt_shape = (batch_size, 4096, 1)

        assert ct_volume_batch.shape == expected_ct_shape, "CT volume shape mismatch!"
        assert coords_batch.shape == expected_coords_shape, "Coordinates shape mismatch!"
        assert gt_values_batch.shape == expected_gt_shape, "Ground truth values shape mismatch!"

        print("\nBatch shapes are correct. Dataset and DataLoader are working as expected!")

    except Exception as e:
        print(f"\nAn error occurred during verification: {e}")

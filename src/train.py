import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model import VQReconstructionModel
from src.dataset import DummyCTDataset

def log_metrics(epoch, num_epochs, step, total_steps, loss, recon_loss, vq_loss, vq_logs):
    """A simple logger for demonstration purposes."""
    log_str = (
        f"Epoch: {epoch}/{num_epochs} | Step: {step}/{total_steps} | "
        f"Total Loss: {loss:.4f} | "
        f"Recon Loss: {recon_loss:.4f} | "
        f"VQ Loss: {vq_loss:.4f} | "
    )
    # Append perplexity values for each plane
    for key, val in vq_logs.items():
        log_str += f"{key}: {val:.2f} | "
    print(log_str)

def main(config):
    """
    Main function to run the training process based on a config dictionary.
    """
    # --- 1. Configuration ---
    print("--- Step 1: Loading Configuration ---")

    # Training parameters from config
    train_cfg = config['training']
    model_cfg = config['model']
    data_cfg = config['dataset']

    if train_cfg['device'] == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(train_cfg['device'])

    num_epochs = int(train_cfg['num_epochs'])
    batch_size = int(train_cfg['batch_size'])
    learning_rate = float(train_cfg['learning_rate'])

    # Model parameters
    model_cfg['encoder_args']['input_resolution'] = model_cfg['ct_dim']
    encoder_args = model_cfg['encoder_args']
    vq_args = model_cfg['vq_args']
    decoder_args = model_cfg['decoder_args']

    # Dataset parameters
    dataset_size = data_cfg['num_samples']
    num_points_per_sample = data_cfg['num_points_per_sample']
    ct_dim = model_cfg['ct_dim']

    print(f"Device: {device}")
    print(f"Number of Epochs: {num_epochs}")
    print(f"Batch Size: {batch_size}\n")

    # --- 2. Setup (Model, Data, Optimizer) ---
    print("--- Step 2: Initializing Model, Dataset, and Optimizer ---")

    # Initialize Model
    model = VQReconstructionModel(encoder_args, vq_args, decoder_args).to(device)

    # Initialize Dataset and DataLoader
    dataset = DummyCTDataset(
        num_samples=dataset_size,
        ct_dim=ct_dim,
        num_points_per_sample=num_points_per_sample
    )
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Define Loss Function
    reconstruction_loss_fn = F.mse_loss

    # Placeholder for Automatic Mixed Precision (AMP) for GPU memory optimization
    # scaler = torch.cuda.amp.GradScaler()

    print("Setup complete.\n")

    # --- 3. Training Loop ---
    print("--- Step 3: Starting Training Loop ---")
    for epoch in range(num_epochs):
        model.train()  # Set the model to training mode
        total_steps = len(data_loader)

        for i, batch in enumerate(data_loader):
            # Move data tensors to the configured device (CPU/GPU)
            ct_volume = batch['ct_volume'].to(device)
            coords = batch['coords'].to(device)
            gt_values = batch['gt_values'].to(device)

            # NOTE: For very large CT volumes, chunking would be applied here.
            # This involves processing the volume in smaller, spatially-contiguous chunks.

            optimizer.zero_grad()

            # --- Forward Pass ---
            # NOTE: For AMP, this forward pass would be inside a `with torch.cuda.amp.autocast():` block
            reconstructed_values, vq_loss, vq_logs = model(ct_volume, coords)

            # --- Calculate Loss ---
            reconstruction_loss = reconstruction_loss_fn(reconstructed_values, gt_values)

            # The total loss is a combination of the reconstruction loss and the VQ commitment loss.
            # The VQ loss ensures the encoder's output commits to the codebook vectors.
            total_loss = reconstruction_loss + vq_loss

            # --- Backward Pass ---
            # NOTE: For AMP, you would use scaler.scale(total_loss).backward()
            total_loss.backward()

            # --- Optimizer Step ---
            # NOTE: For AMP, you would use scaler.step(optimizer) and then scaler.update()
            optimizer.step()

            # --- Logging ---
            # Log metrics at every step for this small example
            log_metrics(
                epoch=epoch + 1,
                num_epochs=num_epochs,
                step=i + 1,
                total_steps=total_steps,
                loss=total_loss.item(),
                recon_loss=reconstruction_loss.item(),
                vq_loss=vq_loss.item(),
                vq_logs=vq_logs
            )

    print("\n--- Training finished successfully! ---")

if __name__ == '__main__':
    # This block is for direct execution testing and can be removed or modified.
    # For structured training, use `scripts/run_train.py`.
    import yaml

    # Load a default config for direct testing
    config_path = 'configs/base_config.yaml'
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded configuration from {config_path} for direct execution.")
        main(config)
    except FileNotFoundError:
        print(f"Error: Could not find the configuration file at {config_path}.")
        print("Please run the script from the root project directory or use scripts/run_train.py.")
    except Exception as e:
        print(f"An error occurred: {e}")

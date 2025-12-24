import torch
import pytest
import sys
import os

# Ensure the 'src' directory is in the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import VQReconstructionModel

@pytest.fixture
def model_config():
    """Provides a standard model configuration for tests."""
    return {
        'ct_dim': 64,
        'feature_dim': 32,
        'num_codes': 512
    }

def test_model_initialization(model_config):
    """Tests if the VQReconstructionModel initializes without errors."""
    try:
        encoder_args = {'in_channels': 1, 'out_channels': model_config['feature_dim'], 'input_resolution': model_config['ct_dim']}
        vq_args = {'num_embeddings': model_config['num_codes'], 'embedding_dim': model_config['feature_dim']}
        decoder_args = {'feature_dim': model_config['feature_dim'], 'num_planes': 3}

        model = VQReconstructionModel(encoder_args, vq_args, decoder_args)
        assert model is not None, "Model should not be None after initialization."
    except Exception as e:
        pytest.fail(f"Model initialization failed with an exception: {e}")

def test_model_forward_pass(model_config):
    """Tests the model's forward pass with dummy data."""
    # --- Setup ---
    batch_size = 2
    num_samples = 1024
    ct_dim = model_config['ct_dim']

    encoder_args = {'in_channels': 1, 'out_channels': model_config['feature_dim'], 'input_resolution': ct_dim}
    vq_args = {'num_embeddings': model_config['num_codes'], 'embedding_dim': model_config['feature_dim']}
    decoder_args = {'feature_dim': model_config['feature_dim'], 'num_planes': 3}
    model = VQReconstructionModel(encoder_args, vq_args, decoder_args)

    # --- Dummy Data ---
    dummy_ct = torch.randn(batch_size, 1, ct_dim, ct_dim, ct_dim)
    dummy_coords = torch.rand(batch_size, num_samples, 3) * 2 - 1

    # --- Forward Pass ---
    try:
        recon_values, vq_loss, vq_logs = model(dummy_ct, dummy_coords)

        # --- Assertions ---
        assert recon_values.shape == (batch_size, num_samples, 1), "Output shape is incorrect."
        assert isinstance(vq_loss, torch.Tensor), "VQ loss should be a tensor."
        assert isinstance(vq_logs, dict), "VQ logs should be a dictionary."
        assert 'ppl_xy' in vq_logs, "Perplexity for xy-plane should be in logs."

    except Exception as e:
        pytest.fail(f"Model forward pass failed with an exception: {e}")

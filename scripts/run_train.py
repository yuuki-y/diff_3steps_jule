import argparse
import yaml
import sys
import os

from src.train import main as run_training

def main():
    """
    Parses command-line arguments, loads a configuration file,
    and starts the training process.
    """
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Run the training pipeline for the VQ Reconstruction Model.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the configuration file (e.g., 'configs/base_config.yaml')."
    )
    args = parser.parse_args()

    # --- Configuration Loading ---
    config_path = args.config
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Successfully loaded configuration from: {config_path}")
    except FileNotFoundError:
        print(f"Error: The configuration file was not found at '{config_path}'")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading or parsing the configuration file: {e}")
        sys.exit(1)

    # --- Start Training ---
    print("\n--- Initializing Training ---")
    run_training(config)
    print("--- Training Script Finished ---")


if __name__ == '__main__':
    main()

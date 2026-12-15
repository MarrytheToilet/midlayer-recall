"""Guard the cross-question MLP subspace experiment with RAM/VRAM limits."""

from run_guarded_d0 import main


if __name__ == "__main__":
    main("hidden_subspaces")

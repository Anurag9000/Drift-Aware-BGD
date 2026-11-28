# Imported before drift_aware_bgd so CPU tensor pools are configured before training starts.
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

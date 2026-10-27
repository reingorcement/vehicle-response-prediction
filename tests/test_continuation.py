"""A resumed sampler must match the actual native sampler, including drop-last."""
import itertools
import numpy as np
import torch
from scripts.continue_training import resumed_batcher
from deepSI.fitting import data_batcher


def test_epoch_boundary_resume_matches_native_with_masked_indices():
    arrays = [torch.arange(60).reshape(30, 2), torch.arange(30)]
    indices = np.array([0, 3, 5, 7, 10, 12, 17, 18, 19, 21, 25])
    batch = 4  # two complete batches plus three dropped samples per epoch
    native = data_batcher(*arrays, batch_size=batch, seed=42, indices=indices, device='cpu')
    for _ in itertools.islice(native, 3 * (len(indices) // batch)):
        pass
    resumed = resumed_batcher(*arrays, batch_size=batch, seed=42, indices=indices,
                              device='cpu', completed_epochs=3)
    for _ in range(7):
        for a, b in zip(next(native), next(resumed)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

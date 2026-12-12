import julius
import numpy as np
import pytest
import torch

from torch_audiomentations import HighPassFilter, LowPassFilter


class TestLowPassFilter:
    @pytest.mark.parametrize("filter_class", [LowPassFilter, HighPassFilter])
    @pytest.mark.parametrize("cutoff_freq", [200, 2000])
    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="Requires CUDA"
                ),
            ),
        ],
    )
    def test_cached_filter_matches_input(self, filter_class, cutoff_freq, device):
        augment = filter_class(
            min_cutoff_freq=cutoff_freq,
            max_cutoff_freq=cutoff_freq,
            p=1.0,
            output_type="dict",
        )
        samples = torch.randn(2, 2, 2048, generator=torch.Generator().manual_seed(19))
        devices = ["cuda", "cpu", "cuda"] if device == "cuda" else ["cpu"]
        for dtype in [torch.float32, torch.float64]:
            for current_device in devices:
                input_samples = samples.to(device=current_device, dtype=dtype)
                expected = julius.lowpass_filter(input_samples, cutoff_freq / 16000)
                if filter_class is HighPassFilter:
                    expected = input_samples - expected

                actual = augment(input_samples, sample_rate=16000).samples
                assert actual.device == input_samples.device
                assert actual.dtype == input_samples.dtype
                torch.testing.assert_close(actual, expected)

    def test_cached_filter_preserves_precision_when_frozen(self):
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            augment = LowPassFilter(
                min_cutoff_freq=2000, max_cutoff_freq=2000, p=1.0, output_type="dict"
            )
            samples = torch.randn(2, 2, 2048, generator=torch.Generator().manual_seed(19))
            expected = augment(samples, sample_rate=16000).samples
            augment.freeze_parameters()
            augment(samples.float(), sample_rate=16000)
            actual = augment(samples, sample_rate=16000).samples
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        finally:
            torch.set_default_dtype(original_dtype)

    def test_low_pass_filter(self):
        samples = np.array(
            [
                [[0.75, 0.5, -0.25, -0.125, 0.0], [0.65, 0.5, -0.25, -0.125, 0.0]],
                [[0.3, 0.5, -0.25, -0.125, 0.0], [0.9, 0.5, -0.25, -0.125, 0.0]],
                [[0.9, 0.5, -0.25, -1.06, 0.0], [0.9, 0.5, -0.25, -1.12, 0.0]],
            ],
            dtype=np.float32,
        )
        sample_rate = 16000

        augment = LowPassFilter(
            min_cutoff_freq=200, max_cutoff_freq=7000, p=1.0, output_type="dict"
        )
        processed_samples = augment(
            samples=torch.from_numpy(samples), sample_rate=sample_rate
        ).samples.numpy()
        assert processed_samples.shape == samples.shape
        assert processed_samples.dtype == np.float32

    def test_equal_cutoff_min_max(self):
        samples = np.array(
            [
                [[0.75, 0.5, -0.25, -0.125, 0.0], [0.65, 0.5, -0.25, -0.125, 0.0]],
                [[0.3, 0.5, -0.25, -0.125, 0.0], [0.9, 0.5, -0.25, -0.125, 0.0]],
                [[0.9, 0.5, -0.25, -1.06, 0.0], [0.9, 0.5, -0.25, -1.12, 0.0]],
            ],
            dtype=np.float32,
        )
        sample_rate = 16000

        augment = LowPassFilter(
            min_cutoff_freq=2000, max_cutoff_freq=2000, p=1.0, output_type="dict"
        )
        processed_samples = augment(
            samples=torch.from_numpy(samples), sample_rate=sample_rate
        ).samples.numpy()
        assert processed_samples.shape == samples.shape
        assert processed_samples.dtype == np.float32

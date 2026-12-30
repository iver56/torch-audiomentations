import numpy as np
import pytest
import torch
import torchaudio

from torch_audiomentations.utils.io import Audio


class TestAudio:
    @pytest.mark.parametrize(
        "shape",
        [(1, 512), (1, 2, 512), (2, 1, 512)],
    )
    def test_rms_normalize(self, shape: tuple):
        samples = torch.rand(size=shape, dtype=torch.float32)
        normalized_samples = Audio.rms_normalize(samples)

        assert samples.shape == normalized_samples.shape

        normalized_rms = np.sqrt(np.mean(np.square(normalized_samples.numpy())))
        assert normalized_rms == pytest.approx(1.0)

    @pytest.mark.parametrize("original_sample_rate", [8000, 16000, 22050, 44100])
    @pytest.mark.parametrize("target_sample_rate", [16000, 44100])
    @pytest.mark.parametrize("original_num_samples", [50, 101])
    def test_load_any_chunk_inside_the_audio(
        self, original_sample_rate, target_sample_rate, original_num_samples
    ):
        audio = Audio(target_sample_rate)
        file = {
            "samples": torch.rand(1, original_num_samples),
            "sample_rate": original_sample_rate,
        }
        total_num_samples = audio.get_num_samples(file)

        for sample_offset in range(total_num_samples):
            remaining = total_num_samples - sample_offset
            for num_samples in (1, remaining):
                samples = audio(file, sample_offset, num_samples)
                assert samples.shape == (1, num_samples)

    def test_load_chunk_from_file_with_other_sample_rate(self, tmp_path):
        path = tmp_path / "audio.wav"
        torchaudio.save(str(path), torch.rand(1, 100), 44100)
        audio = Audio(16000)

        assert audio.get_num_samples(path) == 37
        assert audio(path, sample_offset=0, num_samples=37).shape == (1, 37)

    @pytest.mark.parametrize("sample_offset,num_samples", [(0, 38), (30, 8), (37, 1)])
    def test_load_chunk_past_the_end(self, sample_offset, num_samples):
        file = {"samples": torch.rand(1, 100), "sample_rate": 44100}

        with pytest.raises(ValueError, match="has only 37 samples at 16000 Hz"):
            Audio(16000)(file, sample_offset, num_samples)

import shutil
from types import SimpleNamespace
import wave

import pytest
import torch

from mirai.core.inference.conditioning import InferenceConditioningRequest
from mirai.core.models.magi2_preview.audio_conditioning import load_audio_for_vae
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.training.preview.preview import run_native_denoise_loop


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is unavailable")
def test_magi2_audio_resamples_to_the_preview_clock_and_pads(tmp_path):
    path = tmp_path / "short.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x20" * 640)
    audio = load_audio_for_vae(path, token_count=2, token_fps=25, hop=2048)
    assert audio.shape == (1, 2, 4096)
    assert audio[:, :, :2048].abs().sum() > 0
    assert torch.count_nonzero(audio[:, :, 2048:]) == 0


def test_magi2_audio_codec_posterior_mean_is_deterministic():
    from mirai.vendors.magi2_preview.pipeline.audio_decoder import SAAudioFeatureExtractor

    codec = object.__new__(SAAudioFeatureExtractor)
    codec.rescale_mean = torch.zeros(1, 1, 1)
    codec.rescale_std = torch.ones(1, 1, 1)

    def encode(waveform, *, skip_bottleneck):
        assert skip_bottleneck
        return torch.cat((waveform + 1.0, waveform + 2.0), dim=1)

    codec.vae_model = SimpleNamespace(encode=encode)
    rng = torch.random.get_rng_state()
    waveform = torch.zeros(1, 64, 2)
    assert torch.equal(codec.encode(waveform, posterior_mean=True), torch.ones_like(waveform))
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("cfg_mode", ["batched", "paired"])
def test_magi2_fixed_audio_reaches_preview_transformer_at_zero_time(tmp_path, monkeypatch, cfg_mode):
    from mirai.core.models.magi2_preview import audio_conditioning
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, EvaluationConfig
    from mirai.vendors.magi2_preview.model.magi2_preview import Modality
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    pipeline = object.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.model_config = SimpleNamespace(path=tmp_path)
    pipeline.options = SimpleNamespace(audio_tokens=-1)
    pipeline._refine_settings = None
    pipeline._block_swap_manager = None
    evaluation = EvaluationConfig(
        use_cfg_trick=False, data_proxy_config=DataProxyConfig(time_channel_dim=1),
    )
    pipeline.runtime_config = SimpleNamespace(evaluation_config=evaluation)
    pipeline.data_proxy = Magi2DataProxy(evaluation.data_proxy_config)
    pipeline.load_text_encoder = lambda **_: None
    pipeline.offload_text_encoder = lambda: None
    pipeline.encode_prompt = lambda *_, **__: torch.zeros(1, 2, 64)
    observed = []

    class Denoiser(torch.nn.Module):
        def forward(self, tokens, coords, modalities, handler, times):
            audio = modalities == Modality.AUDIO
            video = modalities == Modality.VIDEO
            observed.append((tokens[audio].clone(), times[audio].clone(), times[video].clone()))
            result = torch.full_like(tokens[:, :64], 10)
            result[video] = tokens[audio].mean()
            return result

        def forward_pair(self, first, second):
            return self(*first), self(*second)

    pipeline.transformer = Denoiser()

    def encode(path, *, vae_path, token_count, device):
        assert vae_path == tmp_path / "stable-audio-open-1.0"
        assert token_count == 57
        amplitude = 1.0 if path.name == "first.wav" else 2.0
        return torch.full((1, token_count, 64), amplitude, device=device)

    monkeypatch.setattr(audio_conditioning, "encode_audio_condition", encode)

    def sample(file, task="a2v"):
        request = InferenceConditioningRequest(
            task=task, input_audio=file, frame_count=57, height=16, width=16,
        )
        return run_native_denoise_loop(
            pipeline=pipeline, conditioning=request, prompt="A drummer", negative_prompt="",
            seed=0, step=0, cfg_scale=5.0, denoise_steps=3, scheduler="unipc", solver_name="unipc",
            frame_count=57, height=16, width=16, cfg_mode=cfg_mode, compute_device=torch.device("cpu"),
        )[0]

    first = sample("first.wav")
    assert len(observed) == (3 if cfg_mode == "batched" else 6)
    for tokens, times, video_times in observed:
        assert tokens.shape == (114 if cfg_mode == "batched" else 57, 64)
        assert (tokens == 1).all()
        assert (times == 0).all()
        assert (video_times > 0).all()
    second = sample("second.wav")
    assert first.shape == second.shape == (48, 8, 1, 1)
    assert not torch.equal(first, second)

    observed.clear()
    baseline = sample(None, task="t2v")
    assert torch.isfinite(baseline).all()
    assert all((times > 0).all() for _, times, _ in observed)

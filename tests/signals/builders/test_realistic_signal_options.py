"""Tests for the opt-in realistic signal options.

* ``analog_message_model: "voice"`` for the AM and FM generators.
* ``ofdm_cyclic_prefix_mode: "realistic"`` for the OFDM generator.

The ``_legacy_*`` functions below are verbatim copies of the TorchSig 2.2.0
implementations (commit 1197261) and are used to verify that the default
behaviour is byte-identical to the original code.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

import torchsig
from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.signals.builder import get_optional_metadata
from torchsig.signals.builders import am as am_module
from torchsig.signals.builders import fm as fm_module
from torchsig.signals.builders import ofdm as ofdm_module
from torchsig.signals.builders.am import AMSignalGenerator, am_modulator
from torchsig.signals.builders.analog_messages import validate_analog_message_model, voice_message
from torchsig.signals.builders.fm import FMSignalGenerator, fm_modulator
from torchsig.signals.builders.ofdm import (
    REALISTIC_CYCLIC_PREFIX_DIVISORS,
    OFDMSignalGenerator,
    ofdm_modulator,
    realistic_cyclic_prefix_len,
    validate_ofdm_cyclic_prefix_mode,
)
from torchsig.utils.defaults import TorchSigDefaults
from torchsig.utils.dsp import (
    TorchSigComplexDataType,
    convolve,
    frequency_shift,
    low_pass_iterative_design,
    polyphase_decimator,
)
from torchsig.utils.yaml import load_config_from_yaml

SAMPLE_RATE = 10_000_000
GENERATOR_METADATA = {
    "sample_rate": SAMPLE_RATE,
    "bandwidth_min": 2_500_000,
    "bandwidth_max": 3_333_333,
    "signal_duration_in_samples_min": 3276,
    "signal_duration_in_samples_max": 4096,
}
AM_MODES = ["dsb", "dsb-sc", "usb", "lsb"]
OFDM_SUBCARRIERS = [64, 72, 180, 300, 2048]


# --------------------------------------------------------------------------
# Verbatim copies of the TorchSig 2.2.0 implementations
# --------------------------------------------------------------------------
def _legacy_am_modulator(am_mode, bandwidth, sample_rate, num_samples, rng):
    num_samples_mod = 2 * num_samples if "lsb" in am_mode or "usb" in am_mode else num_samples
    message = rng.normal(0, 1, num_samples_mod).astype(TorchSigComplexDataType)
    message = message / np.sqrt(np.mean(np.abs(message) ** 2))
    cutoff = bandwidth / 2
    max_transition_bandwidth = (sample_rate / 2) - cutoff
    transition_bandwidth = rng.uniform(0.05, 0.25) * max_transition_bandwidth / 2
    lpf = low_pass_iterative_design(cutoff=cutoff, transition_bandwidth=transition_bandwidth, sample_rate=sample_rate)
    shaped_message = convolve(message, lpf)
    if am_mode == "dsb-sc":
        baseband_signal = shaped_message
    elif am_mode == "dsb":
        modulation_index = rng.uniform(0.8, 4)
        shaped_message_max = np.max(np.abs(shaped_message))
        carrier = (shaped_message_max / modulation_index) * np.ones(len(shaped_message))
        baseband_signal = (modulation_index * shaped_message) + carrier
    elif am_mode == "lsb":
        dsb_upconverted = frequency_shift(shaped_message, bandwidth / 2, sample_rate)
        lsb_signal_at_if = convolve(dsb_upconverted, lpf)
        baseband_signal_oversampled = frequency_shift(lsb_signal_at_if, -bandwidth / 4, sample_rate)
        baseband_signal = polyphase_decimator(baseband_signal_oversampled, 2) * 2
    elif am_mode == "usb":
        dsb_downconverted = frequency_shift(shaped_message, -bandwidth / 2, sample_rate)
        usb_signal_atif = convolve(dsb_downconverted, lpf)
        baseband_signal_oversampled = frequency_shift(usb_signal_atif, bandwidth / 4, sample_rate)
        baseband_signal = polyphase_decimator(baseband_signal_oversampled, 2) * 2
    return baseband_signal.astype(TorchSigComplexDataType)


def _legacy_fm_modulator(bandwidth, sample_rate, num_samples, rng):
    mod_index = rng.uniform(1, 10)
    fdev = (bandwidth / 2) / (1 + (1 / mod_index))
    fmax = fdev / mod_index
    message = rng.normal(0, 1, num_samples)
    message = message / np.sqrt(np.mean(np.abs(message) ** 2))
    lpf = low_pass_iterative_design(cutoff=fmax, transition_bandwidth=fmax, sample_rate=sample_rate)
    source = convolve(message, lpf)
    modulated = np.exp(2j * np.pi * np.cumsum(source) * fdev / sample_rate)
    return modulated.astype(TorchSigComplexDataType)


def _legacy_draw_duration_and_bandwidth(rng, metadata):
    num_samples = rng.integers(low=metadata["signal_duration_in_samples_min"], high=metadata["signal_duration_in_samples_max"] + 1)
    bandwidth = rng.integers(low=metadata["bandwidth_min"], high=metadata["bandwidth_max"] + 1)
    return num_samples, bandwidth


def _legacy_am_generate(rng, metadata):
    num_samples, bandwidth = _legacy_draw_duration_and_bandwidth(rng, metadata)
    return _legacy_am_modulator(metadata["am_mode"], bandwidth, metadata["sample_rate"], num_samples, rng)


def _legacy_fm_generate(rng, metadata):
    num_samples, bandwidth = _legacy_draw_duration_and_bandwidth(rng, metadata)
    return _legacy_fm_modulator(bandwidth, metadata["sample_rate"], num_samples, rng)


def _legacy_ofdm_generate(rng, metadata):
    num_samples, bandwidth = _legacy_draw_duration_and_bandwidth(rng, metadata)
    num_subcarriers = metadata["num_subcarriers"]
    has_cyclic_prefix = bool(rng.uniform(0, 1) >= 0.50)
    cyclic_prefix_len = int(rng.integers(2, int(num_subcarriers / 2))) if has_cyclic_prefix else 0
    data = ofdm_modulator(num_subcarriers, bandwidth, metadata["sample_rate"], num_samples, rng, cyclic_prefix_len)
    return data, has_cyclic_prefix, cyclic_prefix_len


class _GeneratorStub:
    """Minimal stand-in for a generator: metadata lookup plus an RNG."""

    def __init__(self, metadata, seed):
        self.metadata = metadata
        self.random_generator = np.random.default_rng(seed)

    def __getitem__(self, key):
        return self.metadata[key]


# --------------------------------------------------------------------------
# Defaults are byte-identical to TorchSig 2.2.0
# --------------------------------------------------------------------------
@pytest.mark.parametrize("am_mode", AM_MODES)
@pytest.mark.parametrize("explicit_default", [False, True])
def test_am_default_is_byte_identical_to_legacy(am_mode, explicit_default):
    metadata = {**GENERATOR_METADATA, "am_mode": am_mode}
    if explicit_default:
        metadata["analog_message_model"] = "noise"
    for seed in range(8):
        new = AMSignalGenerator.generate(_GeneratorStub(metadata, seed)).data
        legacy = _legacy_am_generate(np.random.default_rng(seed), metadata)
        assert new.dtype == legacy.dtype
        assert new.tobytes() == legacy.tobytes()


@pytest.mark.parametrize("explicit_default", [False, True])
def test_fm_default_is_byte_identical_to_legacy(explicit_default):
    metadata = dict(GENERATOR_METADATA)
    if explicit_default:
        metadata["analog_message_model"] = "noise"
    for seed in range(8):
        new = FMSignalGenerator.generate(_GeneratorStub(metadata, seed)).data
        legacy = _legacy_fm_generate(np.random.default_rng(seed), metadata)
        assert new.tobytes() == legacy.tobytes()


@pytest.mark.parametrize("num_subcarriers", OFDM_SUBCARRIERS)
@pytest.mark.parametrize("explicit_default", [False, True])
def test_ofdm_default_is_byte_identical_to_legacy(num_subcarriers, explicit_default):
    metadata = {**GENERATOR_METADATA, "num_subcarriers": num_subcarriers}
    if explicit_default:
        metadata["ofdm_cyclic_prefix_mode"] = "random"
    for seed in range(8):
        signal = OFDMSignalGenerator.generate(_GeneratorStub(metadata, seed))
        legacy_data, legacy_has_cp, legacy_cp_len = _legacy_ofdm_generate(np.random.default_rng(seed), metadata)
        assert signal.data.tobytes() == legacy_data.tobytes()
        assert signal.has_cyclic_prefix == legacy_has_cp
        assert signal.cyclic_prefix_len == legacy_cp_len


def test_modulator_functions_default_to_legacy_behaviour():
    for am_mode in AM_MODES:
        new = am_modulator(am_mode, 3_000_000, SAMPLE_RATE, 2048, np.random.default_rng(3))
        legacy = _legacy_am_modulator(am_mode, 3_000_000, SAMPLE_RATE, 2048, np.random.default_rng(3))
        assert new.tobytes() == legacy.tobytes()
    new = fm_modulator(3_000_000, SAMPLE_RATE, 2048, np.random.default_rng(3))
    legacy = _legacy_fm_modulator(3_000_000, SAMPLE_RATE, 2048, np.random.default_rng(3))
    assert new.tobytes() == legacy.tobytes()


# --------------------------------------------------------------------------
# Option plumbing and validation
# --------------------------------------------------------------------------
def test_get_optional_metadata_falls_back_to_default():
    assert get_optional_metadata({"a": 1}, "a", 0) == 1
    assert get_optional_metadata({}, "a", 0) == 0
    generator = AMSignalGenerator(am_mode="usb")
    assert get_optional_metadata(generator, "analog_message_model", "noise") == "noise"
    generator["analog_message_model"] = "voice"
    assert get_optional_metadata(generator, "analog_message_model", "noise") == "voice"


def test_invalid_option_values_are_rejected():
    with pytest.raises(ValueError, match="analog_message_model"):
        validate_analog_message_model("speech")
    with pytest.raises(ValueError, match="ofdm_cyclic_prefix_mode"):
        validate_ofdm_cyclic_prefix_mode("always")
    with pytest.raises(ValueError, match="analog_message_model"):
        AMSignalGenerator.generate(_GeneratorStub({**GENERATOR_METADATA, "am_mode": "usb", "analog_message_model": "speech"}, 0))
    with pytest.raises(ValueError, match="analog_message_model"):
        FMSignalGenerator.generate(_GeneratorStub({**GENERATOR_METADATA, "analog_message_model": "speech"}, 0))
    with pytest.raises(ValueError, match="ofdm_cyclic_prefix_mode"):
        OFDMSignalGenerator.generate(_GeneratorStub({**GENERATOR_METADATA, "num_subcarriers": 64, "ofdm_cyclic_prefix_mode": "always"}, 0))
    with pytest.raises(ValueError, match="analog_message_model"):
        am_modulator("usb", 1_000, 10_000, 128, np.random.default_rng(0), message_model="speech")
    with pytest.raises(ValueError, match="analog_message_model"):
        fm_modulator(1_000, 10_000, 128, np.random.default_rng(0), message_model="speech")


def test_generators_forward_the_options():
    am_metadata = {**GENERATOR_METADATA, "am_mode": "usb", "analog_message_model": "voice"}
    with patch.object(am_module, "am_modulator", wraps=am_modulator) as spy:
        AMSignalGenerator.generate(_GeneratorStub(am_metadata, 0))
    assert spy.call_args.kwargs == {"message_model": "voice"}

    fm_metadata = {**GENERATOR_METADATA, "analog_message_model": "voice"}
    with patch.object(fm_module, "fm_modulator", wraps=fm_modulator) as spy:
        FMSignalGenerator.generate(_GeneratorStub(fm_metadata, 0))
    assert spy.call_args.kwargs == {"message_model": "voice"}


# --------------------------------------------------------------------------
# Voice-like message model
# --------------------------------------------------------------------------
def _comb_contrast(psd, freqs, spacing, offset, band_low, band_high):
    """Mean PSD near comb lines (offset + k*spacing) divided by PSD between lines."""
    position = ((freqs - offset) / spacing) % 1.0
    in_band = (freqs > band_low) & (freqs < band_high)
    near = in_band & ((position < 0.15) | (position > 0.85))
    between = in_band & (position > 0.35) & (position < 0.65)
    return psd[near].mean() / psd[between].mean()


def _psd(x):
    return np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2


def test_voice_message_basic_properties():
    message_bandwidth, sample_rate, num_samples = 1_500_000, SAMPLE_RATE, 8192
    message = voice_message(num_samples, message_bandwidth, sample_rate, np.random.default_rng(7))
    assert message.shape == (num_samples,)
    assert np.isrealobj(message)
    assert np.all(np.isfinite(message))
    assert np.mean(message**2) == pytest.approx(1.0)
    again = voice_message(num_samples, message_bandwidth, sample_rate, np.random.default_rng(7))
    other = voice_message(num_samples, message_bandwidth, sample_rate, np.random.default_rng(8))
    assert np.array_equal(message, again)
    assert not np.array_equal(message, other)


def test_voice_message_rejects_invalid_inputs():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="num_samples"):
        voice_message(0, 1_000, 10_000, rng)
    with pytest.raises(ValueError, match="sample_rate"):
        voice_message(16, 1_000, 0, rng)
    with pytest.raises(ValueError, match="message_bandwidth"):
        voice_message(16, 0, 10_000, rng)
    with pytest.raises(ValueError, match="message_bandwidth"):
        voice_message(16, 6_000, 10_000, rng)


@pytest.mark.parametrize("seed", range(6))
def test_voice_message_is_a_harmonic_comb_unlike_noise(seed):
    message_bandwidth, sample_rate, num_samples = 1_500_000, SAMPLE_RATE, 8192
    rng = np.random.default_rng(seed)
    f0 = copy.deepcopy(rng).uniform(0.03, 0.08) * message_bandwidth  # first draw in voice_message
    assert 0.03 * message_bandwidth <= f0 <= 0.08 * message_bandwidth
    voice = voice_message(num_samples, message_bandwidth, sample_rate, rng)
    noise = np.random.default_rng(seed).normal(0, 1, num_samples)
    freqs = np.fft.fftfreq(num_samples, 1 / sample_rate)
    # low harmonics: smearing by vibrato/jitter grows with harmonic number
    band = (0.5 * f0, 8.5 * f0)
    assert _comb_contrast(_psd(voice), freqs, f0, 0.0, *band) > 10
    assert _comb_contrast(_psd(noise), freqs, f0, 0.0, *band) < 2
    # spectral peak sits at a harmonic of f0
    in_band = (freqs > band[0]) & (freqs < band[1])
    peak_freq = freqs[in_band][np.argmax(_psd(voice)[in_band])]
    assert abs(peak_freq / f0 - round(peak_freq / f0)) < 0.15


def test_voice_message_has_syllabic_envelope():
    message = voice_message(65536, 1_500_000, SAMPLE_RATE, np.random.default_rng(11))
    frame_power = np.mean(message.reshape(-1, 1024) ** 2, axis=1)
    assert frame_power.max() / frame_power.min() > 2


@pytest.mark.parametrize("seed", range(4))
def test_am_usb_voice_has_comb_at_output(seed):
    """For USB the message band [0, B/2] maps to [-B/2, B/2] with lines at 2*k*f0 - B/2."""
    bandwidth, num_samples = 3_000_000, 4096
    rng = np.random.default_rng(seed)
    f0 = copy.deepcopy(rng).uniform(0.03, 0.08) * bandwidth / 2
    voice = am_modulator("usb", bandwidth, SAMPLE_RATE, num_samples, rng, message_model="voice")
    noise = am_modulator("usb", bandwidth, SAMPLE_RATE, num_samples, np.random.default_rng(seed))
    freqs = np.fft.fftfreq(num_samples, 1 / SAMPLE_RATE)
    band = (-0.45 * bandwidth, 0.45 * bandwidth)
    assert _comb_contrast(_psd(voice), freqs, 2 * f0, -bandwidth / 2, *band) > 5
    assert _comb_contrast(_psd(noise), freqs, 2 * f0, -bandwidth / 2, *band) < 2


@pytest.mark.parametrize("am_mode", AM_MODES)
def test_am_voice_output_is_well_formed(am_mode):
    for seed in range(4):
        metadata = {**GENERATOR_METADATA, "am_mode": am_mode, "analog_message_model": "voice"}
        signal = AMSignalGenerator.generate(_GeneratorStub(metadata, seed))
        assert signal.data.dtype == np.dtype(TorchSigComplexDataType)
        assert 3276 <= len(signal.data) <= 4096
        assert np.all(np.isfinite(signal.data))
        assert np.mean(np.abs(signal.data) ** 2) > 0


def test_fm_voice_output_is_well_formed():
    for seed in range(4):
        metadata = {**GENERATOR_METADATA, "analog_message_model": "voice"}
        signal = FMSignalGenerator.generate(_GeneratorStub(metadata, seed))
        assert 3276 <= len(signal.data) <= 4096
        assert np.allclose(np.abs(signal.data), 1.0, atol=1e-5)


# --------------------------------------------------------------------------
# Realistic OFDM cyclic prefix
# --------------------------------------------------------------------------
@pytest.mark.parametrize("num_subcarriers", [64, 72, 180, 300, 600, 900, 2048])
def test_realistic_cyclic_prefix_len_uses_standard_fractions(num_subcarriers):
    rng = np.random.default_rng(0)
    allowed = {num_subcarriers // divisor for divisor in REALISTIC_CYCLIC_PREFIX_DIVISORS}
    lengths = {realistic_cyclic_prefix_len(num_subcarriers, rng) for _ in range(200)}
    assert lengths == allowed


@pytest.mark.parametrize("num_subcarriers", OFDM_SUBCARRIERS)
def test_realistic_mode_always_has_allowed_cyclic_prefix(num_subcarriers):
    metadata = {**GENERATOR_METADATA, "num_subcarriers": num_subcarriers, "ofdm_cyclic_prefix_mode": "realistic"}
    allowed = {num_subcarriers // divisor for divisor in REALISTIC_CYCLIC_PREFIX_DIVISORS}
    for seed in range(20):
        signal = OFDMSignalGenerator.generate(_GeneratorStub(metadata, seed))
        assert signal.has_cyclic_prefix is True
        assert signal.cyclic_prefix_len in allowed


def _normalized_autocorrelation(x, lag):
    return np.abs(np.vdot(x[:-lag], x[lag:])) / np.vdot(x, x).real


@pytest.mark.parametrize("seed", range(8))
def test_realistic_cyclic_prefix_is_visible_in_autocorrelation(seed):
    """A bandwidth of sample_rate/4 makes the resampler an identity, so lag = 4*N exactly."""
    num_subcarriers, num_samples = 64, 2**18
    oversampling = 4
    metadata = {
        "sample_rate": SAMPLE_RATE,
        "bandwidth_min": SAMPLE_RATE // oversampling,
        "bandwidth_max": SAMPLE_RATE // oversampling,
        "signal_duration_in_samples_min": num_samples,
        "signal_duration_in_samples_max": num_samples,
        "num_subcarriers": num_subcarriers,
        "ofdm_cyclic_prefix_mode": "realistic",
    }
    signal = OFDMSignalGenerator(metadata=metadata, seed=seed)()
    cp_len = signal.cyclic_prefix_len
    assert cp_len in {num_subcarriers // divisor for divisor in REALISTIC_CYCLIC_PREFIX_DIVISORS}
    x = signal.data
    useful_lag = num_subcarriers * oversampling
    lags = np.arange(useful_lag - 64, useful_lag + 65)
    autocorrelation = np.array([_normalized_autocorrelation(x, lag) for lag in lags])
    # 4x oversampled (band-limited) signal: adjacent lags are strongly correlated too
    assert abs(lags[np.argmax(autocorrelation)] - useful_lag) <= 1
    expected_peak = cp_len / (num_subcarriers + cp_len)
    peak = autocorrelation[lags == useful_lag][0]
    assert peak == pytest.approx(expected_peak, rel=0.35)
    assert peak > 3 * np.mean(autocorrelation[np.abs(lags - useful_lag) > 16])

    # every symbol's prefix is an exact copy of its tail
    symbol_len = (num_subcarriers + cp_len) * oversampling
    symbols = x[: (len(x) // symbol_len) * symbol_len].reshape(-1, symbol_len)
    cp_oversampled = cp_len * oversampling
    assert np.allclose(symbols[:, :cp_oversampled], symbols[:, -cp_oversampled:], atol=1e-6)

    # without a cyclic prefix there is no peak at the useful-symbol lag
    no_cp = ofdm_modulator(num_subcarriers, SAMPLE_RATE // oversampling, SAMPLE_RATE, num_samples, np.random.default_rng(seed), 0)
    assert _normalized_autocorrelation(no_cp, useful_lag) < 0.02


# --------------------------------------------------------------------------
# YAML opt-in reaches the builders through dataset metadata
# --------------------------------------------------------------------------
def _dataset_from_yaml(tmp_path, signal_generators, extra_metadata):
    base_config = Path(torchsig.__file__).parent / "datasets" / "default_configs" / "narrowband_impaired_train_all.yaml"
    config = yaml.safe_load(base_config.read_text())
    config["dataset_metadata"].update(extra_metadata)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    loaded = load_config_from_yaml(config_path)
    metadata = TorchSigDefaults().default_dataset_metadata
    metadata.update(loaded.dataset_metadata)
    return TorchSigIterableDataset(signal_generators=signal_generators, metadata=metadata, target_labels=["class_name"], seed=loaded.seed)


@pytest.mark.parametrize("opt_in", [False, True])
def test_yaml_dataset_metadata_reaches_builders(tmp_path, opt_in):
    extra = {"analog_message_model": "voice", "ofdm_cyclic_prefix_mode": "realistic"} if opt_in else {}
    dataset = _dataset_from_yaml(tmp_path, ["am-usb", "am-dsb", "fm-data", "ofdm-64"], extra)
    with (
        patch.object(am_module, "am_modulator", wraps=am_modulator) as am_spy,
        patch.object(fm_module, "fm_modulator", wraps=fm_modulator) as fm_spy,
        patch.object(ofdm_module, "ofdm_modulator", wraps=ofdm_modulator) as ofdm_spy,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        for _ in range(60):
            next(dataset)

    assert am_spy.call_count > 0
    assert fm_spy.call_count > 0
    assert ofdm_spy.call_count > 0
    expected_kwargs = {"message_model": "voice"} if opt_in else {}
    assert all(call.kwargs == expected_kwargs for call in am_spy.call_args_list)
    assert all(call.kwargs == expected_kwargs for call in fm_spy.call_args_list)
    cp_lens = [call.args[5] for call in ofdm_spy.call_args_list]
    if opt_in:
        assert set(cp_lens) <= {64 // divisor for divisor in REALISTIC_CYCLIC_PREFIX_DIVISORS}
    else:
        assert all(cp_len == 0 or 2 <= cp_len < 32 for cp_len in cp_lens)


def test_yaml_without_new_keys_matches_explicit_defaults(tmp_path):
    def draw(extra):
        dataset = _dataset_from_yaml(tmp_path, ["am-usb", "fm-data", "ofdm-64"], extra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return [next(dataset)[0].tobytes() for _ in range(15)]

    assert draw({}) == draw({"analog_message_model": "noise", "ofdm_cyclic_prefix_mode": "random"})

"""Message (baseband audio) models for analog modulators.

The AM and FM builders historically modulate band-limited Gaussian noise. This
module adds an optional, voice-like message model that can be selected per
dataset through the ``analog_message_model`` dataset metadata key:

* ``"noise"`` (default): unchanged legacy behaviour, low-pass filtered
  Gaussian noise.
* ``"voice"``: a synthetic voiced-speech message, see :func:`voice_message`.

All frequencies of the voice model are defined *relative to the message
bandwidth*, because TorchSig scales every signal to a bandwidth that is a
fixed fraction of the sample rate. For a real speech channel the message
bandwidth is roughly 3 kHz, so a pitch of 80 to 250 Hz corresponds to
``0.03`` to ``0.08`` times the message bandwidth, and a syllabic rate of 2 to
8 Hz corresponds to roughly ``0.0007`` to ``0.0027`` times the message
bandwidth.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ANALOG_MESSAGE_MODELS",
    "ANALOG_MESSAGE_MODEL_KEY",
    "DEFAULT_ANALOG_MESSAGE_MODEL",
    "validate_analog_message_model",
    "voice_message",
]

ANALOG_MESSAGE_MODEL_KEY = "analog_message_model"
"""Dataset metadata key selecting the analog message model."""

DEFAULT_ANALOG_MESSAGE_MODEL = "noise"
"""Default analog message model (legacy band-limited Gaussian noise)."""

ANALOG_MESSAGE_MODELS = ("noise", "voice")
"""Supported analog message models."""

# Voice model parameter ranges, all relative to the message bandwidth.
_PITCH_RANGE = (0.03, 0.08)  # ~80-250 Hz pitch over a ~3 kHz channel
_SYLLABIC_RATE_RANGE = (0.0007, 0.0027)  # ~2-8 Hz over a ~3 kHz channel
_VIBRATO_RATE_RANGE = (0.0013, 0.0027)  # ~4-8 Hz over a ~3 kHz channel
_VIBRATO_DEPTH_RANGE = (0.005, 0.02)  # fractional pitch deviation
_JITTER_DEPTH_RANGE = (0.005, 0.02)  # fractional pitch deviation
_JITTER_KNOT_RATE = 0.01  # ~30 Hz pitch contour changes over a ~3 kHz channel
_FORMANT_CENTER_RANGE = (0.1, 0.9)
_FORMANT_WIDTH_RANGE = (0.04, 0.12)
_FORMANT_GAIN_RANGE = (0.3, 1.0)
_HARMONIC_FLOOR = 0.05  # harmonic amplitude away from formant peaks
_SPECTRAL_TILT_RANGE = (0.0, 0.7)  # amplitude ~ k ** -tilt
_ENVELOPE_FLOOR_RANGE = (0.1, 0.4)  # amplitude floor of the syllabic envelope
_BREATH_NOISE_DB_RANGE = (10.0, 20.0)  # in-band breath noise below harmonics


def validate_analog_message_model(message_model: str) -> str:
    """Validate an analog message model name.

    Args:
        message_model: Name of the message model.

    Returns:
        str: The validated message model name.

    Raises:
        ValueError: If ``message_model`` is not one of ``ANALOG_MESSAGE_MODELS``.
    """
    if message_model not in ANALOG_MESSAGE_MODELS:
        raise ValueError(f"{ANALOG_MESSAGE_MODEL_KEY} must be one of {list(ANALOG_MESSAGE_MODELS)}, got {message_model!r}")
    return message_model


def voice_message(
    num_samples: int,
    message_bandwidth: float,
    sample_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates a synthetic, voice-like real message signal.

    The message is a voiced-speech approximation built from:

    * a harmonic comb at a pitch ``f0`` drawn uniformly from
      ``[0.03, 0.08] * message_bandwidth``, with harmonics up to the message
      bandwidth;
    * harmonic amplitudes shaped by 2 or 3 Gaussian formant peaks at random
      positions within the band (plus a small floor and a mild spectral tilt);
    * pitch vibrato and a slowly wandering pitch jitter of a few percent;
    * a slow syllabic amplitude envelope at ``~[0.0007, 0.0027] *
      message_bandwidth``;
    * white breath noise 10 to 20 dB below the harmonics within the message
      band.

    The caller is expected to low-pass filter the result to
    ``message_bandwidth``, exactly as for the noise message.

    Args:
        num_samples: Number of samples to produce.
        message_bandwidth: One-sided message (audio) bandwidth (Hz).
        sample_rate: Sampling rate of the message (Hz).
        rng: Random number generator.

    Returns:
        np.ndarray: Real-valued (float64) message with unit average power.

    Raises:
        ValueError: If ``num_samples``, ``message_bandwidth`` or ``sample_rate``
            are not positive, or ``message_bandwidth`` exceeds ``sample_rate/2``.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if message_bandwidth <= 0:
        raise ValueError("message_bandwidth must be positive")
    if message_bandwidth > sample_rate / 2:
        raise ValueError("message_bandwidth must be at most sample_rate/2")

    two_pi = 2 * np.pi
    sample_index = np.arange(num_samples)
    t = sample_index / sample_rate

    # Pitch contour: nominal pitch with vibrato and slowly varying jitter
    f0 = rng.uniform(*_PITCH_RANGE) * message_bandwidth
    vibrato_depth = rng.uniform(*_VIBRATO_DEPTH_RANGE)
    vibrato_rate = rng.uniform(*_VIBRATO_RATE_RANGE) * message_bandwidth
    vibrato_phase = rng.uniform(0, two_pi)
    jitter_depth = rng.uniform(*_JITTER_DEPTH_RANGE)
    knot_spacing = sample_rate / (_JITTER_KNOT_RATE * message_bandwidth)
    num_knots = int(np.ceil(num_samples / knot_spacing)) + 2
    jitter_knots = np.clip(rng.normal(0, 1, num_knots), -2, 2) / 2
    jitter = np.interp(sample_index, np.arange(num_knots) * knot_spacing, jitter_knots)
    pitch_deviation = vibrato_depth * np.sin(two_pi * vibrato_rate * t + vibrato_phase) + jitter_depth * jitter
    pitch_phase = two_pi * np.cumsum(f0 * (1 + pitch_deviation)) / sample_rate

    # Harmonic amplitudes: formant peaks over a floor, with a mild tilt
    max_pitch = f0 * (1 + vibrato_depth + jitter_depth)
    num_harmonics = max(1, int(message_bandwidth // max_pitch))
    harmonic_numbers = np.arange(1, num_harmonics + 1)
    harmonic_freqs = harmonic_numbers * f0
    num_formants = int(rng.integers(2, 4))
    formant_centers = rng.uniform(*_FORMANT_CENTER_RANGE, num_formants) * message_bandwidth
    formant_widths = rng.uniform(*_FORMANT_WIDTH_RANGE, num_formants) * message_bandwidth
    formant_gains = rng.uniform(*_FORMANT_GAIN_RANGE, num_formants)
    formant_response = formant_gains[:, None] * np.exp(-0.5 * ((harmonic_freqs[None, :] - formant_centers[:, None]) / formant_widths[:, None]) ** 2)
    spectral_tilt = rng.uniform(*_SPECTRAL_TILT_RANGE)
    harmonic_amplitudes = (_HARMONIC_FLOOR + formant_response.sum(axis=0)) * harmonic_numbers.astype(float) ** -spectral_tilt
    harmonic_phases = rng.uniform(0, two_pi, num_harmonics)

    # Sum harmonics one at a time to keep memory at O(num_samples)
    voiced = np.zeros(num_samples)
    for harmonic_number, amplitude, phase in zip(harmonic_numbers, harmonic_amplitudes, harmonic_phases, strict=True):
        voiced += amplitude * np.cos(harmonic_number * pitch_phase + phase)

    # Syllabic amplitude envelope: two slow raised sinusoids over a floor
    syllabic_rate = rng.uniform(*_SYLLABIC_RATE_RANGE) * message_bandwidth
    syllabic_rate_secondary = syllabic_rate * rng.uniform(1.3, 2.2)
    syllabic_phases = rng.uniform(0, two_pi, 2)
    envelope_floor = rng.uniform(*_ENVELOPE_FLOOR_RANGE)
    primary = 0.5 * (1 + np.sin(two_pi * syllabic_rate * t + syllabic_phases[0]))
    secondary = 0.6 + 0.2 * (1 + np.sin(two_pi * syllabic_rate_secondary * t + syllabic_phases[1]))
    envelope = envelope_floor + (1 - envelope_floor) * primary * secondary
    voiced *= envelope
    voiced /= np.sqrt(np.mean(voiced**2))

    # Breath noise: white noise scaled so its in-band power is 10-20 dB below
    breath_noise_db = rng.uniform(*_BREATH_NOISE_DB_RANGE)
    in_band_fraction = message_bandwidth / (sample_rate / 2)
    breath_noise_power = 10 ** (-breath_noise_db / 10) / in_band_fraction
    message = voiced + np.sqrt(breath_noise_power) * rng.normal(0, 1, num_samples)

    return message / np.sqrt(np.mean(message**2))

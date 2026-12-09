"""Unit tests for ihds_balance.signal_processing (SO(3) rotations, LPFs, resampling, Caron COGv, derived COP)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ihds_balance import signal_processing as sp


def test_rhs_presets_are_proper_so3_and_round_trip():
    v = np.array([[1.0, 2.0, 3.0], [-0.5, 4.2, -1.1]], dtype=np.float64)
    for name, mat in sp.RHS_PRESETS.items():
        r = sp.validate_so3_matrix(mat)
        assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-12)
        rot = sp.rotate_axes(v, from_frame="ml_ap_v_rhs", to_frame=name)
        back = sp.rotate_axes(rot, from_frame=name, to_frame="ml_ap_v_rhs")
        assert np.allclose(back, v, atol=1e-12)

    # Reject left-handed reflection matrix (det = -1)
    reflection = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="det=\\+1"):
        sp.rotate_axes(v, matrix=reflection)

    # Reject det=+1 non-orthogonal anisotropic scaling (strict rtol=0.0 orthogonality check)
    aniso = np.diag([1.0 + 1e-5, 1.0 / (1.0 + 1e-5), 1.0])
    with pytest.raises(ValueError, match="orthogonal"):
        sp.validate_so3_matrix(aniso)


def test_butterworth_and_critically_damped_lpf_gain_and_step_response():
    fs = 200.0
    t = np.arange(0, 20.0, 1.0 / fs)
    # 10 Hz sinusoid should be attenuated to ~1/sqrt(2) (-3 dB) by both prewarped filters
    s10 = np.sin(2.0 * np.pi * 10.0 * t)
    b10 = sp.lowpass_butterworth(s10, fs, cutoff_hz=10.0, order=4)
    c10 = sp.lowpass_critically_damped(s10, fs, cutoff_hz=10.0, order=2)
    sl = slice(400, -400)
    target_gain = 1.0 / math.sqrt(2.0)
    assert math.isclose(float(np.std(b10[sl]) / np.std(s10[sl])), target_gain, rel_tol=0.02)
    assert math.isclose(float(np.std(c10[sl]) / np.std(s10[sl])), target_gain, rel_tol=0.02)

    # Step response: critically damped filter has negligible overshoot (< 1e-4) whereas Butterworth overshoots
    step = np.concatenate([np.zeros(400), np.ones(400)])
    step_bw = sp.lowpass_butterworth(step, fs, cutoff_hz=10.0, order=4)
    step_cd = sp.lowpass_critically_damped(step, fs, cutoff_hz=10.0, order=2)
    assert float(np.max(step_bw)) > 1.03
    assert float(np.max(step_cd)) < 1.001

    # Nyquist guard triggers near Nyquist: critically damped at 25 Hz (f_design~11.4 Hz) and Butterworth at 22 Hz
    x25 = np.sin(2.0 * np.pi * 1.0 * np.arange(500) / 25.0)
    with pytest.raises(ValueError, match="Nyquist"):
        sp.lowpass_critically_damped(x25, 25.0, cutoff_hz=10.0)
    y_skip, applied, reason = sp.lowpass_signal(x25, 25.0, cutoff_hz=10.0, method="critically_damped")
    assert not applied and "near_nyquist" in reason and np.allclose(y_skip, x25)

    x22 = np.sin(2.0 * np.pi * 1.0 * np.arange(500) / 22.0)
    with pytest.raises(ValueError, match="Nyquist"):
        sp.lowpass_butterworth(x22, 22.0, cutoff_hz=10.0)
    y_skip_b, applied_b, reason_b = sp.lowpass_signal(x22, 22.0, cutoff_hz=10.0, method="butterworth")
    assert not applied_b and "near_nyquist" in reason_b and np.allclose(y_skip_b, x22)

    # Skip when already upstream-filtered at <= 10 Hz
    y_up, applied_up, reason_up = sp.lowpass_signal(s10, fs, cutoff_hz=10.0, upstream_cutoff_hz=10.0)
    assert not applied_up and "upstream_lpf" in reason_up and np.allclose(y_up, s10)


def test_resample_poly_skips_100hz_and_preserves_sinusoids():
    t100 = np.arange(1000) / 100.0
    x100 = np.sin(2.0 * np.pi * 1.5 * t100)
    y_same, did = sp.resample_poly_signal(x100, 100.0, 100.0)
    assert not did and np.allclose(y_same, x100)

    for fs_in in (25.0, 30.0, 50.0, 200.0, 1000.0):
        t_in = np.arange(int(20 * fs_in)) / fs_in
        x_in = np.sin(2.0 * np.pi * 1.25 * t_in)
        y_out, did_r = sp.resample_poly_signal(x_in, fs_in, 100.0)
        assert did_r
        assert len(y_out) == 2000
        t_out = np.arange(len(y_out)) / 100.0
        expected = np.sin(2.0 * np.pi * 1.25 * t_out)
        # Interior away from boundary transients matches tightly
        assert np.allclose(y_out[100:-100], expected[100:-100], atol=5e-3)


def test_estimate_cogv_caron_matches_analytical_transfer_function():
    fs = 100.0
    h = 1.75
    g = 9.8
    t = np.arange(6000) / fs
    for axis, c in (("ap", 0.0533), ("ml", 0.0572)):
        hcog = 0.521 * h
        w02 = (g * hcog) / (c * h * h + hcog * hcog)
        for freq in (0.5, 1.5):
            cop = 10.0 + 5.0 * np.sin(2.0 * np.pi * freq * t)
            cogv = sp.estimate_cogv_caron(cop, fs, h, axis=axis, g=g)
            assert cogv.shape == cop.shape
            # Mean preserved
            assert math.isclose(float(np.mean(cogv[300:-300])), 10.0, abs_tol=1e-2)
            # Amplitude ratio matches exact Caron transfer function w0^2 / (w0^2 + w^2)
            w = 2.0 * math.pi * freq
            expected_tf = w02 / (w02 + w * w)
            obs_tf = float(np.std(cogv[300:-300]) / np.std(cop[300:-300]))
            assert math.isclose(obs_tf, expected_tf, rel_tol=1e-3)


def test_derived_cop_motek_and_kistler_exact():
    # Motek Y-up: cop_x = mz/fy, cop_z = -mx/fy
    fy = np.full(10, 700.0)
    mx = np.full(10, -14.0)  # -> cop_z = +0.02 m
    mz = np.full(10, 21.0)   # -> cop_x = +0.03 m
    cx, cz = sp.derive_cop_motek_y_up(np.zeros(10), fy, np.zeros(10), mx, np.zeros(10), mz)
    assert np.allclose(cx, 0.03) and np.allclose(cz, 0.02)

    # Kistler 9281B 8-ch with symmetric corner loads -> cx=0, cy=0 when fx=fy=0
    fz_each = np.full(10, 175.0)
    z0 = np.zeros(10)
    cx_k, cy_k, fx_k, fy_k, fz_k = sp.derive_cop_kistler_8ch(z0, z0, z0, z0, fz_each, fz_each, fz_each, fz_each)
    assert np.allclose(cx_k, 0.0) and np.allclose(cy_k, 0.0) and np.allclose(fz_k, 700.0)
    # Shift all load to fz1+fz4 (+a) -> cx = +120 mm
    cx_k2, cy_k2, *_ = sp.derive_cop_kistler_8ch(z0, z0, z0, z0, np.full(10, 350.0), z0, z0, np.full(10, 350.0))
    assert np.allclose(cx_k2, 120.0) and np.allclose(cy_k2, 0.0)


def test_claude_s14_resample_poly_preserves_dc_without_ripple() -> None:
    """S-14: Upsampling a non-zero constant signal (e.g. vertical GRF 700 N) has zero DC imaging ripple."""
    x = np.full(500, 700.0, dtype=np.float64)
    y, applied = sp.resample_poly_signal(x, fs_in=25.0, fs_out=100.0)
    assert applied is True
    assert np.allclose(y, 700.0, atol=1e-10)


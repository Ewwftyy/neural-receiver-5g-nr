"""Known-answer tests for every component the revision results depend on.

    python verify_all.py            (exit code 1 if any test fails)

Each test compares a piece of the simulator or a receiver with an answer that is known
independently: a separate brute-force implementation, a closed-form result, or a property that
must hold by theory. Nothing here is tuned to make the results look good; a FAIL stops the run.
"""
from __future__ import annotations

import copy
import math
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.special import j0

from _common import set_seed

from nrx.classical import (apply_cfo, decode, demap_grid, empirical_channel_covariances, estimate_cfo,
                           grid_llr_to_coded, lmmse_simo_grid)
from nrx.config import ImpairmentConfig, ScenarioConfig, SystemConfig, load_config
from nrx.dd import DecisionDirectedRx
from nrx.lmmse2d import JointLMMSEEstimator, JointLMMSEReceiver
from nrx.system import PUSCHSystem
from nrx.time_channel import TimeDomainTDL, nr_cp_lengths
from plot_results import required_ebno

RESULTS = []
DEV = "cpu"


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def scen(model, ds, speed, domain, imp=None):
    return ScenarioConfig(name="t", kind="tdl", tdl_models=[model], delay_spread_ns=(ds, ds),
                          speed_mps=(speed, speed), impairments=imp or ImpairmentConfig(), domain=domain)


def tx_grid(system, B):
    b = system.binary_source([B, 1, system.tb_size])
    c = system.tx._tb_encoder(b)
    return b, system.tx._resource_grid_mapper(system.tx._layer_mapper(system.tx._mapper(c)))


# ----------------------------------------------------------------------------- time domain
def test_cp_lengths():
    cp = nr_cp_lengths(512)
    ok = cp == [44] + [36] * 13 and sum(cp) + 14 * 512 == 7680
    check("NR cyclic prefix lengths at 15.36 MHz (TS 38.211)", ok,
          f"{cp[0]}/{cp[1]} samples, slot = {sum(cp) + 14 * 512} samples (expected 44/36, 7680 = 0.5 ms)")


def brute_force_td(td, a, delays_samples, grid, prev, nxt):
    """Independent implementation with numpy: build the waveform symbol by symbol, convolve with an
    integer-delay impulse response, cut the receive windows, FFT. a: [B, R, P] constant over the slot."""
    B, R, P = a.shape
    N, F, T = td.N, td.F, td.T
    bins = (np.arange(F) - F // 2) % N
    cps = [36] + [44] + [36] * 13 + [44]          # prev, 14 symbols (symbol 0 long), next-slot symbol 0 long
    syms = [prev] + [grid[:, t] for t in range(T)] + [nxt]
    out = np.zeros((B, R, T, F), complex)
    for b in range(B):
        wave, starts = [], []
        for g, c in zip(syms, cps):
            full = np.zeros(N, complex)
            full[bins] = g[b]
            t = np.fft.ifft(full) * math.sqrt(N)
            wave.append(t[N - c:])
            starts.append(sum(len(w) for w in wave))
            wave.append(t)
        wave = np.concatenate(wave)
        for r in range(R):
            hr = np.zeros(max(delays_samples) + 1, complex)
            for p in range(P):
                hr[delays_samples[p]] += a[b, r, p]
            rx = np.convolve(wave, hr)
            for t in range(T):
                st = starts[t + 1]
                out[b, r, t] = (np.fft.fft(rx[st:st + N]) / math.sqrt(N))[bins]
    return out


def test_td_against_brute_force(system):
    td = TimeDomainTDL(system, "C", (0.0, 0.0), neighbour_data=True)
    B, R = 3, system.cfg.num_rx_ant
    delays = [0, 10, 60, 120, 230]               # samples; 60, 120, 230 exceed the 36-sample CP
    rng = np.random.default_rng(1)
    a = (rng.standard_normal((B, R, len(delays))) + 1j * rng.standard_normal((B, R, len(delays)))) / math.sqrt(2)
    _, x = tx_grid(system, B)
    grid = x[:, 0, 0].numpy()
    prev = (rng.choice([-3, -1, 1, 3], (B, td.F)) + 1j * rng.choice([-3, -1, 1, 3], (B, td.F))) / math.sqrt(10)
    nxt = (rng.choice([-3, -1, 1, 3], (B, td.F)) + 1j * rng.choice([-3, -1, 1, 3], (B, td.F))) / math.sqrt(10)
    a_t = torch.tensor(a, dtype=torch.complex64)[..., None].expand(B, R, len(delays), td.T).contiguous()
    tau = torch.tensor(delays, dtype=torch.float32)[None].expand(B, -1) / td.fs
    y, h = td.apply(a_t, tau, x, torch.tensor(prev, dtype=torch.complex64), torch.tensor(nxt, dtype=torch.complex64))
    # the class normalizes the channel to unit average energy per resource element: undo the same way
    f = (np.arange(td.F) - td.F // 2) * td.scs
    H = np.einsum("brp,pf->brf", a, np.exp(-2j * np.pi * f[None, :] * (np.array(delays) / td.fs)[:, None]))
    c = np.sqrt((np.abs(H) ** 2).mean(axis=(1, 2)))
    ref = brute_force_td(td, a / c[:, None, None], delays, grid, prev, nxt)
    err = np.abs(y[:, 0].numpy() - ref).max() / np.abs(ref).max()
    check("Time-domain channel = independent numpy implementation (echoes up to 6x the CP)", err < 1e-4,
          f"max relative difference {err:.1e}")
    hx = h[:, 0, :, 0, 0].numpy() * grid[:, None]
    sir = 10 * np.log10((np.abs(hx) ** 2).sum() / (np.abs(y[:, 0].numpy() - hx) ** 2).sum())
    check("Echoes beyond the CP do create interference in the test above", sir < 30, f"SIR {sir:.1f} dB")


def test_fractional_delay(system):
    td = TimeDomainTDL(system, "C", (0.0, 0.0), neighbour_data=False)
    B, R = 4, system.cfg.num_rx_ant
    tau_s = np.array([0.0, 0.37e-6, 1.13e-6, 2.05e-6])   # all within the 2.34 us CP, not on the sample grid
    rng = np.random.default_rng(2)
    a = (rng.standard_normal((B, R, 4)) + 1j * rng.standard_normal((B, R, 4))) / math.sqrt(2)
    _, x = tx_grid(system, B)
    a_t = torch.tensor(a, dtype=torch.complex64)[..., None].expand(B, R, 4, td.T).contiguous()
    tau = torch.tensor(tau_s, dtype=torch.float32)[None].expand(B, -1)
    y, h = td.apply(a_t, tau, x)
    hx = h[:, 0, :, 0, 0] * x[:, 0, 0][:, None]
    err = 10 * torch.log10((y[:, 0] - hx).abs().square().sum() / hx.abs().square().sum())
    check("Fractional-delay paths inside the CP give y = h x (interpolation kernel)", float(err) < -50,
          f"residual {float(err):.1f} dB")


def test_noise_and_power(system):
    sc = scen("C", 100, 3, "freq")
    batch = system.generate(256, torch.full((256,), 6.0), sc)
    hx = batch.h[:, 0, :, 0, 0] * batch.x[:, 0, 0][:, None]
    occ = batch.x[:, 0, 0].abs() > 0
    noise = (batch.y[:, 0] - hx)[:, :, occ[0]]
    ratio = float(noise.abs().square().mean() / batch.no.mean())
    hp = float(batch.h.abs().square().mean())
    check("Noise variance in y equals N0", abs(ratio - 1) < 0.03, f"measured/expected = {ratio:.3f}")
    check("Channel normalized to unit average energy", abs(hp - 1) < 0.03, f"E|h|^2 = {hp:.3f}")
    sct = scen("C", 100, 3, "time")
    bt = system.generate(256, torch.full((256,), 40.0), sct)
    hpt = float(bt.h.abs().square().mean())
    check("Time-domain channel normalized the same way", abs(hpt - 1) < 0.03, f"E|h|^2 = {hpt:.3f}")


# ------------------------------------------------------------------------------- estimators
def brute_force_lmmse(est, y, no):
    """float64 numpy LMMSE for each example from the same covariance blocks and pilots."""
    Rap = est.R_ap.numpy().astype(complex)         # R[:, P]
    Rpp = est.R_pp.numpy().astype(complex)         # R[P, P]
    P = est.P.numpy()
    p = est.p.numpy().astype(complex)
    B, Rn = y.shape[0], y.shape[2]
    out = np.zeros((B, Rn, Rap.shape[0]), complex)
    q = np.zeros((B, Rap.shape[0]))
    for b in range(B):
        Ai = np.linalg.inv(Rpp + np.diag(float(no[b].real) / np.abs(p) ** 2))
        for r in range(Rn):
            hls = y[b, 0, r].numpy().reshape(-1)[P] / p
            out[b, r] = Rap @ Ai @ hls
        q[b] = np.real(np.einsum("an,nm,am->a", Rap, Ai, Rap.conj()))
    return out, q


def test_joint_lmmse_brute_force(system):
    sc = scen("C", 1500, 3, "time")
    cov = empirical_channel_covariances(system, sc, cfo_compensation=False, num_batches=4, batch_size=64)
    est = JointLMMSEEstimator(system, *cov)
    batch = system.generate(4, torch.tensor([2.0, 6.0, 10.0, 14.0]), sc)
    h, ev = est(batch.y, batch.no)
    ref, ref_q = brute_force_lmmse(est, batch.y, batch.no)
    d = np.abs(h[:, 0, :, 0, 0].reshape(4, h.shape[2], -1).numpy() - ref).max() / np.abs(ref).max()
    diagR = est.diagR.numpy()
    d2 = np.abs(ev.reshape(4, -1).numpy() - (diagR[None] - ref_q)).max()
    check("Joint LMMSE estimate = float64 brute force", d < 1e-3, f"max relative difference {d:.1e}")
    check("Joint LMMSE error variance = float64 brute force", d2 < 1e-3, f"max difference {d2:.1e}")


def nmse(h_hat, h):
    return 10 * math.log10(float((h_hat.to(h.dtype) - h).abs().square().sum() / h.abs().square().sum()))


def test_lmmse_optimality_and_calibration(system, system1):
    train = scen("A", 100, 7, "freq")
    train.tdl_models = ["A", "B", "C"]
    train.delay_spread_ns = (30.0, 300.0)
    train.speed_mps = (0.0, 15.0)
    for sysm, label, sc in ((system, "TDL-C 1500 ns, 2 DMRS", scen("C", 1500, 3, "freq")),
                            (system, "TDL-C 100 ns, 60 m/s, 2 DMRS", scen("C", 100, 60, "freq")),
                            (system1, "TDL-C 100 ns, 30 m/s, 1 DMRS", scen("C", 100, 30, "freq"))):
        cg = empirical_channel_covariances(sysm, sc, cfo_compensation=False, num_batches=20, batch_size=128)
        cp = empirical_channel_covariances(sysm, train, cfo_compensation=False, num_batches=20, batch_size=128)
        eg, ep = JointLMMSEEstimator(sysm, *cg), JointLMMSEEstimator(sysm, *cp)
        for e in (4.0, 10.0):
            batch = sysm.generate(256, torch.full((256,), e), sc)
            hg, evg = eg(batch.y, batch.no)
            hp, _ = ep(batch.y, batch.no)
            ng, np_ = nmse(hg, batch.h), nmse(hp, batch.h)
            pred = 10 * math.log10(float(evg.mean()))
            check(f"Genie LMMSE at least as accurate as practical ({label}, {e:g} dB)", ng <= np_ + 0.1,
                  f"genie {ng:.1f} dB, practical {np_:.1f} dB")
            check(f"Genie LMMSE error variance matches measured error ({label}, {e:g} dB)", abs(ng - pred) < 0.7,
                  f"measured {ng:.1f} dB, predicted {pred:.1f} dB")


def test_dd_known_answer(system):
    sc = scen("C", 100, 3, "freq")
    cov = empirical_channel_covariances(system, sc, cfo_compensation=False, num_batches=10, batch_size=128)
    dd = DecisionDirectedRx(system, *cov)
    lm = JointLMMSEReceiver(system, *cov)
    errs = {"perfect": 0, "oracle": 0, "dd": 0, "lmmse": 0}
    n = 0
    for _ in range(8):
        batch = system.generate(128, torch.full((128,), 2.0), sc)
        x_hat, no_eff = lmmse_simo_grid(batch.y, batch.no, batch.h, torch.zeros(1))
        bp = decode(system, grid_llr_to_coded(system, demap_grid(system, x_hat, no_eff)))[0]
        for k, bh in (("perfect", bp), ("oracle", dd.oracle(batch.y, batch.no, batch.x)),
                      ("dd", dd(batch.y, batch.no)), ("lmmse", lm(batch.y, batch.no))):
            errs[k] += int((bh != batch.b).reshape(128, -1).any(-1).sum())
        n += 128
    r = {k: v / n for k, v in errs.items()}
    check("DD from the true grid is close to perfect CSI (BLER, 2 dB)", r["oracle"] <= r["perfect"] + 0.03,
          f"oracle {r['oracle']:.3f}, perfect CSI {r['perfect']:.3f}")
    check("DD is not worse than its own first pass (genie statistics)", r["dd"] <= r["lmmse"] + 0.01,
          f"DD {r['dd']:.3f}, LMMSE {r['lmmse']:.3f}")


def test_cfo_estimate(system):
    sc = scen("C", 30, 0.0, "freq")
    batch = system.generate(64, torch.full((64,), 40.0), sc)
    eps = torch.linspace(-0.02, 0.02, 64)
    est = estimate_cfo(system, apply_cfo(batch.y, eps, system.cp_length))
    err = float((est - eps).abs().max())
    check("DMRS-based CFO estimate recovers a known CFO (static channel, 40 dB)", err < 2e-3,
          f"max error {err:.1e} of the subcarrier spacing")


def test_time_correlation(system):
    """The Doppler of the channel actually drawn by the time-domain model (path gains before the
    per-slot power normalization, which both channel models apply and which lowers the apparent
    correlation slightly) must follow Clarke/Jakes, J0(2 pi fD lag dt)."""
    td = TimeDomainTDL(system, "C", (30.0, 30.0))
    td.tdl.delay_spread = 100e-9
    a, _ = td.tdl(2048, td.T, 1.0 / td.symbol_duration)
    a = a[:, 0, :, 0, 0]
    fd = 30.0 * system.cfg.carrier_frequency / 299792458.0
    errs = []
    for lag in (3, 9, 13):
        meas = float((a[..., :-lag] * a[..., lag:].conj()).mean().real / a.abs().square().mean())
        errs.append((lag, meas, float(j0(2 * math.pi * fd * lag * td.symbol_duration))))
    worst = max(abs(m - t) for _, m, t in errs)
    check("Channel time correlation follows Clarke/Jakes (30 m/s, raw path gains)", worst < 0.02,
          ", ".join(f"lag {l}: {m:.3f} vs {t:.3f}" for l, m, t in errs))


# ---------------------------------------------------------------------------- analysis code
def test_threshold_extraction():
    pts = [(e, 10 ** (-(e - 1.0) / 2.0)) for e in np.arange(0, 6.01, 0.5)]     # crosses 10% at 3.0 dB
    v = required_ebno(pts, 0.1)
    never = required_ebno([(e, 0.5) for e in range(5)], 0.1)
    check("10% BLER threshold extraction", abs(v - 3.0) < 1e-6 and math.isnan(never),
          f"found {v:.4f} dB (exact 3.0), never-reaching curve -> {never}")


def test_confidence_interval():
    from scipy import stats as st
    import summarize_rev2 as S
    vals = [8.98, 9.51, 9.74, 11.05]
    mine = S.stats(vals)["ci"]
    ref = st.t.ppf(0.975, 3) * np.std(vals, ddof=1) / 2
    check("95% t-interval over 4 seeds", abs(mine - ref) < 1e-3, f"{mine:.4f} vs scipy {ref:.4f}")


def main():
    t0 = time.time()
    set_seed(11)
    cfg = load_config("../configs/eval_revision.json")
    system = PUSCHSystem(cfg.system, DEV)
    cfg1 = load_config("../configs/eval_1dmrs.json")
    system1 = PUSCHSystem(cfg1.system, DEV)
    test_cp_lengths()
    test_td_against_brute_force(system)
    test_fractional_delay(system)
    test_noise_and_power(system)
    test_joint_lmmse_brute_force(system)
    test_lmmse_optimality_and_calibration(system, system1)
    test_dd_known_answer(system)
    test_cfo_estimate(system)
    test_time_correlation(system)
    test_threshold_extraction()
    test_confidence_interval()
    fails = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} tests passed in {time.time() - t0:.0f} s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

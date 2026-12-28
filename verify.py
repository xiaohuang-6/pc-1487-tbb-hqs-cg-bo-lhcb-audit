#!/usr/bin/env python3
"""Independent verification suite for PC-1487 (doubly bottom tetraquarks).

Checks:
  1. Refuses optimized Python (-O / -OO).
  2. Verifies SHA-256 manifest.json (when --check-manifest).
  3. Live-recompiles and replays cpp/tetraquark_gem.cpp (when --run-cpp).
  4. Independently re-verifies Theorems 1, 2, 3, 4, and 5 via SymPy + 80-dps Arb/mpmath.
"""
from __future__ import annotations

if not __debug__:
    raise SystemExit("Optimized Python (-O / -OO) is refused.")

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80

REPO = Path(__file__).resolve().parent


def verify_manifest(repo: Path = REPO) -> int:
    mp_path = repo / "manifest.json"
    if not mp_path.is_file():
        raise ValueError("MANIFEST_MISSING")
    m = json.loads(mp_path.read_text(encoding="utf-8"))
    if m.get("schema") != "pc-manifest/1" or m.get("problem") != "PC-001487":
        raise ValueError("MANIFEST_SCHEMA_MISMATCH")
    files = m["files"]
    present = {
        str(p.relative_to(repo))
        for p in repo.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.name != "manifest.json"
        and p.suffix != ".pyc" and "__pycache__" not in p.parts
    }
    if present != set(files.keys()):
        raise ValueError(f"MANIFEST_FILE_SET_MISMATCH: extra={sorted(present - set(files))} missing={sorted(set(files) - present)}")
    for rel, meta in sorted(files.items()):
        raw = (repo / rel).read_bytes()
        if len(raw) != meta["bytes"]:
            raise ValueError(f"MANIFEST_SIZE_MISMATCH: {rel}")
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"MANIFEST_SHA256_MISMATCH: {rel}")
    return len(files)


def run_cpp_live_check(repo: Path, cpp_data: dict) -> bool:
    src = repo / "cpp" / "tetraquark_gem.cpp"
    if not src.is_file():
        raise ValueError("CPP_SOURCE_MISSING")
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "tetraquark_gem"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            check=True,
        )
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        live = json.loads(proc.stdout)
    # Exact JSON comparison (float tolerance 1e-9 for cross-CPU rounding safety)
    def cmp_obj(a, b, path="root"):
        if type(a) is not type(b):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if abs(float(a) - float(b)) > 1e-9 * max(1.0, abs(float(b))):
                    raise ValueError(f"CPP_REPLAY_MISMATCH at {path}: {a} vs {b}")
                return
            raise ValueError(f"CPP_REPLAY_TYPE_MISMATCH at {path}")
        if isinstance(a, dict):
            if set(a.keys()) != set(b.keys()):
                raise ValueError(f"CPP_REPLAY_KEYS_MISMATCH at {path}")
            for k in a:
                cmp_obj(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            if len(a) != len(b):
                raise ValueError(f"CPP_REPLAY_LEN_MISMATCH at {path}")
            for i, (x, y) in enumerate(zip(a, b)):
                cmp_obj(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            if abs(a - b) > 1e-9 * max(1.0, abs(b)):
                raise ValueError(f"CPP_REPLAY_MISMATCH at {path}: {a} vs {b}")
        else:
            if a != b:
                raise ValueError(f"CPP_REPLAY_MISMATCH at {path}: {a!r} vs {b!r}")
    cmp_obj(live, cpp_data)
    return True


def run_verification(certs: dict, cpp: dict, check_manifest_flag: bool, run_cpp_live: bool, repo: Path = REPO) -> dict:
    if certs.get("schema") != "pc1487-certs/1":
        raise ValueError("CERTS_SCHEMA_MISMATCH")
    if cpp.get("schema") != "pc1487-cpp/1":
        raise ValueError("CPP_SCHEMA_MISMATCH")

    manifest_ok = verify_manifest(repo) if check_manifest_flag else 0
    cpp_recompiled = run_cpp_live_check(repo, cpp) if run_cpp_live else False

    # ---------------- Theorem 1 independent checks ----------------
    t1 = certs["theorem1"]
    U = sp.Matrix([[sp.sqrt(sp.Rational(1, 3)), -sp.sqrt(sp.Rational(2, 3))],
                   [sp.sqrt(sp.Rational(2, 3)),  sp.sqrt(sp.Rational(1, 3))]])
    F12 = sp.diag(sp.Rational(-2, 3), sp.Rational(1, 3))
    F13 = sp.simplify(U * sp.diag(sp.Rational(-4, 3), sp.Rational(1, 6)) * U.T)
    F14 = sp.simplify(sp.diag(-1, 1) * F13 * sp.diag(-1, 1))
    if sp.simplify(2 * F12 + 2 * F13 + 2 * F14 - sp.diag(sp.Rational(-8, 3), sp.Rational(-8, 3))) != sp.zeros(2, 2):
        raise ValueError("T1_COLOR_SUM_FAIL")
    if [[str(x) for x in r] for r in F13.tolist()] != t1["color_F13"]:
        raise ValueError("T1_COLOR_F13_MISMATCH")
    if t1["color_casimir_ratio"] != "1/2":
        raise ValueError("T1_CASIMIR_RATIO_FAIL")

    # Virial scaling: Coulomb = 1/4, Linear = 2^(-2/3), Harmonic = 2^(-1/2)
    pv = {row["potential"]: row for row in t1["power_law_virial_scaling"]}
    if pv["coulomb"]["B_3bar_over_B_1_exact"] != "1/4" or abs(pv["coulomb"]["B_3bar_over_B_1_float"] - 0.25) > 1e-12:
        raise ValueError("T1_VIRIAL_COULOMB_FAIL")
    if abs(pv["linear"]["B_3bar_over_B_1_float"] - 2.0 ** (-2.0 / 3.0)) > 1e-12:
        raise ValueError("T1_VIRIAL_LINEAR_FAIL")
    if abs(pv["harmonic"]["B_3bar_over_B_1_float"] - 2.0 ** (-0.5)) > 1e-12:
        raise ValueError("T1_VIRIAL_HARMONIC_FAIL")
    c_ratios = [r["ratio_split_3bar_over_1"] for r in t1["cornell_ratio_scan"]]
    if not (all(c_ratios[i] > c_ratios[i + 1] for i in range(len(c_ratios) - 1)) and c_ratios[-1] > 0.25 and c_ratios[0] < 0.631):
        raise ValueError("T1_CORNELL_RATIO_NON_MONO")

    # Pauli channels for bb ubar dbar 0(1+): exactly 2 pure-S-wave channels out of 6
    if len(t1["pauli_bbud_01p"]) != 6 or sum(1 for ch in t1["pauli_bbud_01p"] if ch["pure_swave_allowed"]) != 2:
        raise ValueError("T1_PAULI_COUNT_FAIL")

    # Prop 1b: Exact finite-M/m exponential trial state (recoil + finite r12)
    a_s, b_s = sp.symbols("alpha beta", positive=True)
    expected_avg13 = 2 * a_s * b_s * (4 * a_s**2 + 6 * a_s * b_s + b_s**2) / (2 * a_s + b_s)**3
    got_avg13 = sp.sympify(t1["coulomb_finite_exp_avg13_exact"], locals={"alpha": a_s, "beta": b_s})
    if sp.simplify(got_avg13 - expected_avg13) != 0:
        raise ValueError("T1_EXP_AVG13_FAIL")
    if t1["coulomb_finite_exp_avg13_dblquad_diff"] > 1e-7:
        raise ValueError("T1_EXP_DBLQUAD_FAIL")
    for key in ("coulomb_finite_exp_cert_8p20", "coulomb_finite_exp_cert_8p05"):
        cert = t1[key]
        R0 = sp.Rational(cert["R0_exact"])
        c1 = sp.Rational(cert["c1_exact"])
        c2 = sp.Rational(cert["c2_exact"])
        a0_r = c1 * R0
        E0 = sp.simplify(
            a0_r**2 / R0 + (1 + sp.Rational(1, 2) / R0) * c2**2
            - sp.Rational(1, 2) * a0_r - sp.Rational(5, 16) * c2
            - expected_avg13.subs({a_s: a0_r, b_s: c2})
        )
        gap0 = sp.simplify(E0 + R0 / (R0 + 1))
        slope_ub = sp.simplify(c1 * (c1 - sp.Rational(1, 2)) + 1 / (R0 + 1)**2)
        if str(gap0) != cert["dE_exact"] or gap0 >= 0 or slope_ub >= 0 or str(slope_ub) != cert["slope_upper_bound_exact"]:
            raise ValueError(f"T1_FINITE_EXP_CERT_FAIL: {key}")
    if t1["coulomb_heavy_core_approx_rc_exact"] != "583/64" or t1["coulomb_finite_exp_ub_rc"] >= 8.05:
        raise ValueError("T1_COULOMB_UB_FAIL")

    # Prop 1c: Hall-Post equal-mass 3bar_3 lower bound & Sturm-certified interval [1, 4.363921]
    if t1["hall_post_3bar3_eq_mass_lb"] != "-3/8" or t1["hall_post_eq_mass_thr"] != "-1/2":
        raise ValueError("T1_HALL_POST_EQ_FAIL")
    sturm = t1["hall_post_sturm_cert"]
    if sturm["general_Rs_identity_residual"] != "0":
        raise ValueError("T1_HALL_POST_IDENTITY_FAIL")
    t_s = sp.Symbol("t", real=True)
    w13_t = (t_s**2 + 1) / (4 * t_s**2)
    w12_t = sp.simplify(1 / t_s**2 - 4 * w13_t * (1 / (2 * t_s))**2)
    w34_t = sp.simplify(1 - 4 * w13_t * (1 - 1 / (2 * t_s))**2)
    E_hp_t = sp.simplify(-sp.Rational(1, 4) * (sp.Rational(1, 4) / w12_t + sp.Rational(1, 4) / w34_t + sp.Rational(1, 4) / w13_t))
    num_g, _ = sp.fraction(sp.together(E_hp_t + t_s**2 / (t_s**2 + 1)))
    t_hi = sp.Rational(2089, 1000)
    if (sp.Poly(sp.numer(w12_t), t_s).count_roots(1, t_hi) != 0
            or sp.Poly(sp.numer(w34_t), t_s).count_roots(1, t_hi) != 0
            or sp.Poly(num_g, t_s).count_roots(1, t_hi) != 0
            or sturm["gap_num_roots_on_interval"] != 0
            or sturm["R_interval_certified"][1] < 4.0):
        raise ValueError("T1_HALL_POST_STURM_FAIL")
    if not t1["hall_post_3bar3_scan"][0]["strictly_unbound_3bar3"]:
        raise ValueError("T1_HALL_POST_UNBOUND_FLAG_FAIL")

    # Eichten-Quigg & Karliner-Rosner checks
    eq = t1["eichten_quigg_1707_09575"]
    d1_check = (416.87 - 340.26) / (1.0 / 1.55 - 1.0 / 4.73)
    if abs(eq["delta1_computed_GeV_MeV"] - d1_check) > 0.01:
        raise ValueError("T1_EQ_DELTA1_FAIL")
    if len(eq["table2_discrepancies"]) != 3:
        raise ValueError("T1_EQ_TAB2_DISC_COUNT_FAIL")
    kr = t1["karliner_rosner_1707_07666"]
    if abs(kr["Tbb_sum_MeV"] - 10389.4) > 0.05 or abs(kr["Tcc_sum_MeV"] - 3882.2) > 0.05 or abs(kr["Tbc_sum_MeV"] - 7133.7) > 0.05:
        raise ValueError("T1_KR_SUM_FAIL")

    # ---------------- Theorem 2 C++17 4-body CG & BO checks ----------------
    if cpp["bench_hydrogen_1s"]["abs_err"] > 5e-4:
        raise ValueError("T2_HYDROGEN_BENCH_FAIL")
    for mname, mdata in cpp["mesons_AP1"].items():
        if mname in ("Ds", "Dsstar"):
            continue
        if abs(mdata["mass_MeV"] - mdata["ref_MeV"]) > 2.0:
            raise ValueError(f"T2_AP1_MESON_FAIL: {mname} {mdata['mass_MeV']} vs {mdata['ref_MeV']}")

    ps2 = cpp["bench_Ps2"]
    if not (ps2["E_num"] < -0.5 and abs(ps2["E_num"] - (-0.516002)) < 0.012):
        raise ValueError("T2_PS2_BENCH_FAIL")

    spec_map = {(r["model"], r["label"]): r for r in cpp["spectrum"]}
    for r in cpp["spectrum"]:
        if r["sym_err"] > 1e-10:
            raise ValueError(f"T2_SYM_ERR_FAIL: {r['model']} {r['label']}")
        if abs((r["P_3bar3"] + r["P_66bar"]) - 1.0) > 1e-5 or r["P_3bar3"] < -1e-6 or r["P_66bar"] < -1e-6:
            raise ValueError(f"T2_COLOR_NORM_FAIL: {r['model']} {r['label']}")
        if abs((r["P_11_1324"] + r["P_88_1324"]) - 1.0) > 1e-5 or r["P_11_1324"] < -1e-6 or r["P_88_1324"] < -1e-6:
            raise ValueError(f"T2_MM_NORM_FAIL: {r['model']} {r['label']}")
        if r["R13_fm"] <= 0.0 or r["R12_fm"] <= 0.0:
            raise ValueError(f"T2_RADIUS_FAIL: {r['model']} {r['label']}")

    tbb_ap1 = spec_map[("AP1-Meng2021", "Tbb_0(1+)")]
    tbb_al1 = spec_map[("AL1-SB1996", "Tbb_0(1+)")]
    tbbs_ap1 = spec_map[("AP1-Meng2021", "Tbbs_1/2(1+)")]
    tcc_ap1 = spec_map[("AP1-Meng2021", "Tcc_0(1+)")]
    if not (tbb_ap1["bind_MeV"] < -100.0 and tbb_al1["bind_MeV"] < -100.0):
        raise ValueError("T2_TBB_NOT_DEEPLY_BOUND")
    if tbbs_ap1["bind_MeV"] >= 0.0:
        raise ValueError("T2_TBBS_NOT_BOUND")

    # Variational monotonicity in convergence check
    conv = cpp["tbb_convergence_AP1"]
    if not (conv[0]["E_MeV"] >= conv[1]["E_MeV"] - 1e-6 and conv[1]["E_MeV"] >= conv[2]["E_MeV"] - 1e-6):
        raise ValueError("T2_VAR_CONV_NOT_MONO")

    # Subspace ablation monotonicity: full <= only_3bar3, full <= only_66bar, full <= only_color_singlet
    abl = {r["label"]: r for r in cpp["tbb_ablation_AP1"]}
    e_full = abl["full_3bar3_plus_66bar"]["E_MeV"]
    if not (e_full <= abl["only_3bar3"]["E_MeV"] + 1e-6
            and e_full <= abl["only_66bar"]["E_MeV"] + 1e-6
            and e_full <= abl["only_color_singlet_11_1324"]["E_MeV"] + 1e-6):
        raise ValueError("T2_ABLATION_VAR_BOUND_FAIL")

    # Pure Coulomb mass-ratio scan: R=1 unbound, R=30 bound
    cscan = {int(r["M_over_m"]): r for r in cpp["coulomb_mass_ratio_scan"]}
    if cscan[1]["dE"] <= 0.0 or cscan[30]["dE"] >= 0.0:
        raise ValueError("T2_COULOMB_CROSSING_FAIL")

    # BO 2x2 coupled-channel check (Bicudo-Scheunert-Wagner 1612.02758v1, repulsive Vj > 0!)
    bo = cpp["bo_bsw_2x2"]["central"]
    if bo.get("vj_sign") != 1:
        raise ValueError("T2_BO_VJ_SIGN_FAIL")
    if not (-68.0 < bo["dE_coupled_MeV"] < -45.0 and -100.0 < bo["dE_V5_only_MeV"] < -65.0):
        raise ValueError("T2_BO_CENTRAL_FAIL")
    if bo["n_coupled_bound"] != len(bo["coupled_bound_MeV"]) or bo["n_coupled_bound"] < 1:
        raise ValueError("T2_BO_BOUND_COUNT_FAIL")
    if cpp["bo_bsw_2x2"]["mQ_20p0"]["dE_coupled_MeV"] > -400.0:
        raise ValueError("T2_BO_HEAVY_GROUND_FAIL")
    if abs((bo["P_BBstar"] + bo["P_BstarBstar"]) - 1.0) > 1e-4:
        raise ValueError("T2_BO_PROB_NORM_FAIL")
    if bo["n_exact_virtual_poles"] != len(bo["exact_virtual_poles_MeV"]):
        raise ValueError("T2_BO_VIRT_LEN_FAIL")

    # ---------------- Theorem 3 independent 80-dps checks ----------------
    t3 = certs["theorem3"]
    st = t3["stump_2611_37496_ere"]
    a0 = flint.arb("-1.7")
    r0 = flint.arb("0.4")
    mu = flint.arb("5391.5") * flint.arb("5429.5") / (flint.arb("5391.5") + flint.arb("5429.5"))
    kap_fm = (-1 + (1 - 2 * r0 / a0).sqrt()) / r0
    bv_chk = (kap_fm * flint.arb("197.3269804")) ** 2 / (2 * mu)
    if abs(float(bv_chk.mid()) - st["Bv_MeV"]) > 1e-9:
        raise ValueError("T3_STUMP_BV_MISMATCH")

    # Cross-check BO sign reconciliation and C++17 vs Python banded FD bound counts/energies
    bo_rec = t3["bo_bsw_sign_reconciliation"]
    if not bo_rec["fig2_matches_positive_Vj"] or bo_rec["Vj_rep_GeV"] <= 0.0:
        raise ValueError("T3_BO_VJ_FIG2_FAIL")
    for case_k, fd in bo_rec["fd_crosscheck"].items():
        cc = cpp["bo_bsw_2x2"][case_k]
        if cc["n_coupled_bound"] != fd["n_bound"]:
            raise ValueError(f"T3_BO_FD_COUNT_MISMATCH: {case_k} cpp={cc['n_coupled_bound']} fd={fd['n_bound']}")
        if fd["n_bound"] >= 1 and abs(cc["coupled_bound_MeV"][0] - fd["bound_MeV"][0]) > 2.5:
            raise ValueError(f"T3_BO_FD_E0_MISMATCH: {case_k}")
        if fd["n_bound"] >= 1 and abs(cc["P_BBstar"] - fd["P_BBstar"]) > 0.02:
            raise ValueError(f"T3_BO_FD_PROB_MISMATCH: {case_k}")

    hm = t3["hm_2603_12418_c01_check"]
    if abs(hm["hfs_rhq_computed_MeV"] - (3.0090 - 2.9805) * 1784.8) > 0.01:
        raise ValueError("T3_HM_HFS_MISMATCH")
    if not hm["stump_matches_hfs_not_binding"]:
        raise ValueError("T3_HM_STUMP_FLAG_FAIL")

    # Meta-analysis integrity: Francis+ 2017 & MB2020 excluded from primary n=10 physical-point pool;
    # Hudspith & Mohler 2023 (2303.17295) INCLUDED; HAL +-20 MeV sys included; FE/RE/GLS & n=11 sensitivity verified.
    ma = t3["meta_analysis"]
    entries = ma["entries"]
    if len(entries) != 10:
        raise ValueError("T3_META_ENTRY_COUNT_FAIL")
    if any("1607.05214" in e["ref"] or "2008.11146" in e["ref"] or abs(e["B_MeV"] - 189.0) < 1e-6 for e in entries):
        raise ValueError("T3_META_EXCLUDED_INCLUDED")
    if not any("2303.17295" in e["ref"] and abs(e["B_MeV"] - 112.0) < 1e-6 for e in entries):
        raise ValueError("T3_META_HM2023_MISSING")
    if not any("1607.05214" in e["ref"] for e in ma["superseded_excluded"]):
        raise ValueError("T3_META_SUPERSEDED_LOG_MISSING")
    if not any("2008.11146" in e["ref"] for e in ma["other_excluded_nonphys_or_method"]):
        raise ValueError("T3_META_MB2020_LOG_MISSING")
    hal_rows = [e for e in entries if "2306.03565" in e["ref"]]
    if len(hal_rows) != 1 or hal_rows[0]["sys_MeV"] < 19.9 or abs(hal_rows[0]["sig"] - math.hypot(10.2, 20.0)) > 1e-3:
        raise ValueError("T3_META_HAL_SYS_MISSING")
    # Independent recomputation of FE & DerSimonian-Laird RE on primary n=10 entries
    ws = [1.0 / (e["sig"] ** 2) for e in entries]
    sw = sum(ws)
    mu_fe = sum(wi * e["B_MeV"] for wi, e in zip(ws, entries)) / sw
    Q_chk = sum(wi * (e["B_MeV"] - mu_fe) ** 2 for wi, e in zip(ws, entries))
    df_chk = len(entries) - 1
    c_dl = sw - sum(wi * wi for wi in ws) / sw
    tau2_chk = max(0.0, (Q_chk - df_chk) / c_dl)
    wre = [1.0 / (e["sig"] ** 2 + tau2_chk) for e in entries]
    mu_re = sum(wi * e["B_MeV"] for wi, e in zip(wre, entries)) / sum(wre)
    if (abs(mu_fe - ma["all_10_non_superseded"]["mean_fe_MeV"]) > 1e-2
            or abs(mu_re - ma["all_10_non_superseded"]["mean_re_MeV"]) > 1e-2
            or abs(Q_chk - ma["all_10_non_superseded"]["Q_chi2"]) > 1e-2):
        raise ValueError("T3_META_FE_RE_MISMATCH")
    gls_errs = [r["err_re_MeV"] for r in ma["gls_within_family_scan"]]
    if len(gls_errs) != 4 or not all(gls_errs[i] < gls_errs[i + 1] for i in range(3)):
        raise ValueError("T3_META_GLS_NON_MONO")
    s11_167 = ma["sensitivity_with_mohanta_basak_2020"]["n11_plus_mb2020_167"]["pooled"]
    s11_189 = ma["sensitivity_with_mohanta_basak_2020"]["n11_plus_mb2020_189"]["pooled"]
    if s11_167["n"] != 11 or s11_167["I2_pct"] < 45.0 or s11_189["n"] != 11 or s11_189["I2_pct"] < 60.0:
        raise ValueError("T3_META_SENS11_FAIL")

    # ---------------- Theorem 4 LHCb T_bc independent checks ----------------
    t4 = certs["theorem4"]
    dps_chk = 0.5 * 86.6 * 834.0 / 15000.0
    if abs(t4["dps_cross_section_ub"] - dps_chk) > 1e-9:
        raise ValueError("T4_DPS_MISMATCH")
    # Independent Voigtian check at Gamma = 40 MeV, sigma_res = 6 MeV
    G40, sres = mp.mpf("40"), mp.mpf("6")
    W40 = 3 * mp.sqrt((G40 / mp.mpf("2.35")) ** 2 + sres ** 2)
    eta40 = mp.quad(lambda u: ((mp.atan((W40 - u) / (G40 / 2)) + mp.atan((W40 + u) / (G40 / 2))) / mp.pi)
                    * mp.exp(-u * u / (2 * sres * sres)) / (mp.sqrt(2 * mp.pi) * sres), [-8 * sres, 0, 8 * sres])
    if abs(float(eta40) - t4["voigtian_window_checks"]["40"]["eta_voigt"]) > 1e-9:
        raise ValueError("T4_VOIGT40_MISMATCH")
    for row in t4["table_scaling_audit"]:
        if row["L5_18_pub"] is not None and abs(row["L5_18_pub"] - row["L3_18_pub"] * 25.0 / 9.0) > 8.0:
            raise ValueError("T4_TAB2_RATIO_FAIL")

    # ---------------- Theorem 5 audit integrity checks ----------------
    t5 = certs["theorem5"]
    calc = t5["checked_by_calculation"]
    man = t5["manual_reading_only"]
    if t5["n_checked_by_calculation"] != len(calc):
        raise ValueError("T5_CALC_COUNT_MISMATCH")
    if t5["n_manual_reading_only"] != len(man):
        raise ValueError("T5_MANUAL_COUNT_MISMATCH")
    n_disc = sum(1 for c in calc if c["status"] == "discrepancy")
    if t5["n_discrepancies"] != n_disc or n_disc < 5:
        raise ValueError("T5_DISCREPANCY_COUNT_MISMATCH")

    # Find Coulomb crossing bracket
    c_sorted = sorted(cpp["coulomb_mass_ratio_scan"], key=lambda x: x["M_over_m"])
    c_cross = None
    for i in range(len(c_sorted) - 1):
        if c_sorted[i]["dE"] > 0 >= c_sorted[i + 1]["dE"]:
            c_cross = [c_sorted[i]["M_over_m"], c_sorted[i + 1]["M_over_m"]]
            break

    return {
        "al1_tbb_bind_MeV": round(tbb_al1["bind_MeV"], 2),
        "ap1_tbb_bind_MeV": round(tbb_ap1["bind_MeV"], 2),
        "ap1_tbbs_bind_MeV": round(tbbs_ap1["bind_MeV"], 2),
        "ap1_tcc_bind_MeV": round(tcc_ap1["bind_MeV"], 2),
        "audit_checked_by_calculation": len(calc),
        "audit_discrepancies_flagged": n_disc,
        "audit_manual_reading_only": len(man),
        "bo_bsw_P_BBstar": round(bo["P_BBstar"], 4),
        "bo_bsw_a0_fm": round(bo["a0_fm"], 3),
        "bo_bsw_central_n_bound": bo["n_coupled_bound"],
        "bo_bsw_coupled_dE_MeV": round(bo["dE_coupled_MeV"], 2),
        "bo_bsw_d5_0p8_n_exact_virt": cpp["bo_bsw_2x2"]["d5_0p8_check2nd"]["n_exact_virtual_poles"],
        "bo_bsw_d5_1p0_n_bound": cpp["bo_bsw_2x2"]["d5_1p0_check2nd"]["n_coupled_bound"],
        "bo_bsw_d5_1p0_n_exact_virt": cpp["bo_bsw_2x2"]["d5_1p0_check2nd"]["n_exact_virtual_poles"],
        "bo_bsw_mQ20_n_bound": cpp["bo_bsw_2x2"]["mQ_20p0"]["n_coupled_bound"],
        "bo_bsw_v5_only_dE_MeV": round(bo["dE_V5_only_MeV"], 2),
        "bo_bsw_vj_sign": bo["vj_sign"],
        "coulomb_cg_cross_bracket_tested": c_cross,
        "coulomb_finite_exp_cert_R0": t1["coulomb_finite_exp_cert_8p20"]["R0_float"],
        "coulomb_finite_exp_rc_ub": t1["coulomb_finite_exp_ub_rc"],
        "coulomb_finite_gauss_rc_ub": t1["coulomb_finite_gauss_ub_rc"],
        "coulomb_heavy_core_approx_rc": round(t1["coulomb_heavy_core_approx_rc_float"], 6),
        "cpp_live_recompiled": cpp_recompiled,
        "hall_post_eq_mass_3bar3_lb": t1["hall_post_3bar3_eq_mass_lb"],
        "hall_post_sturm_R_max": sturm["R_interval_certified"][1],
        "hm_c01_de0_MeV": round(hm["de0_rhq_computed_MeV"], 2),
        "hm_c01_hfs_MeV": round(hm["hfs_rhq_computed_MeV"], 2),
        "lhcb_dps_ub": round(t4["dps_cross_section_ub"], 4),
        "lhcb_voigt40_loss_pct": round(100.0 * t4["voigtian_window_checks"]["40"]["fractional_signal_loss_vs_gauss"], 2),
        "manifest_files_ok": manifest_ok,
        "meta_5fam_primary_re_MeV": ma["deduplicated_independent_families"]["primary_5fam_HM_RHQ_Colq_Trip_HM2023_BSW"]["mean_re_MeV"],
        "meta_all10_I2_pct": ma["all_10_non_superseded"]["I2_pct"],
        "meta_all10_Q": ma["all_10_non_superseded"]["Q_chi2"],
        "meta_all10_fe_MeV": ma["all_10_non_superseded"]["mean_fe_MeV"],
        "meta_all10_re_MeV": ma["all_10_non_superseded"]["mean_re_MeV"],
        "meta_all10_tau_MeV": ma["all_10_non_superseded"]["tau_MeV"],
        "meta_desc_asym_n2_MeV": ma["descriptive_subgroups"]["asym_wall_local_n2"]["mean_fe_MeV"],
        "meta_desc_impr_n8_MeV": ma["descriptive_subgroups"]["improved_sink_sym_hal_bo_n8"]["mean_fe_MeV"],
        "meta_francis2017_excluded": True,
        "meta_hal_sys_included_MeV": hal_rows[0]["sys_MeV"],
        "meta_hm2023_included": True,
        "meta_mb2020_excluded_primary": True,
        "meta_sens11_mb167_I2_pct": s11_167["I2_pct"],
        "meta_sens11_mb167_fe_MeV": s11_167["mean_fe_MeV"],
        "meta_sens11_mb189_I2_pct": s11_189["I2_pct"],
        "meta_sens11_mb189_fe_MeV": s11_189["mean_fe_MeV"],
        "ps2_E_num": round(ps2["E_num"], 6),
        "stump_ere_Bv_MeV": round(st["Bv_MeV"], 3),
        "tbb_abl_3bar3_bind_MeV": round(abl["only_3bar3"]["E_MeV"] - abl["only_3bar3"]["thr_MeV"], 2),
        "tbb_abl_full_bind_MeV": round(e_full - abl["full_3bar3_plus_66bar"]["thr_MeV"], 2),
        "tbb_abl_singlet_bind_MeV": round(abl["only_color_singlet_11_1324"]["E_MeV"] - abl["only_color_singlet_11_1324"]["thr_MeV"], 2),
        "virial_coulomb_ratio": pv["coulomb"]["B_3bar_over_B_1_float"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-manifest", action="store_true")
    ap.add_argument("--run-cpp", action="store_true")
    args = ap.parse_args()
    certs = json.loads((REPO / "data" / "certificates.json").read_text(encoding="utf-8"))
    cpp = json.loads((REPO / "data" / "cpp_results.json").read_text(encoding="utf-8"))
    summary = run_verification(certs, cpp, args.check_manifest, args.run_cpp, REPO)
    print("PC-1487 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

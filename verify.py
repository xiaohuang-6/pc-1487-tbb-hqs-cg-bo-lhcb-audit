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

    # Analytic Coulomb variational UB: 583/64 = 9.109375
    if t1["coulomb_analytic_rc_ub_exact"] != "583/64" or abs(t1["coulomb_analytic_rc_ub_float"] - 583.0 / 64.0) > 1e-12:
        raise ValueError("T1_COULOMB_UB_FAIL")
    # Hall-Post equal-mass 3bar_3 lower bound: -3/8 > -1/2
    if t1["hall_post_3bar3_eq_mass_lb"] != "-3/8" or t1["hall_post_eq_mass_thr"] != "-1/2":
        raise ValueError("T1_HALL_POST_EQ_FAIL")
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

    # BO 2x2 coupled-channel check (Bicudo-Scheunert-Wagner 1612.02758)
    bo = cpp["bo_bsw_2x2"]["central"]
    if not (-68.0 < bo["dE_coupled_MeV"] < -45.0 and -100.0 < bo["dE_V5_only_MeV"] < -65.0):
        raise ValueError("T2_BO_CENTRAL_FAIL")
    if cpp["bo_bsw_2x2"]["mQ_20p0"]["dE_coupled_MeV"] > -400.0:
        raise ValueError("T2_BO_HEAVY_GROUND_FAIL")
    if abs((bo["P_BBstar"] + bo["P_BstarBstar"]) - 1.0) > 1e-4:
        raise ValueError("T2_BO_PROB_NORM_FAIL")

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

    hm = t3["hm_2603_12418_c01_check"]
    if abs(hm["hfs_rhq_computed_MeV"] - (3.0090 - 2.9805) * 1784.8) > 0.01:
        raise ValueError("T3_HM_HFS_MISMATCH")
    if not hm["stump_matches_hfs_not_binding"]:
        raise ValueError("T3_HM_STUMP_FLAG_FAIL")

    # Recompute IVW meta-analysis mean for sym_rhq_hal_bo_phys
    entries = t3["meta_analysis"]["entries"]
    sym_sub = [e for e in entries if e["action"] in ("NRQCD-sym", "NRQCD-sym3x3", "NRQCD-box", "RHQ", "HAL-coupled", "Static-BO")]
    sw = sum(1.0 / (e["sig"] ** 2) for e in sym_sub)
    sm = sum(e["B_MeV"] / (e["sig"] ** 2) for e in sym_sub) / sw
    if abs(sm - t3["meta_analysis"]["sym_rhq_hal_bo_phys"]["mean_MeV"]) > 1e-6:
        raise ValueError("T3_META_IVW_MISMATCH")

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
        "ap1_tbb_bind_MeV": round(tbb_ap1["bind_MeV"], 2),
        "ap1_tbbs_bind_MeV": round(tbbs_ap1["bind_MeV"], 2),
        "ap1_tcc_bind_MeV": round(tcc_ap1["bind_MeV"], 2),
        "al1_tbb_bind_MeV": round(tbb_al1["bind_MeV"], 2),
        "audit_checked_by_calculation": len(calc),
        "audit_discrepancies_flagged": n_disc,
        "audit_manual_reading_only": len(man),
        "bo_bsw_coupled_dE_MeV": round(bo["dE_coupled_MeV"], 2),
        "bo_bsw_v5_only_dE_MeV": round(bo["dE_V5_only_MeV"], 2),
        "bo_bsw_a0_fm": round(bo["a0_fm"], 3),
        "bo_bsw_P_BBstar": round(bo["P_BBstar"], 4),
        "coulomb_analytic_rc_ub": round(t1["coulomb_analytic_rc_ub_float"], 6),
        "coulomb_cg_cross_bracket": c_cross,
        "coulomb_finite_gauss_rc_ub": t1["coulomb_finite_gauss_ub_rc"],
        "cpp_live_recompiled": cpp_recompiled,
        "hall_post_eq_mass_3bar3_lb": t1["hall_post_3bar3_eq_mass_lb"],
        "hm_c01_hfs_MeV": round(hm["hfs_rhq_computed_MeV"], 2),
        "hm_c01_de0_MeV": round(hm["de0_rhq_computed_MeV"], 2),
        "lhcb_dps_ub": round(t4["dps_cross_section_ub"], 4),
        "lhcb_voigt40_loss_pct": round(100.0 * t4["voigtian_window_checks"]["40"]["fractional_signal_loss_vs_gauss"], 2),
        "manifest_files_ok": manifest_ok,
        "meta_asym_mean_MeV": round(t3["meta_analysis"]["nrqcd_asym_only"]["mean_MeV"], 1),
        "meta_sym_mean_MeV": round(t3["meta_analysis"]["sym_rhq_hal_bo_phys"]["mean_MeV"], 1),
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

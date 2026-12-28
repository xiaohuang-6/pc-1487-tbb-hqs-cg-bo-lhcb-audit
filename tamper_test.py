#!/usr/bin/env python3
"""Adversarial tamper test suite (31 tests) for PC-1487 verification.

Each test mutates a single mathematical certificate, C++17 output field, audit
entry, or manifest file in an isolated copy and asserts the EXACT expected
rejection error string.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify as V  # noqa: E402

REPO = Path(__file__).resolve().parent


def expect_fail(label: str, fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if substr not in msg:
            raise AssertionError(f"[{label}] wrong error: expected {substr!r}, got {msg!r}")
        print(f"  PASS {label} -> rejected ({substr})")
        return
    raise AssertionError(f"[{label}] unexpectedly PASSED!")


def main() -> None:
    certs0 = json.loads((REPO / "data" / "certificates.json").read_text(encoding="utf-8"))
    cpp0 = json.loads((REPO / "data" / "cpp_results.json").read_text(encoding="utf-8"))

    V.run_verification(copy.deepcopy(certs0), copy.deepcopy(cpp0), True, False, REPO)

    tests = []

    def mcerts(mutator):
        c = copy.deepcopy(certs0)
        mutator(c)
        return lambda: V.run_verification(c, copy.deepcopy(cpp0), False, False, REPO)

    def mcpp(mutator):
        c = copy.deepcopy(cpp0)
        mutator(c)
        return lambda: V.run_verification(copy.deepcopy(certs0), c, False, False, REPO)

    tests.append(("T01_certs_schema", mcerts(lambda c: c.update(schema="bad")), "CERTS_SCHEMA_MISMATCH"))
    tests.append(("T02_cpp_schema", mcpp(lambda c: c.update(schema="bad")), "CPP_SCHEMA_MISMATCH"))
    tests.append(("T03_color_F13", mcerts(lambda c: c["theorem1"]["color_F13"][0].__setitem__(0, "-1")), "T1_COLOR_F13_MISMATCH"))
    tests.append(("T04_casimir_ratio", mcerts(lambda c: c["theorem1"].update(color_casimir_ratio="1/4")), "T1_CASIMIR_RATIO_FAIL"))
    tests.append(("T05_virial_coulomb", mcerts(lambda c: c["theorem1"]["power_law_virial_scaling"][0].update(B_3bar_over_B_1_exact="1/2")), "T1_VIRIAL_COULOMB_FAIL"))
    tests.append(("T06_virial_linear", mcerts(lambda c: c["theorem1"]["power_law_virial_scaling"][1].update(B_3bar_over_B_1_float=0.5)), "T1_VIRIAL_LINEAR_FAIL"))
    tests.append(("T07_cornell_non_mono", mcerts(lambda c: c["theorem1"]["cornell_ratio_scan"][2].update(ratio_split_3bar_over_1=0.9)), "T1_CORNELL_RATIO_NON_MONO"))
    tests.append(("T08_pauli_count", mcerts(lambda c: c["theorem1"]["pauli_bbud_01p"][0].update(pure_swave_allowed=False)), "T1_PAULI_COUNT_FAIL"))
    tests.append(("T09_coulomb_finite_exp_cert", mcerts(lambda c: c["theorem1"]["coulomb_finite_exp_cert_8p20"].update(dE_exact="1/10")), "T1_FINITE_EXP_CERT_FAIL"))
    tests.append(("T10_hall_post_eq", mcerts(lambda c: c["theorem1"].update(hall_post_3bar3_eq_mass_lb="-1/2")), "T1_HALL_POST_EQ_FAIL"))
    tests.append(("T10b_hall_post_sturm", mcerts(lambda c: c["theorem1"]["hall_post_sturm_cert"].update(gap_num_roots_on_interval=1)), "T1_HALL_POST_STURM_FAIL"))
    tests.append(("T10c_exp_avg13", mcerts(lambda c: c["theorem1"].update(coulomb_finite_exp_avg13_exact="alpha*beta")), "T1_EXP_AVG13_FAIL"))
    tests.append(("T11_eq_delta1", mcerts(lambda c: c["theorem1"]["eichten_quigg_1707_09575"].update(delta1_computed_GeV_MeV=170.0)), "T1_EQ_DELTA1_FAIL"))
    tests.append(("T12_kr_sum", mcerts(lambda c: c["theorem1"]["karliner_rosner_1707_07666"].update(Tbb_sum_MeV=10300.0)), "T1_KR_SUM_FAIL"))
    tests.append(("T13_h1s_bench", mcpp(lambda c: c["bench_hydrogen_1s"].update(abs_err=0.1)), "T2_HYDROGEN_BENCH_FAIL"))
    tests.append(("T14_ap1_meson", mcpp(lambda c: c["mesons_AP1"]["B"].update(mass_MeV=5290.0)), "T2_AP1_MESON_FAIL"))
    tests.append(("T15_ps2_bench", mcpp(lambda c: c["bench_Ps2"].update(E_num=-0.49)), "T2_PS2_BENCH_FAIL"))
    tests.append(("T16_var_conv_mono", mcpp(lambda c: c["tbb_convergence_AP1"][2].update(E_MeV=c["tbb_convergence_AP1"][0]["E_MeV"] + 5.0)), "T2_VAR_CONV_NOT_MONO"))
    tests.append(("T17_ablation_var", mcpp(lambda c: c["tbb_ablation_AP1"][0].update(E_MeV=c["tbb_ablation_AP1"][1]["E_MeV"] + 5.0)), "T2_ABLATION_VAR_BOUND_FAIL"))
    tests.append(("T18_bo_prob_norm", mcpp(lambda c: c["bo_bsw_2x2"]["central"].update(P_BBstar=0.5)), "T2_BO_PROB_NORM_FAIL"))
    tests.append(("T18b_bo_vj_sign", mcpp(lambda c: c["bo_bsw_2x2"]["central"].update(vj_sign=-1)), "T2_BO_VJ_SIGN_FAIL"))
    tests.append(("T18c_bo_fd_count", mcpp(lambda c: c["bo_bsw_2x2"]["central"].update(n_coupled_bound=2, coupled_bound_MeV=[-51.0, -1.0])), "T3_BO_FD_COUNT_MISMATCH"))
    tests.append(("T19_stump_bv", mcerts(lambda c: c["theorem3"]["stump_2611_37496_ere"].update(Bv_MeV=5.0)), "T3_STUMP_BV_MISMATCH"))
    tests.append(("T19b_meta_francis_readd", mcerts(lambda c: c["theorem3"]["meta_analysis"]["entries"].__setitem__(0, {"ref": "Francis+ 2017 (1607.05214)", "family": "PACS-CS", "subgroup": "asym_wall_local", "sym_group": "non_sym", "action": "NRQCD-wall-local", "B_MeV": 189.0, "stat_MeV": 10.0, "sys_MeV": 0.0, "sig": 10.0})), "T3_META_EXCLUDED_INCLUDED"))
    tests.append(("T19c_meta_hal_sys_drop", mcerts(lambda c: [e.update(sys_MeV=0.0, sig=10.2) for e in c["theorem3"]["meta_analysis"]["entries"] if "2306.03565" in e["ref"]]), "T3_META_HAL_SYS_MISSING"))
    tests.append(("T19d_meta_gls_non_mono", mcerts(lambda c: c["theorem3"]["meta_analysis"]["gls_within_family_scan"][3].update(err_re_MeV=1.0)), "T3_META_GLS_NON_MONO"))
    tests.append(("T19e_meta_hm2023_drop", mcerts(lambda c: c["theorem3"]["meta_analysis"]["entries"].__setitem__(2, {"ref": "Fake 2023", "family": "CLS-Nf2+1", "subgroup": "improved_other", "sym_group": "non_sym", "action": "NRQCD", "B_MeV": 100.0, "stat_MeV": 10.0, "sys_MeV": 0.0, "sig": 10.0})), "T3_META_HM2023_MISSING"))
    tests.append(("T19f_meta_sens11_tamper", mcerts(lambda c: c["theorem3"]["meta_analysis"]["sensitivity_with_mohanta_basak_2020"]["n11_plus_mb2020_167"]["pooled"].update(I2_pct=5.0)), "T3_META_SENS11_FAIL"))
    tests.append(("T20_voigt40_loss", mcerts(lambda c: c["theorem4"]["voigtian_window_checks"]["40"].update(eta_voigt=0.997)), "T4_VOIGT40_MISMATCH"))
    tests.append(("T21_audit_disc_count", mcerts(lambda c: c["theorem5"].update(n_discrepancies=0)), "T5_DISCREPANCY_COUNT_MISMATCH"))

    def tamper_manifest() -> None:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
            readme = dst / "README.md"
            readme.write_text(readme.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
            V.verify_manifest(dst)

    tests.append(("T22_manifest_sha256_tamper", tamper_manifest, "MANIFEST_SIZE_MISMATCH"))

    print(f"Running {len(tests)} adversarial tamper tests...")
    for label, fn, substr in tests:
        expect_fail(label, fn, substr)
    print(f"TAMPER_TESTS_REJECTED={len(tests)}/{len(tests)}")


if __name__ == "__main__":
    main()

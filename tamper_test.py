#!/usr/bin/env python3
"""Adversarial tamper test suite (22 tests) for PC-1487 verification.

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
    tests.append(("T09_coulomb_ub_exact", mcerts(lambda c: c["theorem1"].update(coulomb_analytic_rc_ub_exact="9/1")), "T1_COULOMB_UB_FAIL"))
    tests.append(("T10_hall_post_eq", mcerts(lambda c: c["theorem1"].update(hall_post_3bar3_eq_mass_lb="-1/2")), "T1_HALL_POST_EQ_FAIL"))
    tests.append(("T11_eq_delta1", mcerts(lambda c: c["theorem1"]["eichten_quigg_1707_09575"].update(delta1_computed_GeV_MeV=170.0)), "T1_EQ_DELTA1_FAIL"))
    tests.append(("T12_kr_sum", mcerts(lambda c: c["theorem1"]["karliner_rosner_1707_07666"].update(Tbb_sum_MeV=10300.0)), "T1_KR_SUM_FAIL"))
    tests.append(("T13_h1s_bench", mcpp(lambda c: c["bench_hydrogen_1s"].update(abs_err=0.1)), "T2_HYDROGEN_BENCH_FAIL"))
    tests.append(("T14_ap1_meson", mcpp(lambda c: c["mesons_AP1"]["B"].update(mass_MeV=5290.0)), "T2_AP1_MESON_FAIL"))
    tests.append(("T15_ps2_bench", mcpp(lambda c: c["bench_Ps2"].update(E_num=-0.49)), "T2_PS2_BENCH_FAIL"))
    tests.append(("T16_var_conv_mono", mcpp(lambda c: c["tbb_convergence_AP1"][2].update(E_MeV=c["tbb_convergence_AP1"][0]["E_MeV"] + 5.0)), "T2_VAR_CONV_NOT_MONO"))
    tests.append(("T17_ablation_var", mcpp(lambda c: c["tbb_ablation_AP1"][0].update(E_MeV=c["tbb_ablation_AP1"][1]["E_MeV"] + 5.0)), "T2_ABLATION_VAR_BOUND_FAIL"))
    tests.append(("T18_bo_prob_norm", mcpp(lambda c: c["bo_bsw_2x2"]["central"].update(P_BBstar=0.5)), "T2_BO_PROB_NORM_FAIL"))
    tests.append(("T19_stump_bv", mcerts(lambda c: c["theorem3"]["stump_2611_37496_ere"].update(Bv_MeV=5.0)), "T3_STUMP_BV_MISMATCH"))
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

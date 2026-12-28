// PC-1487: Zero-dependency ISO C++17 engine for:
//   (1) Exact 2-body meson bound states (radial FD + tridiagonal QL)
//   (2) Exact 4-body Q1 Q2 qbar3 qbar4 correlated-Gaussian variational solver
//       with exact SU(3)_c x SU(2)_s x Fermi antisymmetrization (P12, P34)
//       and canonical orthogonalization + Householder-QL eigensolver
//   (3) Benchmark validation: hydrogen atom 1s, Ps2 (e+e+e-e-), AP1-Meng2021, AL1-SB1996
//   (4) 2x2 coupled-channel Born-Oppenheimer radial Schrodinger + s-wave scattering
//       solver for lattice static potentials V_5(r), V_j(r) (arXiv:1612.02758)
//
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -Werror cpp/tetraquark_gem.cpp -o /tmp/tetraquark_gem
// Deterministic: fixed seed, single-threaded, reproducible JSON output.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double HBARC_GEV_FM = 0.1973269804;

// ---------------- Symmetric dense eigensolver (Householder + implicit QL) ----------------
// Computes all eigenvalues and (if want_vecs) eigenvectors (columns of z).
void sym_eigen(int n, const std::vector<double>& a_in, std::vector<double>& evals,
               std::vector<double>& z, bool want_vecs = true) {
    z = a_in;
    evals.assign(n, 0.0);
    std::vector<double> e(n, 0.0);

    // Householder tridiagonalization (Tred2, numerical recipes convention, clean & exact)
    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    if (want_vecs) z[j * n + i] = z[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; ++k) g += z[k * n + j] * z[i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = z[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; ++k) {
                        z[j * n + k] -= (f * e[k] + g * z[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        evals[i] = h;
    }
    if (want_vecs) evals[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (want_vecs) {
            if (evals[i] != 0.0) {
                for (int j = 0; j < i; ++j) {
                    double g = 0.0;
                    for (int k = 0; k < i; ++k) g += z[i * n + k] * z[k * n + j];
                    for (int k = 0; k < i; ++k) z[k * n + j] -= g * z[k * n + i];
                }
            }
            evals[i] = z[i * n + i];
            z[i * n + i] = 1.0;
            for (int j = 0; j < i; ++j) {
                z[j * n + i] = 0.0;
                z[i * n + j] = 0.0;
            }
        } else {
            evals[i] = z[i * n + i];
        }
    }

    // Shift e[] down
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    auto pythag = [](double a, double b) {
        double absa = std::abs(a), absb = std::abs(b);
        if (absa > absb) return absa * std::sqrt(1.0 + (absb / absa) * (absb / absa));
        return (absb == 0.0) ? 0.0 : absb * std::sqrt(1.0 + (absa / absb) * (absa / absb));
    };

    // Implicit QL with Wilkinson shift
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::abs(evals[m]) + std::abs(evals[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 100) throw std::runtime_error("sym_eigen QL failed to converge");
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = evals[m] - evals[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        evals[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[i + 1] = g + p;
                    g = c * r - b;
                    if (want_vecs) {
                        for (int k = 0; k < n; ++k) {
                            f = z[k * n + i + 1];
                            z[k * n + i + 1] = s * z[k * n + i] + c * f;
                            z[k * n + i] = c * z[k * n + i] - s * f;
                        }
                    }
                }
                if (r == 0.0 && i >= l) continue;
                evals[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    // Sort ascending
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return evals[a] < evals[b]; });
    std::vector<double> evals_s(n);
    std::vector<double> z_s(want_vecs ? n * n : 0);
    for (int j = 0; j < n; ++j) {
        evals_s[j] = evals[perm[j]];
        if (want_vecs) {
            for (int i = 0; i < n; ++i) z_s[i * n + j] = z[i * n + perm[j]];
        }
    }
    evals.swap(evals_s);
    if (want_vecs) z.swap(z_s);
}

// Fast tridiagonal QL for 2-body radial FD
void tridiag_eigen(const std::vector<double>& d_in, const std::vector<double>& e_in,
                   std::vector<double>& evals, double* ground_vec = nullptr) {
    int n = static_cast<int>(d_in.size());
    evals = d_in;
    std::vector<double> e(n, 0.0);
    for (int i = 0; i < n - 1; ++i) e[i] = e_in[i];
    // For ground state vector via inverse iteration after eigenvalue (much faster than O(n^3))
    auto pythag = [](double a, double b) {
        double absa = std::abs(a), absb = std::abs(b);
        if (absa > absb) return absa * std::sqrt(1.0 + (absb / absa) * (absb / absa));
        return (absb == 0.0) ? 0.0 : absb * std::sqrt(1.0 + (absa / absb) * (absa / absb));
    };
    for (int l = 0; l < n; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::abs(evals[m]) + std::abs(evals[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 120) throw std::runtime_error("tridiag_eigen failed");
                double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = evals[m] - evals[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i], b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { evals[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = evals[i + 1] - p;
                    r = (evals[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    evals[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                evals[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
    std::sort(evals.begin(), evals.end());
    if (ground_vec) {
        // One-shot shifted tridiagonal inverse iteration (Thomas algorithm)
        double lam = evals[0] - 1e-12;
        std::vector<double> u(n, 1.0 / std::sqrt(double(n))), y(n), c_p(n), d_p(n);
        for (int it = 0; it < 6; ++it) {
            double diag0 = d_in[0] - lam;
            if (std::abs(diag0) < 1e-15) diag0 = 1e-15;
            c_p[0] = e_in[0] / diag0;
            d_p[0] = u[0] / diag0;
            for (int i = 1; i < n; ++i) {
                double denom = (d_in[i] - lam) - e_in[i - 1] * c_p[i - 1];
                if (std::abs(denom) < 1e-15) denom = (denom >= 0 ? 1e-15 : -1e-15);
                c_p[i] = (i < n - 1 ? e_in[i] : 0.0) / denom;
                d_p[i] = (u[i] - e_in[i - 1] * d_p[i - 1]) / denom;
            }
            y[n - 1] = d_p[n - 1];
            for (int i = n - 2; i >= 0; --i) y[i] = d_p[i] - c_p[i] * y[i + 1];
            double nrm = 0.0;
            for (double v : y) nrm += v * v;
            nrm = std::sqrt(nrm);
            for (int i = 0; i < n; ++i) u[i] = y[i] / nrm;
        }
        for (int i = 0; i < n; ++i) ground_vec[i] = u[i];
    }
}

// ---------------- Potential models (Silvestre-Brac / Meng2021 / Coulomb) ----------------
struct PotentialModel {
    std::string name;
    double m_u, m_s, m_c, m_b;
    double p_conf;
    double kappa, kappa_p, lam, Lam, A, B;
    bool abelian_coulomb = false; // for Ps2 validation
};

PotentialModel model_AP1_Meng() {
    return {"AP1-Meng2021", 0.277, 0.593, 1.826, 5.195, 2.0 / 3.0,
            0.4222, 1.7925, 0.3798, 1.1313, 1.5296, 0.3263, false};
}

PotentialModel model_AL1_SB96() {
    return {"AL1-SB1996", 0.315, 0.577, 1.836, 5.227, 1.0,
            0.5069, 1.8609, 0.1653, 0.8321, 1.6553, 0.2204, false};
}

PotentialModel model_pure_coulomb(double alpha_s, double M_Q, double m_q) {
    return {"PureCoulomb", m_q, m_q, M_Q, M_Q, 1.0,
            alpha_s, 0.0, 0.0, 0.0, 1.0, 0.0, false};
}

struct MesonRes {
    double mass_GeV;
    double rms_fm;
    double E_bind_GeV;
};

MesonRes solve_meson(const PotentialModel& pm, double m1, double m2, double s1s2,
                     int N = 900, double rmax_GeVinv = 28.0) {
    double mu = m1 * m2 / (m1 + m2);
    double r0 = pm.A * std::pow(2.0 * mu, -pm.B);
    double h = rmax_GeVinv / (N + 1);
    std::vector<double> d(N), e(N - 1), evals, vec(N);
    double kin = 0.5 / (mu * h * h);
    for (int i = 0; i < N; ++i) {
        double r = (i + 1) * h;
        double vc = -pm.kappa / r + pm.lam * std::pow(r, pm.p_conf) - pm.Lam;
        double vhf = 0.0;
        if (pm.kappa_p != 0.0) {
            vhf = (8.0 * PI * pm.kappa_p / (3.0 * m1 * m2))
                  * std::exp(-(r * r) / (r0 * r0)) / (std::pow(PI, 1.5) * r0 * r0 * r0) * s1s2;
        }
        d[i] = 2.0 * kin + vc + vhf;
        if (i < N - 1) e[i] = -kin;
    }
    tridiag_eigen(d, e, evals, vec.data());
    double r2 = 0.0;
    for (int i = 0; i < N; ++i) {
        double r = (i + 1) * h;
        r2 += vec[i] * vec[i] * r * r;
    }
    return {m1 + m2 + evals[0], std::sqrt(r2) * HBARC_GEV_FM, evals[0]};
}

// ---------------- 3x3 matrix helpers ----------------
using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

inline double mat3_det(const Mat3& m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7])
         - m[1] * (m[3] * m[8] - m[5] * m[6])
         + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

inline Mat3 mat3_inv(const Mat3& m, double det) {
    double id = 1.0 / det;
    return {
        (m[4] * m[8] - m[5] * m[7]) * id, (m[2] * m[7] - m[1] * m[8]) * id, (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id, (m[0] * m[8] - m[2] * m[6]) * id, (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id, (m[1] * m[6] - m[0] * m[7]) * id, (m[0] * m[4] - m[1] * m[3]) * id
    };
}

inline Mat3 mat3_add(const Mat3& a, const Mat3& b) {
    Mat3 c;
    for (int i = 0; i < 9; ++i) c[i] = a[i] + b[i];
    return c;
}

inline Mat3 outer(const Vec3& v, double s) {
    Mat3 m;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m[3 * i + j] = s * v[i] * v[j];
    return m;
}

inline double quad(const Vec3& w, const Mat3& M) {
    double r = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r += w[i] * M[3 * i + j] * w[j];
    return r;
}

// Compute tr(diag(L) * A * Sinv * B) for symmetric A, B, Sinv
inline double kin_trace(const Vec3& L, const Mat3& A, const Mat3& Sinv, const Mat3& B) {
    // T = Sinv * B; result = sum_i L[i] * sum_k A[i,k] * T[k,i]
    double res = 0.0;
    for (int i = 0; i < 3; ++i) {
        double row = 0.0;
        for (int k = 0; k < 3; ++k) {
            double t_ki = 0.0;
            for (int j = 0; j < 3; ++j) t_ki += Sinv[3 * k + j] * B[3 * j + i];
            row += A[3 * i + k] * t_ki;
        }
        res += L[i] * row;
    }
    return res;
}

inline Mat3 perm_conj(const Mat3& A, double p0, double p1, double p2) {
    double p[3] = {p0, p1, p2};
    Mat3 R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[3 * i + j] = p[i] * A[3 * i + j] * p[j];
    return R;
}

// ---------------- Color-spin operators for Q1 Q2 qbar3 qbar4 ----------------
// Color basis: 0 = |(12)_3bar (34)_3>, 1 = |(12)_6 (34)_6bar>
// Pair indices: 0:(1,2), 1:(3,4), 2:(1,3), 3:(1,4), 4:(2,3), 5:(2,4)
struct CSBasis {
    int nc = 0; // number of color-spin channels
    std::vector<int> c_idx;   // 0=T(3bar,3), 1=M(6,6bar)
    std::vector<int> s_idx;   // index into spin basis
    std::vector<int> s12, s34;
    // F_ij[p][ca][cb], sig_ij[p][sa][sb]
    std::array<std::array<std::array<double, 2>, 2>, 6> Fij{};
    std::array<std::vector<double>, 6> Sij; // ns x ns
    int ns = 0;
    std::vector<int> p12_s, p34_s; // spin exchange signs
    int p12_c[2] = {-1, +1};
    int p34_c[2] = {-1, +1};
    bool abelian = false;
};

CSBasis build_cs_basis(int J, int color_mode, bool abelian = false) {
    // color_mode: 0 = full (T, M), 1 = T only, 2 = M only, 3 = 1_13 1_24 singlet-only
    CSBasis b;
    b.abelian = abelian;
    const double s2 = std::sqrt(2.0);
    // Exact F_i . F_j from SymPy verification:
    // F12 = F34 = diag(-2/3, +1/3)
    // F13 = F24 = [[-1/3, -sqrt(2)/2], [-sqrt(2)/2, -5/6]]
    // F14 = F23 = [[-1/3, +sqrt(2)/2], [+sqrt(2)/2, -5/6]]
    // Recall V_ij = -(3/4) (F_i . F_j) * v_ij  (since lam_i.lam_j = 4 F_i.F_j, -(3/16)*4 = -3/4).
    // Check qqbar singlet: F=-4/3 => -(3/4)*(-4/3) = +1.
    // Check QQ 3bar: F=-2/3 => -(3/4)*(-2/3) = +1/2.
    double F12[2][2] = {{-2.0 / 3.0, 0.0}, {0.0, 1.0 / 3.0}};
    double F13[2][2] = {{-1.0 / 3.0, -s2 / 2.0}, {-s2 / 2.0, -5.0 / 6.0}};
    double F14[2][2] = {{-1.0 / 3.0,  s2 / 2.0}, { s2 / 2.0, -5.0 / 6.0}};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            b.Fij[0][i][j] = F12[i][j];
            b.Fij[1][i][j] = F12[i][j];
            b.Fij[2][i][j] = F13[i][j];
            b.Fij[5][i][j] = F13[i][j];
            b.Fij[3][i][j] = F14[i][j];
            b.Fij[4][i][j] = F14[i][j];
        }
    if (abelian) {
        // Ps2: e+(1), e+(2), e-(3), e-(4); pref = -(3/4)*F_ij = -q_i*q_j so pref*(-1/r) = +q_i*q_j/r
        double q[6] = {1.0, 1.0, -1.0, -1.0, -1.0, -1.0};
        for (int p = 0; p < 6; ++p)
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    b.Fij[p][i][j] = (i == 0 && j == 0) ? (4.0 / 3.0) * q[p] : 0.0;
    }

    auto set_sig = [&](int p, const std::vector<double>& m) { b.Sij[p] = m; };
    if (J == 0) {
        b.ns = 2; // (0,0), (1,1)
        b.s12 = {0, 1}; b.s34 = {0, 1};
        b.p12_s = {-1, +1}; b.p34_s = {-1, +1};
        double s3 = std::sqrt(3.0);
        set_sig(0, {-3, 0,  0, 1}); // s12
        set_sig(1, {-3, 0,  0, 1}); // s34
        set_sig(2, {0, -s3, -s3, -2}); // s13
        set_sig(3, {0,  s3,  s3, -2}); // s14
        set_sig(4, {0,  s3,  s3, -2}); // s23
        set_sig(5, {0, -s3, -s3, -2}); // s24
    } else if (J == 1) {
        b.ns = 3; // (1,0), (0,1), (1,1)
        b.s12 = {1, 0, 1}; b.s34 = {0, 1, 1};
        b.p12_s = {+1, -1, +1}; b.p34_s = {-1, +1, +1};
        set_sig(0, {1, 0, 0,  0, -3, 0,  0, 0, 1}); // s12
        set_sig(1, {-3, 0, 0, 0, 1, 0,   0, 0, 1}); // s34
        set_sig(2, {0, 1,  s2,  1, 0, -s2,  s2, -s2, -1}); // s13
        set_sig(3, {0, -1, -s2, -1, 0, -s2, -s2, -s2, -1}); // s14
        set_sig(4, {0, -1,  s2, -1, 0,  s2,  s2,  s2, -1}); // s23
        set_sig(5, {0, 1, -s2,  1, 0,  s2, -s2,  s2, -1}); // s24
    } else if (J == 2) {
        b.ns = 1; // (1,1)
        b.s12 = {1}; b.s34 = {1};
        b.p12_s = {+1}; b.p34_s = {+1};
        for (int p = 0; p < 6; ++p) set_sig(p, {1.0});
    } else {
        throw std::runtime_error("Unsupported J");
    }

    int c_lo = (color_mode == 2) ? 1 : 0;
    int c_hi = (abelian || color_mode == 1) ? 0 : 1;
    // color_mode == 3 uses both (T,M) internally but projects basis onto |1_13 1_24>
    if (color_mode == 3) { c_lo = 0; c_hi = 1; }
    for (int c = c_lo; c <= c_hi; ++c) {
        for (int s = 0; s < b.ns; ++s) {
            b.c_idx.push_back(c);
            b.s_idx.push_back(s);
        }
    }
    b.nc = static_cast<int>(b.c_idx.size());
    return b;
}

// ---------------- Basis specification ----------------
struct ChannelSpec {
    std::string label;
    PotentialModel pm;
    double m1, m2, m3, m4;
    int J;
    bool id12;    // identical quarks (1,2)
    bool id34;    // identical/isodoublet antiquarks (3,4)
    int pf34;     // -1 for I=0 udbar, +1 for I=1 or ssbar
    int color_mode = 0; // 0=full, 1=T only, 2=M only, 3=singlet 1_13 1_24 molecular only
    double thr_GeV = 0.0;
    std::string thr_label;
};

struct BasisFn {
    Mat3 A;
    double norm_fac; // (det(2A))^{3/4}
    bool singlet_13_24 = false; // for color_mode == 3
    int s_channel = -1; // fixed spin channel (-1 = all channels)
};

// Build deterministic tempered correlated-Gaussian basis covering:
//  (a) compact diquark-antidiquark (12)-(34)
//  (b) meson-meson (13)-(24) including long-range tail
//  (c) correlated random SPD matrices spanning all 6 pair scales
std::vector<BasisFn> build_spatial_basis(double m1, double m2, double m3, double m4,
                                         int n_diq, int n_mm, int n_corr,
                                         uint64_t seed, double scale_fm = 1.0,
                                         bool abelian = false) {
    std::vector<BasisFn> out;
    double a1 = m2 / (m1 + m2), a2 = m1 / (m1 + m2);
    double b1 = m4 / (m3 + m4), b2 = m3 / (m3 + m4);
    double M13 = m1 + m3, M24 = m2 + m4;

    // Pair displacement vectors w_{ij} in Jacobi frame (12)-(34)
    std::array<Vec3, 6> w = {{
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {a1, -b1, 1.0},
        {a1,  b2, 1.0},
        {-a2, -b1, 1.0},
        {-a2,  b2, 1.0}
    }};
    // Vector R_{13,24} = (m1 r1 + m3 r3)/M13 - (m2 r2 + m4 r4)/M24
    // Check in terms of x1=r1-r2, x2=r3-r4, x3=R12-R34:
    // r1 = R_cm + ... Actually direct algebra:
    // R13,24 = (m1/M13)(r1 - r12_cm) + ... easier: r13_cm = R12 + a1*x1 ...
    // Let's write r1, r2, r3, r4 in terms of (x1, x2, x3) with R_cm = 0:
    // r1 = c3*x3 + a1*x1, r2 = c3*x3 - a2*x1, r3 = -c1*x3 + b1*x2, r4 = -c1*x3 - b2*x2
    // where c3 = (m3+m4)/Mtot, c1 = (m1+m2)/Mtot.
    double Mtot = m1 + m2 + m3 + m4;
    double c3 = (m3 + m4) / Mtot, c1 = (m1 + m2) / Mtot;
    Vec3 R13_24 = {
        (m1 * a1 / M13) + (m2 * a2 / M24),
        (m3 * b1 / M13) + (m4 * b2 / M24),
        (m1 * c3 - m3 * c1) / M13 - (m2 * c3 - m4 * c1) / M24
    };

    auto push_mat = [&](const Mat3& A, bool mm_flag = false) {
        double d = mat3_det(A);
        if (d <= 1e-30) return;
        BasisFn bf;
        bf.A = A;
        bf.norm_fac = std::pow(mat3_det(Mat3{2*A[0],2*A[1],2*A[2],2*A[3],2*A[4],2*A[5],2*A[6],2*A[7],2*A[8]}), 0.75);
        bf.singlet_13_24 = mm_flag;
        out.push_back(bf);
    };

    auto to_alpha = [&](double width) {
        // For physical QCD, width is in fm -> convert to GeV^-1; for abelian Ps2, width is in a.u.
        double L = abelian ? width : (width / HBARC_GEV_FM);
        return 1.0 / (L * L);
    };

    std::mt19937_64 rng(seed);
    auto logu = [&](double lo, double hi) {
        std::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
        return std::exp(u(rng));
    };

    // (a) Diquark-antidiquark structured geometric grid + random log-uniform
    double heavy_sc = (m1 > 1.5 * m3 && abelian) ? (m3 / m1) : 1.0;
    double w12_lo = abelian ? 0.35 * heavy_sc * scale_fm : 0.14 * scale_fm;
    double w12_hi = abelian ? 7.0 * scale_fm : 2.2 * scale_fm;
    double w34_lo = abelian ? 0.4 * scale_fm : 0.25 * scale_fm;
    double w34_hi = abelian ? 7.0 * scale_fm : 3.2 * scale_fm;
    double wR_lo  = abelian ? 0.4 * scale_fm : 0.20 * scale_fm;
    double wR_hi  = abelian ? 8.0 * scale_fm : 4.2 * scale_fm;
    for (int i = 0; i < n_diq; ++i) {
        double b12 = logu(w12_lo, w12_hi);
        double b34 = logu(w34_lo, w34_hi);
        double bR  = logu(wR_lo, wR_hi);
        Mat3 A = mat3_add(mat3_add(outer(w[0], to_alpha(b12)), outer(w[1], to_alpha(b34))),
                          outer(Vec3{0.0, 0.0, 1.0}, to_alpha(bR)));
        push_mat(A, false);
    }

    // (b) Meson-meson (13)-(24) basis (captures asymptotic thresholds & molecules!)
    double bm_lo = abelian ? 0.4 * scale_fm : 0.18 * scale_fm;
    double bm_hi = abelian ? 6.0 * scale_fm : 2.2 * scale_fm;
    double bmm_lo = abelian ? 0.5 * scale_fm : 0.25 * scale_fm;
    double bmm_hi = abelian ? 14.0 * scale_fm : 6.5 * scale_fm;
    for (int i = 0; i < n_mm; ++i) {
        double b13 = logu(bm_lo, bm_hi);
        double b24 = logu(bm_lo, bm_hi);
        double bMM = logu(bmm_lo, bmm_hi);
        Mat3 A = mat3_add(mat3_add(outer(w[2], to_alpha(b13)), outer(w[5], to_alpha(b24))),
                          outer(R13_24, to_alpha(bMM)));
        push_mat(A, true);
    }

    // (c) Fully correlated 6-pair Gaussians (captures all rearrangements simultaneously!)
    double cp_lo = abelian ? 0.5 * scale_fm : 0.18 * scale_fm;
    double cp_hi = abelian ? 10.0 * scale_fm : 4.2 * scale_fm;
    for (int i = 0; i < n_corr; ++i) {
        Mat3 A = {};
        for (int p = 0; p < 6; ++p) {
            double bp = logu(cp_lo, cp_hi);
            double wt = (p == 0 || p == 2 || p == 5) ? 0.5 : 0.35;
            A = mat3_add(A, outer(w[p], wt * to_alpha(bp)));
        }
        push_mat(A, false);
    }
    return out;
}

struct TetraResult {
    double E_GeV;
    double E_excited_GeV;
    double bind_MeV;
    double bind_excited_MeV;
    double thr_GeV;
    int basis_dim;
    int retained_dim;
    double sym_err;
    double P_3bar3;
    double P_66bar;
    double P_11_1324;
    double P_88_1324;
    double rms_12_fm, rms_34_fm, rms_13_fm, rms_14_fm, rms_R_fm;
    double min_overlap_eig;
};

TetraResult solve_tetraquark(const ChannelSpec& spec, const std::vector<BasisFn>& spat_in,
                             double eps_ov = 1e-9, bool compute_observables = true) {
    const auto& pm = spec.pm;
    CSBasis cs = build_cs_basis(spec.J, spec.color_mode, pm.abelian_coulomb);
    int ns = cs.ns;

    double m1 = spec.m1, m2 = spec.m2, m3 = spec.m3, m4 = spec.m4;
    double a1 = m2 / (m1 + m2), a2 = m1 / (m1 + m2);
    double b1 = m4 / (m3 + m4), b2 = m3 / (m3 + m4);
    std::array<Vec3, 6> w = {{
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {a1, -b1, 1.0},
        {a1,  b2, 1.0},
        {-a2, -b1, 1.0},
        {-a2,  b2, 1.0}
    }};
    Vec3 Lkin = {1.0 / m1 + 1.0 / m2, 1.0 / m3 + 1.0 / m4, 1.0 / (m1 + m2) + 1.0 / (m3 + m4)};

    // Precompute pair masses and hyperfine smearing radii r0_ij
    std::array<std::pair<int, int>, 6> pairs = {{{0,1},{2,3},{0,2},{0,3},{1,2},{1,3}}};
    double ms[4] = {m1, m2, m3, m4};
    std::array<double, 6> r02{}, hf_pref{};
    for (int p = 0; p < 6; ++p) {
        double ma = ms[pairs[p].first], mb = ms[pairs[p].second];
        double mu_ab = ma * mb / (ma + mb);
        double r0 = pm.A * std::pow(2.0 * mu_ab, -pm.B);
        r02[p] = r0 * r0;
        hf_pref[p] = (pm.kappa_p != 0.0) ? (2.0 * PI * pm.kappa_p / (3.0 * ma * mb)) : 0.0;
    }

    // Build permutation group G_id: {p12, p34, eps}
    struct Perm { double sx1, sx2, sx3; bool do12, do34; double eps; };
    std::vector<Perm> G;
    G.push_back({1, 1, 1, false, false, 1.0});
    if (spec.id12) G.push_back({-1, 1, 1, true, false, -1.0});
    if (spec.id34) G.push_back({1, -1, 1, false, true, -1.0 * spec.pf34});
    if (spec.id12 && spec.id34) G.push_back({-1, -1, 1, true, true, 1.0 * spec.pf34});
    double invG = 1.0 / double(G.size());

    // Build channel-basis states (for color_mode==3, only singlet |1_13 1_24> x spin)
    struct State {
        int spat_idx;
        double cw[2]; // weights on (T, M)
        int s_idx;
    };
    std::vector<State> states;
    const double c1T = 1.0 / std::sqrt(3.0), c1M = std::sqrt(2.0 / 3.0);
    for (size_t k = 0; k < spat_in.size(); ++k) {
        if (spec.color_mode == 3) {
            for (int s = 0; s < ns; ++s) states.push_back({int(k), {c1T, c1M}, s});
        } else if (pm.abelian_coulomb) {
            for (int s = 0; s < ns; ++s) states.push_back({int(k), {1.0, 0.0}, s});
        } else if (spec.color_mode == 1) {
            for (int s = 0; s < ns; ++s) states.push_back({int(k), {1.0, 0.0}, s});
        } else if (spec.color_mode == 2) {
            for (int s = 0; s < ns; ++s) states.push_back({int(k), {0.0, 1.0}, s});
        } else {
            for (int c = 0; c < 2; ++c)
                for (int s = 0; s < ns; ++s)
                    states.push_back({int(k), {c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0}, s});
        }
    }

    // Group states by spatial index so each spatial pair (ka, kb) & permutation g computes geometry ONCE!
    // Pre-build raw basis matrices grouped by spat_idx
    int n_spat = static_cast<int>(spat_in.size());
    std::vector<std::vector<int>> st_of_spat(n_spat);
    for (int i = 0; i < int(states.size()); ++i) st_of_spat[states[i].spat_idx].push_back(i);

    int dim = static_cast<int>(states.size());
    std::vector<double> Smat(dim * dim, 0.0), Hmat(dim * dim, 0.0);
    double gam_p = std::tgamma((pm.p_conf + 3.0) / 2.0);
    double c_pow_pref = (2.0 / std::sqrt(PI)) * gam_p;
    double const_pow = std::pow(2.0, 0.5 * pm.p_conf);

    // Helper: fill upper triangle over (ka, kb)
    for (int ka = 0; ka < n_spat; ++ka) {
        const auto& Aa = spat_in[ka].A;
        double na = spat_in[ka].norm_fac;
        for (int kb = ka; kb < n_spat; ++kb) {
            const auto& Ab0 = spat_in[kb].A;
            double nb = spat_in[kb].norm_fac;
            double norm_ab = na * nb * invG;
            // Accumulate per-pair spatial integrals weighted by permutation
            // Actually color-spin matrix elements depend on g!
            for (const auto& g : G) {
                Mat3 Ab = (g.do12 || g.do34) ? perm_conj(Ab0, g.sx1, g.sx2, g.sx3) : Ab0;
                Mat3 Sab = mat3_add(Aa, Ab);
                double detS = mat3_det(Sab);
                if (detS <= 1e-30) continue;
                Mat3 Sinv = mat3_inv(Sab, detS);
                double ov_s = norm_ab * std::pow(detS, -1.5);
                if (ov_s < 1e-24) continue;
                double kin_s = 1.5 * kin_trace(Lkin, Aa, Sinv, Ab) * ov_s;

                double vc_s[6], vhf_s[6];
                for (int p = 0; p < 6; ++p) {
                    double sig2 = quad(w[p], Sinv);
                    if (sig2 <= 1e-30) { vc_s[p] = 0.0; vhf_s[p] = 0.0; continue; }
                    double inv_r = std::sqrt(2.0 / (PI * sig2));
                    double rp = (pm.lam != 0.0) ? (c_pow_pref * const_pow * std::pow(sig2, 0.5 * pm.p_conf)) : 0.0;
                    vc_s[p] = (-pm.kappa * inv_r + pm.lam * rp - pm.Lam) * ov_s;
                    if (hf_pref[p] != 0.0) {
                        double denom = PI * (r02[p] + 2.0 * sig2);
                        vhf_s[p] = hf_pref[p] * std::pow(denom, -1.5) * ov_s;
                    } else {
                        vhf_s[p] = 0.0;
                    }
                }

                // Loop over channel states sharing (ka, kb)
                for (int ia : st_of_spat[ka]) {
                    const auto& sta = states[ia];
                    for (int ib : st_of_spat[kb]) {
                        if (kb == ka && ib < ia) continue;
                        const auto& stb = states[ib];
                        // Compute P_g acting on stb color and spin
                        double cwb[2] = {stb.cw[0], stb.cw[1]};
                        double s_sgn = 1.0;
                        if (g.do12) { if (!pm.abelian_coulomb) cwb[0] *= -1.0; s_sgn *= cs.p12_s[stb.s_idx]; }
                        if (g.do34) { if (!pm.abelian_coulomb) cwb[0] *= -1.0; s_sgn *= cs.p34_s[stb.s_idx]; }
                        double cs_ov = (sta.cw[0] * cwb[0] + sta.cw[1] * cwb[1]) * (sta.s_idx == stb.s_idx ? s_sgn : 0.0);
                        double sg_eps = g.eps * s_sgn;

                        double s_add = g.eps * cs_ov * ov_s;
                        double h_add = g.eps * cs_ov * kin_s;
                        for (int p = 0; p < 6; ++p) {
                            double cf = 0.0;
                            for (int ca = 0; ca < 2; ++ca)
                                for (int cb = 0; cb < 2; ++cb)
                                    cf += sta.cw[ca] * cs.Fij[p][ca][cb] * cwb[cb];
                            double pref = -0.75 * cf * sg_eps;
                            if (sta.s_idx == stb.s_idx) h_add += pref * vc_s[p];
                            if (vhf_s[p] != 0.0) {
                                double sf = cs.Sij[p][sta.s_idx * ns + stb.s_idx];
                                h_add += pref * sf * vhf_s[p];
                            }
                        }
                        Smat[ia * dim + ib] += s_add;
                        Hmat[ia * dim + ib] += h_add;
                    }
                }
            }
        }
    }

    // Symmetrize & filter out zero-norm Pauli-forbidden states (e.g. odd-channel symmetric diquark)
    std::vector<int> alive;
    for (int i = 0; i < dim; ++i) {
        if (Smat[i * dim + i] > 1e-12) alive.push_back(i);
    }
    int da = static_cast<int>(alive.size());
    if (da == 0) throw std::runtime_error("No Pauli-allowed basis states in " + spec.label);

    std::vector<double> Sa(da * da, 0.0), Ha(da * da, 0.0);
    for (int i = 0; i < da; ++i) {
        int ii = alive[i];
        double d_i = 1.0 / std::sqrt(Smat[ii * dim + ii]);
        for (int j = i; j < da; ++j) {
            int jj = alive[j];
            double d_j = 1.0 / std::sqrt(Smat[jj * dim + jj]);
            double sv = Smat[ii * dim + jj] * d_i * d_j;
            double hv = Hmat[ii * dim + jj] * d_i * d_j;
            Sa[i * da + j] = Sa[j * da + i] = sv;
            Ha[i * da + j] = Ha[j * da + i] = hv;
        }
    }

    // Canonical orthogonalization of Sa
    std::vector<double> sevals, svecs;
    sym_eigen(da, Sa, sevals, svecs, true);
    double max_sev = sevals.back();
    std::vector<int> keep;
    for (int k = 0; k < da; ++k) {
        if (sevals[k] > eps_ov * max_sev) keep.push_back(k);
    }
    int dk = static_cast<int>(keep.size());
    // X = U_keep * diag(1/sqrt(s_keep)) (da x dk)
    std::vector<double> X(da * dk);
    for (int j = 0; j < dk; ++j) {
        double invs = 1.0 / std::sqrt(sevals[keep[j]]);
        int col = keep[j];
        for (int i = 0; i < da; ++i) X[i * dk + j] = svecs[i * da + col] * invs;
    }

    // H_orth = X^T * Ha * X
    std::vector<double> HX(da * dk, 0.0);
    for (int i = 0; i < da; ++i)
        for (int j = 0; j < dk; ++j) {
            double acc = 0.0;
            for (int k = 0; k < da; ++k) acc += Ha[i * da + k] * X[k * dk + j];
            HX[i * dk + j] = acc;
        }
    std::vector<double> Horth(dk * dk, 0.0);
    double max_asym = 0.0;
    for (int i = 0; i < dk; ++i)
        for (int j = i; j < dk; ++j) {
            double acc = 0.0;
            for (int k = 0; k < da; ++k) acc += X[k * dk + i] * HX[k * dk + j];
            Horth[i * dk + j] = Horth[j * dk + i] = acc;
        }
    for (int i = 0; i < da; ++i)
        for (int j = i + 1; j < da; ++j)
            max_asym = std::max(max_asym, std::abs(Ha[i * da + j] - Ha[j * da + i]));

    std::vector<double> hevals, hvecs;
    sym_eigen(dk, Horth, hevals, hvecs, compute_observables);

    TetraResult res{};
    double mass_sum = pm.abelian_coulomb ? 0.0 : (m1 + m2 + m3 + m4);
    res.E_GeV = mass_sum + hevals[0];
    res.E_excited_GeV = (dk > 1) ? (mass_sum + hevals[1]) : res.E_GeV;
    res.thr_GeV = spec.thr_GeV;
    res.bind_MeV = pm.abelian_coulomb ? (hevals[0] - spec.thr_GeV) : (res.E_GeV - spec.thr_GeV) * 1000.0;
    res.bind_excited_MeV = pm.abelian_coulomb ? ((dk > 1 ? hevals[1] : hevals[0]) - spec.thr_GeV)
                                              : (res.E_excited_GeV - spec.thr_GeV) * 1000.0;
    res.basis_dim = da;
    res.retained_dim = dk;
    res.sym_err = max_asym;
    res.min_overlap_eig = sevals[keep.front()];

    if (compute_observables) {
        // Reconstruct coefficient vector c in normalized alive basis: c = X * hvecs[:, 0]
        std::vector<double> c_norm(da, 0.0), c_raw(dim, 0.0);
        for (int i = 0; i < da; ++i) {
            double acc = 0.0;
            for (int j = 0; j < dk; ++j) acc += X[i * dk + j] * hvecs[j * dk + 0];
            c_norm[i] = acc;
            int ii = alive[i];
            c_raw[ii] = acc / std::sqrt(Smat[ii * dim + ii]);
        }

        // Compute expectation values of r_{ij}^2, P_T, P_M, P_{11}(13,24), P_{88}(13,24)
        // Use exact double sum over (ga, gb) in G x G because P_{11}(13,24) and r_{13}^2 do NOT commute with P12, P34!
        double r2[6] = {}, r2_R = 0.0, pt = 0.0, pm_prob = 0.0, p11 = 0.0, p88 = 0.0, norm_chk = 0.0;
        const double u1T = 1.0 / std::sqrt(3.0), u1M = std::sqrt(2.0 / 3.0);
        const double u8T = -std::sqrt(2.0 / 3.0), u8M = 1.0 / std::sqrt(3.0);
        double invG2 = invG * invG;
        for (int ka = 0; ka < n_spat; ++ka) {
            const auto& Aa0 = spat_in[ka].A;
            double na = spat_in[ka].norm_fac;
            for (int kb = ka; kb < n_spat; ++kb) {
                const auto& Ab0 = spat_in[kb].A;
                double nb = spat_in[kb].norm_fac;
                double mult = (ka == kb) ? 1.0 : 2.0;
                double norm_ab = na * nb * invG2 * mult;
                for (const auto& ga : G) {
                    Mat3 Aa = (ga.do12 || ga.do34) ? perm_conj(Aa0, ga.sx1, ga.sx2, ga.sx3) : Aa0;
                    for (const auto& gb : G) {
                        Mat3 Ab = (gb.do12 || gb.do34) ? perm_conj(Ab0, gb.sx1, gb.sx2, gb.sx3) : Ab0;
                        Mat3 Sab = mat3_add(Aa, Ab);
                        double detS = mat3_det(Sab);
                        if (detS <= 1e-30) continue;
                        Mat3 Sinv = mat3_inv(Sab, detS);
                        double ov_s = norm_ab * std::pow(detS, -1.5);
                        if (ov_s < 1e-24) continue;
                        double r2loc[6];
                        for (int p = 0; p < 6; ++p) r2loc[p] = 3.0 * quad(w[p], Sinv);
                        double r2Rloc = 3.0 * Sinv[8];
                        for (int ia : st_of_spat[ka]) {
                            double ca = c_raw[ia];
                            if (std::abs(ca) < 1e-18) continue;
                            const auto& sta = states[ia];
                            double cwa[2] = {sta.cw[0], sta.cw[1]};
                            double sa_sgn = 1.0;
                            if (ga.do12) { if (!pm.abelian_coulomb) cwa[0] *= -1.0; sa_sgn *= cs.p12_s[sta.s_idx]; }
                            if (ga.do34) { if (!pm.abelian_coulomb) cwa[0] *= -1.0; sa_sgn *= cs.p34_s[sta.s_idx]; }
                            for (int ib : st_of_spat[kb]) {
                                double cb = c_raw[ib];
                                if (std::abs(cb) < 1e-18) continue;
                                const auto& stb = states[ib];
                                if (sta.s_idx != stb.s_idx) continue;
                                double cwb[2] = {stb.cw[0], stb.cw[1]};
                                double sb_sgn = 1.0;
                                if (gb.do12) { if (!pm.abelian_coulomb) cwb[0] *= -1.0; sb_sgn *= cs.p12_s[stb.s_idx]; }
                                if (gb.do34) { if (!pm.abelian_coulomb) cwb[0] *= -1.0; sb_sgn *= cs.p34_s[stb.s_idx]; }
                                double wt = ca * cb * ga.eps * sa_sgn * gb.eps * sb_sgn * ov_s;
                                double c_ov = cwa[0] * cwb[0] + cwa[1] * cwb[1];
                                norm_chk += wt * c_ov;
                                pt += wt * (cwa[0] * cwb[0]);
                                pm_prob += wt * (cwa[1] * cwb[1]);
                                double a11 = u1T * cwa[0] + u1M * cwa[1];
                                double b11 = u1T * cwb[0] + u1M * cwb[1];
                                double a88 = u8T * cwa[0] + u8M * cwa[1];
                                double b88 = u8T * cwb[0] + u8M * cwb[1];
                                p11 += wt * a11 * b11;
                                p88 += wt * a88 * b88;
                                for (int p = 0; p < 6; ++p) r2[p] += wt * c_ov * r2loc[p];
                                r2_R += wt * c_ov * r2Rloc;
                            }
                        }
                    }
                }
            }
        }
        double conv = pm.abelian_coulomb ? 1.0 : HBARC_GEV_FM;
        res.P_3bar3 = pt / norm_chk;
        res.P_66bar = pm_prob / norm_chk;
        res.P_11_1324 = p11 / norm_chk;
        res.P_88_1324 = p88 / norm_chk;
        res.rms_12_fm = std::sqrt(std::max(0.0, r2[0] / norm_chk)) * conv;
        res.rms_34_fm = std::sqrt(std::max(0.0, r2[1] / norm_chk)) * conv;
        res.rms_13_fm = std::sqrt(std::max(0.0, r2[2] / norm_chk)) * conv;
        res.rms_14_fm = std::sqrt(std::max(0.0, r2[3] / norm_chk)) * conv;
        res.rms_R_fm  = std::sqrt(std::max(0.0, r2_R / norm_chk)) * conv;
    }
    return res;
}

// ---------------- 2x2 Coupled-Channel BO Schrodinger & s-wave Scattering ----------------
// Bicudo-Scheunert-Wagner (PRD 95, 034502 (2017), arXiv:1612.02758v1):
//   Eq. (14): H0 = diag(m_B + m_{B*}, 2 m_{B*}) + p^2 / m_b * I_2   (mu = m_b / 2)
//             Hint = 0.5 * [[V5 + Vj, Vj - V5], [Vj - V5, V5 + Vj]]
//   Note: Eq. (17) in the paper omits the factor of 1/2 (using Eq. (14b) gives
//   eigenvalues V5, Vj in the degenerate limit m_B = m_{B*}).
//   Sign convention reconciled with Fig. 2 & Sec. II.A of arXiv:1612.02758v1:
//     For I = 0, V5(r) = -(alpha_5/r) exp(-(r/d_5)^2) < 0 (attractive, green curve)
//                Vj(r) = +(alpha_j/r) exp(-(r/d_j)^2) > 0 (repulsive, blue curve).
//   (Eq. (11) writes a minus sign for both while Sec. IV.C lists alpha_j = +0.10 +- 0.07.)
struct BOResult {
    int n_coupled_bound;
    std::vector<double> coupled_bound_MeV;
    int n_V5_bound;
    std::vector<double> V5_bound_MeV;
    double dE_coupled_MeV;
    double dE_V5_only_MeV;
    double P_BBstar;
    double P_BstarBstar;
    double rms_bb_fm;
    double a0_fm;
    double r0_fm;
    double a0_V5_fm;
    double r0_V5_fm;
    double qcotd_nonlin_fm_inv;
    double E_second_bound_MeV; // 2nd bound level of the COUPLED 2x2 system (0 if none)
    double E_V5_second_bound_MeV; // 2nd bound level of V5-only (0 if none)
    double virtual_pole_MeV;   // ERE estimate (0 if none or unphysical)
    double virtual_pole_kappa_invfm;
    std::vector<double> exact_virtual_poles_MeV;       // Sheet-II: BB* growing, B*B* decaying
    std::vector<double> exact_virtual_kappas_invfm;
    double exact_virtual_rend_shift_MeV;
    double r_end_fm;
    int vj_sign;
};

double v_screened_signed(double r_fm, double alpha, double d_fm, double sign) {
    // Returns energy in GeV; sign = -1 attractive (V5), +1 repulsive (Vj for I=0)
    return sign * (alpha * HBARC_GEV_FM / r_fm) * std::exp(-(r_fm * r_fm) / (d_fm * d_fm));
}

BOResult solve_bo_2x2(double alpha5, double d5_fm, double alphaj, double dj_fm,
                      double m_b_GeV, double mB_GeV, double mBstar_GeV,
                      int vj_sign = +1, int N = 700, double rmax_fm = 16.0) {
    rmax_fm = std::max(rmax_fm, 14.0 * std::max(d5_fm, dj_fm));
    double h = rmax_fm / (N + 1);
    double mu_GeV = 0.5 * m_b_GeV;
    double kin_GeV = (HBARC_GEV_FM * HBARC_GEV_FM) / (2.0 * mu_GeV * h * h);
    double split_GeV = mBstar_GeV - mB_GeV;

    // Single-channel V5 only (exact tridiagonal)
    std::vector<double> d1(N), e1(N - 1), ev1, vec1(N);
    for (int i = 0; i < N; ++i) {
        double r = (i + 1) * h;
        d1[i] = 2.0 * kin_GeV + v_screened_signed(r, alpha5, d5_fm, -1.0);
        if (i < N - 1) e1[i] = -kin_GeV;
    }
    tridiag_eigen(d1, e1, ev1, vec1.data());
    std::vector<double> v5_bounds;
    for (double ev : ev1) {
        if (ev < 0.0) v5_bounds.push_back(ev * 1000.0);
        else break;
    }
    double dE_V5 = ev1[0] * 1000.0;
    double dE_V5_2nd = (v5_bounds.size() >= 2) ? v5_bounds[1] : 0.0;

    // Coupled 2x2: u''(r) = M(r) u(r), where M = (2*mu / hbarc^2) * (diag(0, split) + Hint - E)
    double fac = 2.0 * mu_GeV / (HBARC_GEV_FM * HBARC_GEV_FM); // GeV^-1 fm^-2
    auto build_M = [&](double r, double E_GeV, double M[4]) {
        double v5 = v_screened_signed(r, alpha5, d5_fm, -1.0);
        double vj = v_screened_signed(r, alphaj, dj_fm, double(vj_sign));
        double vd = 0.5 * (v5 + vj), vo = 0.5 * (vj - v5);
        M[0] = fac * (vd - E_GeV);
        M[1] = fac * vo;
        M[2] = fac * vo;
        M[3] = fac * (split_GeV + vd - E_GeV);
    };

    auto rk4_step_sys = [&](double r, double E_GeV, double y[4], double hstep) {
        double M[4], k1[4], k2[4], k3[4], k4[4], yt[4];
        build_M(r, E_GeV, M);
        k1[0] = y[2]; k1[1] = y[3];
        k1[2] = M[0]*y[0] + M[1]*y[1]; k1[3] = M[2]*y[0] + M[3]*y[1];
        for (int i = 0; i < 4; ++i) yt[i] = y[i] + 0.5 * hstep * k1[i];
        build_M(r + 0.5 * hstep, E_GeV, M);
        k2[0] = yt[2]; k2[1] = yt[3];
        k2[2] = M[0]*yt[0] + M[1]*yt[1]; k2[3] = M[2]*yt[0] + M[3]*yt[1];
        for (int i = 0; i < 4; ++i) yt[i] = y[i] + 0.5 * hstep * k2[i];
        k3[0] = yt[2]; k3[1] = yt[3];
        k3[2] = M[0]*yt[0] + M[1]*yt[1]; k3[3] = M[2]*yt[0] + M[3]*yt[1];
        for (int i = 0; i < 4; ++i) yt[i] = y[i] + hstep * k3[i];
        build_M(r + hstep, E_GeV, M);
        k4[0] = yt[2]; k4[1] = yt[3];
        k4[2] = M[0]*yt[0] + M[1]*yt[1]; k4[3] = M[2]*yt[0] + M[3]*yt[1];
        for (int i = 0; i < 4; ++i) y[i] += (hstep / 6.0) * (k1[i] + 2*k2[i] + 2*k3[i] + k4[i]);
    };

    // Positive-diagonal Gram-Schmidt on two 4-vectors (preserves span and determinant sign)
    auto gs_orthonorm = [](double a[4], double b[4]) {
        double na = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]);
        if (na > 0.0) for (int k = 0; k < 4; ++k) a[k] /= na;
        double dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
        for (int k = 0; k < 4; ++k) b[k] -= dot * a[k];
        double nb = std::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2] + b[3]*b[3]);
        if (nb > 0.0) for (int k = 0; k < 4; ++k) b[k] /= nb;
    };

    // Inward-outward 4x4 Wronskian matching with adaptive r_m (accurate for all mQ, including mQ = 20 GeV)
    auto shoot_w = [&](double E_GeV, bool get_wf = false,
                       double* p_bb = nullptr, double* p_bs = nullptr, double* rms_bb = nullptr) -> double {
        double kap1 = std::sqrt(std::max(1e-12, fac * (-E_GeV)));
        double kap2 = std::sqrt(std::max(1e-12, fac * (split_GeV - E_GeV)));
        double r_min = 1e-4;
        double r_max = std::max(8.0, 9.0 * std::max(d5_fm, dj_fm));
        double r_m = std::clamp(1.2 / std::max(0.4, kap1), 0.12, 2.0);
        int n_out = 400;
        int n_in = 1000;
        double dr_out = (r_m - r_min) / n_out;
        double dr_in = (r_max - r_m) / n_in;

        double outA[4] = {r_min, 0.0, 1.0, 0.0};
        double outB[4] = {0.0, r_min, 0.0, 1.0};
        std::vector<std::array<double, 4>> oA, oB;
        if (get_wf) {
            oA.reserve(n_out + 1); oB.reserve(n_out + 1);
            oA.push_back({outA[0],outA[1],outA[2],outA[3]});
            oB.push_back({outB[0],outB[1],outB[2],outB[3]});
        }
        for (int i = 0; i < n_out; ++i) {
            double r = r_min + i * dr_out;
            rk4_step_sys(r, E_GeV, outA, dr_out);
            rk4_step_sys(r, E_GeV, outB, dr_out);
            if (!get_wf && (i + 1) % 20 == 0) gs_orthonorm(outA, outB);
            if (get_wf) {
                oA.push_back({outA[0],outA[1],outA[2],outA[3]});
                oB.push_back({outB[0],outB[1],outB[2],outB[3]});
            }
        }
        double inC[4] = {1.0, 0.0, -kap1, 0.0};
        double inD[4] = {0.0, 1.0, 0.0, -kap2};
        std::vector<std::array<double, 4>> iC, iD;
        if (get_wf) {
            iC.resize(n_in + 1); iD.resize(n_in + 1);
            iC[n_in] = {inC[0],inC[1],inC[2],inC[3]};
            iD[n_in] = {inD[0],inD[1],inD[2],inD[3]};
        }
        for (int i = n_in - 1; i >= 0; --i) {
            double r = r_m + (i + 1) * dr_in;
            rk4_step_sys(r, E_GeV, inC, -dr_in);
            rk4_step_sys(r, E_GeV, inD, -dr_in);
            if (!get_wf && i % 20 == 0) {
                gs_orthonorm(inC, inD);
            } else if (get_wf) {
                double sC = std::max({std::abs(inC[0]), std::abs(inC[1]), std::abs(inC[2]), std::abs(inC[3])});
                double sD = std::max({std::abs(inD[0]), std::abs(inD[1]), std::abs(inD[2]), std::abs(inD[3])});
                if (sC > 1e6) {
                    for (int k = 0; k < 4; ++k) inC[k] /= sC;
                    for (int t = i + 1; t <= n_in; ++t) for (int k = 0; k < 4; ++k) iC[t][k] /= sC;
                }
                if (sD > 1e6) {
                    for (int k = 0; k < 4; ++k) inD[k] /= sD;
                    for (int t = i + 1; t <= n_in; ++t) for (int k = 0; k < 4; ++k) iD[t][k] /= sD;
                }
                iC[i] = {inC[0],inC[1],inC[2],inC[3]};
                iD[i] = {inD[0],inD[1],inD[2],inD[3]};
            }
        }
        double W[4][4];
        for (int r = 0; r < 4; ++r) {
            W[r][0] = outA[r]; W[r][1] = outB[r];
            W[r][2] = -inC[r]; W[r][3] = -inD[r];
        }
        double colscale[4];
        for (int c = 0; c < 4; ++c) {
            double mx = 0.0;
            for (int r = 0; r < 4; ++r) mx = std::max(mx, std::abs(W[r][c]));
            colscale[c] = (mx > 0 ? mx : 1.0);
            for (int r = 0; r < 4; ++r) W[r][c] /= colscale[c];
        }
        double det = 1.0;
        double Wc[4][4];
        for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) Wc[r][c] = W[r][c];
        for (int i = 0; i < 4; ++i) {
            int piv = i;
            for (int r = i + 1; r < 4; ++r) if (std::abs(Wc[r][i]) > std::abs(Wc[piv][i])) piv = r;
            if (piv != i) { for (int c = 0; c < 4; ++c) std::swap(Wc[i][c], Wc[piv][c]); det = -det; }
            det *= Wc[i][i];
            if (std::abs(Wc[i][i]) < 1e-18) return 0.0;
            for (int r = i + 1; r < 4; ++r) {
                double f = Wc[r][i] / Wc[i][i];
                for (int c = i; c < 4; ++c) Wc[r][c] -= f * Wc[i][c];
            }
        }
        if (get_wf) {
            // Find null vector via SVD-free pivot selection (drop the row with largest residual pivot)
            double best_det = -1.0;
            int drop_col = 0;
            double xbest[4] = {1.0, 0.0, 0.0, 0.0};
            for (int dc = 0; dc < 4; ++dc) {
                // Fix coeff[dc] = 1, solve first 3 independent equations by checking all 4 dropped rows
                for (int dr = 0; dr < 4; ++dr) {
                    double A3[3][3], b3[3];
                    int rr = 0;
                    for (int r = 0; r < 4; ++r) {
                        if (r == dr) continue;
                        int cc = 0;
                        for (int c = 0; c < 4; ++c) {
                            if (c == dc) continue;
                            A3[rr][cc++] = W[r][c];
                        }
                        b3[rr] = -W[r][dc];
                        ++rr;
                    }
                    double pivprod = 1.0;
                    bool ok = true;
                    for (int i = 0; i < 3; ++i) {
                        int piv = i;
                        for (int r = i + 1; r < 3; ++r) if (std::abs(A3[r][i]) > std::abs(A3[piv][i])) piv = r;
                        pivprod *= std::abs(A3[piv][i]);
                        if (std::abs(A3[piv][i]) < 1e-14) { ok = false; break; }
                        if (piv != i) { for (int c = 0; c < 3; ++c) std::swap(A3[i][c], A3[piv][c]); std::swap(b3[i], b3[piv]); }
                        for (int r = i + 1; r < 3; ++r) {
                            double f = A3[r][i] / A3[i][i];
                            for (int c = i; c < 3; ++c) A3[r][c] -= f * A3[i][c];
                            b3[r] -= f * b3[i];
                        }
                    }
                    if (!ok || pivprod <= best_det) continue;
                    best_det = pivprod;
                    drop_col = dc;
                    double sol[3];
                    for (int i = 2; i >= 0; --i) {
                        double s = b3[i];
                        for (int c = i + 1; c < 3; ++c) s -= A3[i][c] * sol[c];
                        sol[i] = s / A3[i][i];
                    }
                    int cc = 0;
                    for (int c = 0; c < 4; ++c) xbest[c] = (c == dc) ? 1.0 : sol[cc++];
                }
            }
            (void)drop_col;
            double coeff[4] = {xbest[0]/colscale[0], xbest[1]/colscale[1], xbest[2]/colscale[2], xbest[3]/colscale[3]};
            double n1 = 0.0, n2 = 0.0, r2sum = 0.0;
            for (int i = 0; i <= n_out; ++i) {
                double r = r_min + i * dr_out;
                double u1 = coeff[0]*oA[i][0] + coeff[1]*oB[i][0];
                double u2 = coeff[0]*oA[i][1] + coeff[1]*oB[i][1];
                double wt = (i == 0 || i == n_out) ? 0.5 : 1.0;
                n1 += wt * u1 * u1 * dr_out;
                n2 += wt * u2 * u2 * dr_out;
                r2sum += wt * (u1*u1 + u2*u2) * r * r * dr_out;
            }
            for (int i = 0; i <= n_in; ++i) {
                double r = r_m + i * dr_in;
                double u1 = coeff[2]*iC[i][0] + coeff[3]*iD[i][0];
                double u2 = coeff[2]*iC[i][1] + coeff[3]*iD[i][1];
                double wt = (i == 0 || i == n_in) ? 0.5 : 1.0;
                n1 += wt * u1 * u1 * dr_in;
                n2 += wt * u2 * u2 * dr_in;
                r2sum += wt * (u1*u1 + u2*u2) * r * r * dr_in;
            }
            *p_bb = n1 / (n1 + n2);
            *p_bs = n2 / (n1 + n2);
            *rms_bb = std::sqrt(r2sum / (n1 + n2));
        }
        return det;
    };

    // Scan entire interval [E_lo, -2e-5] GeV to count ALL bound levels of the coupled 2x2 system!
    // Lower bound: for repulsive Vj (vj_sign=+1), E_0(2x2) >= E_0(V5) by min-max theorem; add 15% safety margin.
    double E_lo = std::min(-0.020, 1.25 * (dE_V5 / 1000.0));
    std::vector<double> egrid;
    int n_lin = 360;
    for (int k = 0; k <= n_lin; ++k) egrid.push_back(E_lo + (-0.004 - E_lo) * (double(k) / n_lin));
    int n_log = 220;
    for (int k = 0; k <= n_log; ++k) {
        double t = double(k) / n_log;
        double e = -std::exp(std::log(0.020) * (1.0 - t) + std::log(0.00002) * t);
        if (e > E_lo && e < -0.00001) egrid.push_back(e);
    }
    std::sort(egrid.begin(), egrid.end());
    std::vector<double> coupled_bounds;
    double E_prev = egrid[0], w_prev = shoot_w(E_prev);
    for (size_t k = 1; k < egrid.size(); ++k) {
        double Ec = egrid[k];
        if (Ec - E_prev < 1e-6) continue;
        double wc = shoot_w(Ec);
        if (w_prev * wc <= 0.0) {
            double a = E_prev, b = Ec, fa = w_prev;
            for (int it = 0; it < 55; ++it) {
                double mid = 0.5 * (a + b), fm = shoot_w(mid);
                if (fa * fm <= 0.0) b = mid; else { a = mid; fa = fm; }
            }
            double er_MeV = 0.5 * (a + b) * 1000.0;
            if (coupled_bounds.empty() || std::abs(er_MeV - coupled_bounds.back()) > 0.05) {
                coupled_bounds.push_back(er_MeV);
            }
        }
        E_prev = Ec; w_prev = wc;
    }
    double p_bb = 0.0, p_bs = 0.0, rms_bb = 0.0;
    if (!coupled_bounds.empty()) shoot_w(coupled_bounds[0] / 1000.0, true, &p_bb, &p_bs, &rms_bb);
    double dE_coupled_2nd = (coupled_bounds.size() >= 2) ? coupled_bounds[1] : 0.0;

    // Stabilized Gram-Schmidt outward integrator for scattering & exact Sheet-II virtual poles
    double r_end = std::max(5.5, 6.0 * std::max(d5_fm, dj_fm));
    auto shoot_out_gs = [&](double E_GeV, double r_target, int ns_loc, double yA[4], double yB[4]) {
        double r_min = 1e-4;
        double dr = (r_target - r_min) / ns_loc;
        yA[0] = r_min; yA[1] = 0.0; yA[2] = 1.0; yA[3] = 0.0;
        yB[0] = 0.0; yB[1] = r_min; yB[2] = 0.0; yB[3] = 1.0;
        for (int i = 0; i < ns_loc; ++i) {
            double r = r_min + i * dr;
            rk4_step_sys(r, E_GeV, yA, dr);
            rk4_step_sys(r, E_GeV, yB, dr);
            if ((i + 1) % 10 == 0) gs_orthonorm(yA, yB);
        }
    };

    auto qcotd_2x2 = [&](double q_invfm) -> double {
        double E_GeV = (q_invfm * q_invfm) / fac;
        int ns_loc = std::max(700, int(130.0 * r_end));
        double yA[4], yB[4];
        shoot_out_gs(E_GeV, r_end, ns_loc, yA, yB);
        double kap2 = std::sqrt(fac * (split_GeV - E_GeV));
        // Eliminate growing mode in closed channel 2: u2'(r_end) + kap2 * u2(r_end) = 0
        double gA = yA[3] + kap2 * yA[1];
        double gB = yB[3] + kap2 * yB[1];
        double u1 = gB * yA[0] - gA * yB[0];
        double u1p = gB * yA[2] - gA * yB[2];
        double sq = std::sin(q_invfm * r_end), cq = std::cos(q_invfm * r_end);
        return (u1p * cq + q_invfm * u1 * sq) / (u1 * cq - (u1p / q_invfm) * sq);
    };

    auto qcotd_V5 = [&](double q_invfm) -> double {
        double E_GeV = (q_invfm * q_invfm) / fac;
        double r_min = 1e-4;
        int ns_loc = std::max(700, int(130.0 * r_end));
        double dr = (r_end - r_min) / ns_loc;
        double u = r_min, up = 1.0;
        for (int i = 0; i < ns_loc; ++i) {
            double r = r_min + i * dr;
            auto f = [&](double rr) { return fac * (v_screened_signed(rr, alpha5, d5_fm, -1.0) - E_GeV); };
            double k1u = up, k1p = f(r) * u;
            double k2u = up + 0.5*dr*k1p, k2p = f(r + 0.5*dr) * (u + 0.5*dr*k1u);
            double k3u = up + 0.5*dr*k2p, k3p = f(r + 0.5*dr) * (u + 0.5*dr*k2u);
            double k4u = up + dr*k3p, k4p = f(r + dr) * (u + dr*k3u);
            u += (dr / 6.0) * (k1u + 2*k2u + 2*k3u + k4u);
            up += (dr / 6.0) * (k1p + 2*k2p + 2*k3p + k4p);
        }
        double sq = std::sin(q_invfm * r_end), cq = std::cos(q_invfm * r_end);
        return (up * cq + q_invfm * u * sq) / (u * cq - (up / q_invfm) * sq);
    };

    double q1 = 0.02, q2 = 0.06, q3 = 0.04;
    double y1 = qcotd_2x2(q1), y2 = qcotd_2x2(q2), y3 = qcotd_2x2(q3);
    double r0_half = (y2 - y1) / (q2 * q2 - q1 * q1);
    double inv_a0_neg = y1 - r0_half * q1 * q1;
    double a0_fm = -1.0 / inv_a0_neg;
    double r0_fm = 2.0 * r0_half;
    double y3_lin = inv_a0_neg + r0_half * q3 * q3;
    double qcotd_nonlin = std::abs(y3 - y3_lin);

    double y1v = qcotd_V5(q1), y2v = qcotd_V5(q2);
    double r0v_half = (y2v - y1v) / (q2 * q2 - q1 * q1);
    double inv_a0v_neg = y1v - r0v_half * q1 * q1;
    double a0v_fm = -1.0 / inv_a0v_neg;
    double r0v_fm = 2.0 * r0v_half;

    // ERE 2-parameter virtual pole (diagnostic only, kept for comparison vs exact Sheet-II shooting)
    double vpole_MeV = 0.0, vpole_kap = 0.0;
    if (a0_fm < 0.0 && qcotd_nonlin < 1e-2) {
        double A = 0.5 * r0_fm, B = 1.0, C = 1.0 / a0_fm;
        double disc = B * B - 4.0 * A * C;
        if (disc > 0.0 && std::abs(A) > 1e-12) {
            double k = (-B + std::sqrt(disc)) / (2.0 * A);
            if (k > 0.0) { vpole_kap = k; vpole_MeV = -(k * k) / fac * 1000.0; }
        } else if (std::abs(A) <= 1e-12) {
            vpole_kap = -C; vpole_MeV = -(C * C) / fac * 1000.0;
        }
    }

    // Exact Sheet-II virtual pole search:
    //   Channel 1 (BB*):  q1 = -i*kap1 (kap1 > 0) => growing  u1'(r_end) - kap1 * u1(r_end) = 0
    //   Channel 2 (B*B*): q2 = +i*kap2 (kap2 > 0) => decaying u2'(r_end) + kap2 * u2(r_end) = 0
    auto virt_det_at = [&](double kap1, double r_target) -> double {
        double E_GeV = -(kap1 * kap1) / fac;
        double kap2 = std::sqrt(fac * (split_GeV - E_GeV));
        int ns_loc = std::max(700, int(130.0 * r_target));
        double yA[4], yB[4];
        shoot_out_gs(E_GeV, r_target, ns_loc, yA, yB);
        double fA0 = yA[2] - kap1 * yA[0], fA1 = yA[3] + kap2 * yA[1];
        double fB0 = yB[2] - kap1 * yB[0], fB1 = yB[3] + kap2 * yB[1];
        double nA = std::max(std::hypot(fA0, fA1), 1e-300);
        double nB = std::max(std::hypot(fB0, fB1), 1e-300);
        return (fA0 * fB1 - fA1 * fB0) / (nA * nB);
    };

    std::vector<double> kgrid;
    for (int i = 0; i < 120; ++i) kgrid.push_back(0.0005 + (0.30 - 0.0005) * (double(i) / 120.0));
    for (int i = 0; i <= 180; ++i) kgrid.push_back(0.30 + (2.50 - 0.30) * (double(i) / 180.0));
    std::vector<double> ex_vp_k, ex_vp_E;
    double max_shift = 0.0;
    double kp = kgrid[0], dp = virt_det_at(kp, r_end);
    for (size_t i = 1; i < kgrid.size(); ++i) {
        double kc = kgrid[i], dc = virt_det_at(kc, r_end);
        if (dp * dc <= 0.0) {
            double a = kp, b = kc, fa = dp;
            for (int it = 0; it < 50; ++it) {
                double mid = 0.5 * (a + b), fm = virt_det_at(mid, r_end);
                if (fa * fm <= 0.0) b = mid; else { a = mid; fa = fm; }
            }
            double km = 0.5 * (a + b);
            double Em = -(km * km) / fac * 1000.0;
            // Verify stability at r_end + 1.0 fm (rejects any non-converged numerical artifact)
            double r_chk = r_end + 1.0;
            double lo_c = std::max(0.0002, km - 0.03), hi_c = km + 0.03;
            double f_lo = virt_det_at(lo_c, r_chk), f_hi = virt_det_at(hi_c, r_chk);
            if (f_lo * f_hi <= 0.0) {
                double ac = lo_c, bc = hi_c, fac_c = f_lo;
                for (int it = 0; it < 40; ++it) {
                    double mc = 0.5 * (ac + bc), fmc = virt_det_at(mc, r_chk);
                    if (fac_c * fmc <= 0.0) bc = mc; else { ac = mc; fac_c = fmc; }
                }
                double km_chk = 0.5 * (ac + bc);
                double Em_chk = -(km_chk * km_chk) / fac * 1000.0;
                double shift = std::abs(Em - Em_chk);
                if (shift < 0.5) {
                    if (ex_vp_k.empty() || std::abs(km - ex_vp_k.back()) > 1e-3) {
                        ex_vp_k.push_back(km);
                        ex_vp_E.push_back(Em);
                        max_shift = std::max(max_shift, shift);
                    }
                }
            }
        }
        kp = kc; dp = dc;
    }

    return {static_cast<int>(coupled_bounds.size()), coupled_bounds,
            static_cast<int>(v5_bounds.size()), v5_bounds,
            coupled_bounds.empty() ? 0.0 : coupled_bounds[0],
            dE_V5, p_bb, p_bs, rms_bb,
            a0_fm, r0_fm, a0v_fm, r0v_fm, qcotd_nonlin,
            dE_coupled_2nd, dE_V5_2nd,
            vpole_MeV, vpole_kap,
            ex_vp_E, ex_vp_k, max_shift, r_end, vj_sign};
}

// ---------------- JSON writer helpers ----------------
std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else o += c;
    }
    o += "\"";
    return o;
}

} // namespace

int main() {
    std::ostringstream out;
    out << std::setprecision(10);
    out << "{\n  \"schema\": \"pc1487-cpp/1\",\n";

    // 1. Hydrogen 1s benchmark (2-body radial FD)
    PotentialModel pm_h = {"Hydrogen", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, true};
    auto h1s = solve_meson(pm_h, 2.0, 2.0, 0.0, 1000, 30.0); // mu = 1.0, E1s = -0.5
    out << "  \"bench_hydrogen_1s\": {\"E_num\": " << h1s.E_bind_GeV
        << ", \"E_exact\": -0.5, \"abs_err\": " << std::abs(h1s.E_bind_GeV + 0.5) << "},\n";

    // 2. Meson spectra for AP1-Meng2021 and AL1-SB1996
    auto ap1 = model_AP1_Meng();
    auto al1 = model_AL1_SB96();
    auto dump_mesons = [&](const std::string& key, const PotentialModel& pm) {
        struct MDef { const char* n; double m1, m2, ss, ref; };
        std::vector<MDef> defs = {
            {"eta_b",   pm.m_b, pm.m_b, -0.75, pm.name == "AP1-Meng2021" ? 9375.0 : 9399.0},
            {"Upsilon", pm.m_b, pm.m_b,  0.25, pm.name == "AP1-Meng2021" ? 9433.0 : 9460.0},
            {"eta_c",   pm.m_c, pm.m_c, -0.75, pm.name == "AP1-Meng2021" ? 2984.0 : 2984.0},
            {"Jpsi",    pm.m_c, pm.m_c,  0.25, pm.name == "AP1-Meng2021" ? 3102.0 : 3097.0},
            {"B",       pm.m_b, pm.m_u, -0.75, pm.name == "AP1-Meng2021" ? 5281.0 : 5279.0},
            {"Bstar",   pm.m_b, pm.m_u,  0.25, pm.name == "AP1-Meng2021" ? 5336.0 : 5325.0},
            {"Bs",      pm.m_b, pm.m_s, -0.75, pm.name == "AP1-Meng2021" ? 5348.0 : 5367.0},
            {"Bsstar",  pm.m_b, pm.m_s,  0.25, pm.name == "AP1-Meng2021" ? 5410.0 : 5415.0},
            {"D",       pm.m_c, pm.m_u, -0.75, pm.name == "AP1-Meng2021" ? 1870.0 : 1870.0},
            {"Dstar",   pm.m_c, pm.m_u,  0.25, pm.name == "AP1-Meng2021" ? 2018.0 : 2010.0},
            {"Ds",      pm.m_c, pm.m_s, -0.75, pm.name == "AP1-Meng2021" ? 1968.0 : 1968.0},
            {"Dsstar",  pm.m_c, pm.m_s,  0.25, pm.name == "AP1-Meng2021" ? 2112.0 : 2112.0}
        };
        out << "  " << jstr(key) << ": {\n";
        for (size_t i = 0; i < defs.size(); ++i) {
            auto r = solve_meson(pm, defs[i].m1, defs[i].m2, defs[i].ss);
            out << "    " << jstr(defs[i].n) << ": {\"mass_MeV\": " << r.mass_GeV * 1000.0
                << ", \"rms_fm\": " << r.rms_fm << ", \"ref_MeV\": " << defs[i].ref << "}"
                << (i + 1 < defs.size() ? "," : "") << "\n";
        }
        out << "  },\n";
    };
    dump_mesons("mesons_AP1", ap1);
    dump_mesons("mesons_AL1", al1);

    // 3. Positronium molecule Ps2 benchmark (e+e+e-e-, m=1, alpha=1, J=0 -> S12=0,S34=0, exact E=-0.516002 a.u.)
    {
        PotentialModel ps_pm = model_pure_coulomb(1.0, 1.0, 1.0);
        ps_pm.abelian_coulomb = true;
        ChannelSpec ps_spec{"Ps2_0+", ps_pm, 1.0, 1.0, 1.0, 1.0, 0, true, true, 1, 0, -0.5, "2*Ps"};
        auto ps_spat = build_spatial_basis(1.0, 1.0, 1.0, 1.0, 40, 40, 60, 20261487ULL, 1.0, true);
        auto ps_res = solve_tetraquark(ps_spec, ps_spat, 1e-9, true);
        out << "  \"bench_Ps2\": {\"E_num\": " << ps_res.E_GeV
            << ", \"E_thr\": -0.5, \"E_bind\": " << ps_res.bind_MeV
            << ", \"E_lit\": -0.516002, \"diff_from_lit\": " << (ps_res.E_GeV + 0.516002)
            << ", \"dim\": " << ps_res.basis_dim << ", \"retained\": " << ps_res.retained_dim
            << ", \"sym_err\": " << ps_res.sym_err << "},\n";
    }

    // Helper for meson thresholds
    auto mB_ap1 = solve_meson(ap1, ap1.m_b, ap1.m_u, -0.75).mass_GeV;
    auto mBs_ap1 = solve_meson(ap1, ap1.m_b, ap1.m_u, 0.25).mass_GeV;
    auto mB_s_ap1 = solve_meson(ap1, ap1.m_b, ap1.m_s, -0.75).mass_GeV;
    auto mBs_s_ap1 = solve_meson(ap1, ap1.m_b, ap1.m_s, 0.25).mass_GeV;
    auto mD_ap1 = solve_meson(ap1, ap1.m_c, ap1.m_u, -0.75).mass_GeV;
    auto mDs_ap1 = solve_meson(ap1, ap1.m_c, ap1.m_u, 0.25).mass_GeV;

    auto mB_al1 = solve_meson(al1, al1.m_b, al1.m_u, -0.75).mass_GeV;
    auto mBs_al1 = solve_meson(al1, al1.m_b, al1.m_u, 0.25).mass_GeV;
    auto mB_s_al1 = solve_meson(al1, al1.m_b, al1.m_s, -0.75).mass_GeV;
    auto mBs_s_al1 = solve_meson(al1, al1.m_b, al1.m_s, 0.25).mass_GeV;
    auto mD_al1 = solve_meson(al1, al1.m_c, al1.m_u, -0.75).mass_GeV;
    auto mDs_al1 = solve_meson(al1, al1.m_c, al1.m_u, 0.25).mass_GeV;

    auto dump_res = [&](const ChannelSpec& s, const TetraResult& r, bool comma) {
        out << "    {\"label\": " << jstr(s.label)
            << ", \"model\": " << jstr(s.pm.name)
            << ", \"J\": " << s.J
            << ", \"color_mode\": " << s.color_mode
            << ", \"thr_label\": " << jstr(s.thr_label)
            << ", \"thr_MeV\": " << r.thr_GeV * 1000.0
            << ", \"E_MeV\": " << r.E_GeV * 1000.0
            << ", \"bind_MeV\": " << r.bind_MeV
            << ", \"bind_exc_MeV\": " << r.bind_excited_MeV
            << ", \"dim\": " << r.basis_dim
            << ", \"retained\": " << r.retained_dim
            << ", \"sym_err\": " << r.sym_err
            << ", \"P_3bar3\": " << r.P_3bar3
            << ", \"P_66bar\": " << r.P_66bar
            << ", \"P_11_1324\": " << r.P_11_1324
            << ", \"P_88_1324\": " << r.P_88_1324
            << ", \"R12_fm\": " << r.rms_12_fm
            << ", \"R34_fm\": " << r.rms_34_fm
            << ", \"R13_fm\": " << r.rms_13_fm
            << ", \"R14_fm\": " << r.rms_14_fm
            << ", \"R_Q_q_fm\": " << r.rms_R_fm
            << "}" << (comma ? "," : "") << "\n";
    };

    // 4. Full 4-body spectrum (AP1-Meng2021 and AL1-SB1996)
    std::vector<ChannelSpec> specs = {
        // AP1-Meng2021
        {"Tbb_0(1+)",  ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 1, true,  true,  -1, 0, mB_ap1 + mBs_ap1, "BB*"},
        {"Tbbs_1/2(1+)", ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_s, 1, true,  false, 1, 0, mB_s_ap1 + mBs_ap1, "BsB*"},
        {"Tbb_1(0+)",  ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 0, true,  true,  +1, 0, 2.0 * mB_ap1, "BB"},
        {"Tbb_1(1+)",  ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 1, true,  true,  +1, 0, mB_ap1 + mBs_ap1, "BB*"},
        {"Tbb_1(2+)",  ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 2, true,  true,  +1, 0, 2.0 * mBs_ap1, "B*B*"},
        {"bbss_0+",    ap1, ap1.m_b, ap1.m_b, ap1.m_s, ap1.m_s, 0, true,  true,  +1, 0, 2.0 * mB_s_ap1, "BsBs"},
        {"bbss_1+",    ap1, ap1.m_b, ap1.m_b, ap1.m_s, ap1.m_s, 1, true,  true,  +1, 0, mB_s_ap1 + mBs_s_ap1, "BsBs*"},
        {"Tbc_0(0+)",  ap1, ap1.m_b, ap1.m_c, ap1.m_u, ap1.m_u, 0, false, true,  -1, 0, mB_ap1 + mD_ap1, "BD"},
        {"Tbc_0(1+)",  ap1, ap1.m_b, ap1.m_c, ap1.m_u, ap1.m_u, 1, false, true,  -1, 0, mBs_ap1 + mD_ap1, "B*D"},
        {"Tcc_0(1+)",  ap1, ap1.m_c, ap1.m_c, ap1.m_u, ap1.m_u, 1, true,  true,  -1, 0, mD_ap1 + mDs_ap1, "DD*"},
        // AL1-SB1996
        {"Tbb_0(1+)",  al1, al1.m_b, al1.m_b, al1.m_u, al1.m_u, 1, true,  true,  -1, 0, mB_al1 + mBs_al1, "BB*"},
        {"Tbbs_1/2(1+)", al1, al1.m_b, al1.m_b, al1.m_u, al1.m_s, 1, true,  false, 1, 0, mB_s_al1 + mBs_al1, "BsB*"},
        {"Tbb_1(1+)",  al1, al1.m_b, al1.m_b, al1.m_u, al1.m_u, 1, true,  true,  +1, 0, mB_al1 + mBs_al1, "BB*"},
        {"Tbc_0(0+)",  al1, al1.m_b, al1.m_c, al1.m_u, al1.m_u, 0, false, true,  -1, 0, mB_al1 + mD_al1, "BD"},
        {"Tbc_0(1+)",  al1, al1.m_b, al1.m_c, al1.m_u, al1.m_u, 1, false, true,  -1, 0, mBs_al1 + mD_al1, "B*D"},
        {"Tcc_0(1+)",  al1, al1.m_c, al1.m_c, al1.m_u, al1.m_u, 1, true,  true,  -1, 0, mD_al1 + mDs_al1, "DD*"},
        {"bbss_1+",    al1, al1.m_b, al1.m_b, al1.m_s, al1.m_s, 1, true,  true,  +1, 0, mB_s_al1 + mBs_s_al1, "BsBs*"}
    };

    out << "  \"spectrum\": [\n";
    for (size_t i = 0; i < specs.size(); ++i) {
        auto spat = build_spatial_basis(specs[i].m1, specs[i].m2, specs[i].m3, specs[i].m4,
                                        26, 22, 22, 148700ULL + i * 97ULL, 1.0, false);
        auto r = solve_tetraquark(specs[i], spat, 1e-8, true);
        dump_res(specs[i], r, i + 1 < specs.size());
    }
    out << "  ],\n";

    // 5. Color-channel ablation + basis convergence for Tbb 0(1+) (AP1-Meng2021)
    out << "  \"tbb_ablation_AP1\": [\n";
    {
        auto spat_abl = build_spatial_basis(ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 32, 26, 26, 991487ULL, 1.0, false);
        int modes[4] = {0, 1, 2, 3};
        const char* names[4] = {"full_3bar3_plus_66bar", "only_3bar3", "only_66bar", "only_color_singlet_11_1324"};
        for (int m = 0; m < 4; ++m) {
            ChannelSpec s{names[m], ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u, 1, true, true, -1, modes[m], mB_ap1 + mBs_ap1, "BB*"};
            auto r = solve_tetraquark(s, spat_abl, 1e-8, true);
            dump_res(s, r, m < 3);
        }
    }
    out << "  ],\n";

    // Variational convergence check (monotonicity E(N1) >= E(N2) >= E(N3))
    out << "  \"tbb_convergence_AP1\": [\n";
    {
        int cfgs[3][3] = {{10, 8, 8}, {20, 16, 16}, {32, 26, 26}};
        for (int c = 0; c < 3; ++c) {
            auto spat_c = build_spatial_basis(ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u,
                                              cfgs[c][0], cfgs[c][1], cfgs[c][2], 991487ULL, 1.0, false);
            ChannelSpec s{"Tbb_conv_" + std::to_string(c), ap1, ap1.m_b, ap1.m_b, ap1.m_u, ap1.m_u,
                          1, true, true, -1, 0, mB_ap1 + mBs_ap1, "BB*"};
            auto r = solve_tetraquark(s, spat_c, 1e-8, false);
            out << "    {\"n_spat\": " << spat_c.size() << ", \"dim\": " << r.basis_dim
                << ", \"retained\": " << r.retained_dim
                << ", \"E_MeV\": " << r.E_GeV * 1000.0
                << ", \"bind_MeV\": " << r.bind_MeV << "}" << (c < 2 ? "," : "") << "\n";
        }
    }
    out << "  ],\n";

    // 6. Heavy-quark mass-ratio scan M/m in PURE COULOMB (color-additive F_i.F_j / r_ij, alpha_s = 1, m = 1)
    // Threshold = 2 * E_1s(Q qbar) = 2 * (-0.5 * (4/3)^2 * M/(M+1)) = -(16/9) * M/(M+1)
    out << "  \"coulomb_mass_ratio_scan\": [\n";
    {
        double ratios[] = {1.0, 2.0, 4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 30.0};
        int nr = 11;
        for (int i = 0; i < nr; ++i) {
            double R = ratios[i];
            PotentialModel cp = model_pure_coulomb(1.0, R, 1.0);
            cp.abelian_coulomb = false;
            double e_thr = -R / (R + 1.0); // exact 2-meson Coulomb threshold for V_qqbar = -1/r (kappa=1)
            // For pure spinless Coulomb, J=0 (or J=1 with I=0,S12=1,S34=0) has identical spatial spectrum;
            // use I=0, J=1 (exact Tbb channel) with scaled light-heavy width ~ 1.0 a.u.
            ChannelSpec s{"Coul_R" + std::to_string(int(R)), cp, R, R, 1.0, 1.0, 1, true, true, -1, 0, e_thr, "2M"};
            auto spat_r = build_spatial_basis(R, R, 1.0, 1.0, 26, 22, 22, 7700ULL + i * 31ULL, 1.0, true);
            // Keep QCD color factors while using unitless Coulomb widths (r in a.u.)!
            auto r = solve_tetraquark(s, spat_r, 1e-8, false);
            double E_int = r.E_GeV - (2.0 * R + 2.0);
            double dE_rel = (E_int - e_thr) / std::abs(e_thr);
            out << "    {\"M_over_m\": " << R << ", \"E_int\": " << E_int
                << ", \"E_thr\": " << e_thr << ", \"dE\": " << (E_int - e_thr)
                << ", \"dE_over_abs_thr\": " << dE_rel
                << ", \"dim\": " << r.basis_dim << ", \"retained\": " << r.retained_dim << "}"
                << (i + 1 < nr ? "," : "") << "\n";
        }
    }
    out << "  ],\n";

    // 7. AP1 heavy-quark mass scan m_Q in [1.0, 1.826, 2.5, 3.5, 5.195, 8.0, 12.0] GeV (fixing m_u = 0.277)
    out << "  \"ap1_mQ_scan\": [\n";
    {
        double mQs[] = {1.0, 1.5, 1.826, 2.5, 3.5, 5.195, 8.0, 12.0};
        int nq = 8;
        for (int i = 0; i < nq; ++i) {
            double mQ = mQs[i];
            auto mP = solve_meson(ap1, mQ, ap1.m_u, -0.75).mass_GeV;
            auto mV = solve_meson(ap1, mQ, ap1.m_u,  0.25).mass_GeV;
            ChannelSpec s{"AP1_mQ", ap1, mQ, mQ, ap1.m_u, ap1.m_u, 1, true, true, -1, 0, mP + mV, "PV"};
            auto spat_q = build_spatial_basis(mQ, mQ, ap1.m_u, ap1.m_u, 22, 20, 18, 5500ULL + i * 19ULL, 1.0, false);
            auto r = solve_tetraquark(s, spat_q, 1e-8, false);
            out << "    {\"mQ_GeV\": " << mQ << ", \"mQ_over_mq\": " << (mQ / ap1.m_u)
                << ", \"thr_MeV\": " << (mP + mV) * 1000.0
                << ", \"bind_MeV\": " << r.bind_MeV
                << ", \"mV_minus_mP_MeV\": " << (mV - mP) * 1000.0 << "}"
                << (i + 1 < nq ? "," : "") << "\n";
        }
    }
    out << "  ],\n";

    // 8. 2x2 Coupled-Channel Born-Oppenheimer solver (Bicudo-Scheunert-Wagner arXiv:1612.02758v1)
    // Reconciled sign convention (Fig. 2 & Sec. II.A): V5 < 0 (attractive), Vj > 0 (repulsive for I=0).
    out << "  \"bo_bsw_2x2\": {\n";
    auto dump_vec = [&](const std::vector<double>& v) {
        out << "[";
        for (size_t i = 0; i < v.size(); ++i) out << (i ? ", " : "") << v[i];
        out << "]";
    };
    auto dump_bo = [&](const std::string& name, double a5, double d5, double aj, double dj, double mb, int vj_sign, bool comma) {
        auto r = solve_bo_2x2(a5, d5, aj, dj, mb, 5.280, 5.325, vj_sign);
        out << "    " << jstr(name) << ": {\"alpha5\": " << a5 << ", \"d5_fm\": " << d5
            << ", \"alphaj\": " << aj << ", \"dj_fm\": " << dj << ", \"vj_sign\": " << r.vj_sign
            << ", \"mQ_GeV\": " << mb
            << ", \"n_coupled_bound\": " << r.n_coupled_bound
            << ", \"coupled_bound_MeV\": ";
        dump_vec(r.coupled_bound_MeV);
        out << ", \"n_V5_bound\": " << r.n_V5_bound
            << ", \"V5_bound_MeV\": ";
        dump_vec(r.V5_bound_MeV);
        out << ", \"dE_coupled_MeV\": " << r.dE_coupled_MeV
            << ", \"dE_V5_only_MeV\": " << r.dE_V5_only_MeV
            << ", \"P_BBstar\": " << r.P_BBstar
            << ", \"P_BstarBstar\": " << r.P_BstarBstar
            << ", \"rms_bb_fm\": " << r.rms_bb_fm
            << ", \"a0_fm\": " << r.a0_fm
            << ", \"r0_fm\": " << r.r0_fm
            << ", \"a0_V5_fm\": " << r.a0_V5_fm
            << ", \"r0_V5_fm\": " << r.r0_V5_fm
            << ", \"qcotd_nonlin_fm_inv\": " << r.qcotd_nonlin_fm_inv
            << ", \"E_2nd_coupled_bound_MeV\": " << r.E_second_bound_MeV
            << ", \"E_2nd_V5_bound_MeV\": " << r.E_V5_second_bound_MeV
            << ", \"ere_virtual_pole_MeV\": " << r.virtual_pole_MeV
            << ", \"ere_virtual_kappa_invfm\": " << r.virtual_pole_kappa_invfm
            << ", \"n_exact_virtual_poles\": " << r.exact_virtual_poles_MeV.size()
            << ", \"exact_virtual_poles_MeV\": ";
        dump_vec(r.exact_virtual_poles_MeV);
        out << ", \"exact_virtual_kappas_invfm\": ";
        dump_vec(r.exact_virtual_kappas_invfm);
        out << ", \"exact_virtual_rend_shift_MeV\": " << r.exact_virtual_rend_shift_MeV
            << ", \"r_end_fm\": " << r.r_end_fm
            << "}" << (comma ? "," : "") << "\n";
    };
    dump_bo("central",                   0.34, 0.45, 0.10, 0.28, 4.977, +1, true);
    dump_bo("central_vj_attractive_diag",0.34, 0.45, 0.10, 0.28, 4.977, -1, true);
    dump_bo("a5_lo",                     0.31, 0.45, 0.10, 0.28, 4.977, +1, true);
    dump_bo("a5_hi",                     0.37, 0.45, 0.10, 0.28, 4.977, +1, true);
    dump_bo("d5_lo",                     0.34, 0.35, 0.10, 0.28, 4.977, +1, true);
    dump_bo("d5_hi",                     0.34, 0.57, 0.10, 0.28, 4.977, +1, true);
    dump_bo("corner_shallow",            0.31, 0.35, 0.17, 0.45, 4.977, +1, true);
    dump_bo("corner_deep",               0.37, 0.57, 0.03, 0.11, 4.977, +1, true);
    dump_bo("aj_zero",                   0.34, 0.45, 0.00, 0.28, 4.977, +1, true);
    dump_bo("mQ_cc_1p6",                 0.34, 0.45, 0.10, 0.28, 1.600, +1, true);
    dump_bo("mQ_3p0",                    0.34, 0.45, 0.10, 0.28, 3.000, +1, true);
    dump_bo("mQ_10p0",                   0.34, 0.45, 0.10, 0.28, 10.000, +1, true);
    dump_bo("mQ_20p0",                   0.34, 0.45, 0.10, 0.28, 20.000, +1, true);
    dump_bo("d5_0p8_check2nd",           0.34, 0.80, 0.10, 0.28, 4.977, +1, true);
    dump_bo("d5_1p0_check2nd",           0.34, 1.00, 0.10, 0.28, 4.977, +1, false);
    out << "  }\n}\n";

    std::cout << out.str();
    return 0;
}

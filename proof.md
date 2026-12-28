# PC-1487 — Heavy-Quark Symmetry Bounds, 4-Body Correlated-Gaussian Spectrum, Born–Oppenheimer Scattering, LHCb $T_{bc}$ Voigtian Audit, and Primary-Source Audit for Doubly Bottom Tetraquarks

**Problem:** [PC-1487 · Experimental observation and spectrum of strong-interaction-stable doubly bottom tetraquarks](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1487) (`PC-001487`, founding collection, `has_checker: false`).  
**Claim:** `partial result`  
**Prior submissions on `OpenRSI-Foundation/physics-commons` (`--state all`):** None found for `PC-1487` or `PC-001487`.

## Honest Scope

This work does **not** experimentally observe $T_{bb}^-$ ($bb\bar{u}\bar{d}$) or $T_{bbs}$ ($bb\bar{u}\bar{s}$), and does **not** carry out a new dynamical lattice QCD gauge-ensemble simulation with continuum, chiral, infinite-volume, and one-pion-exchange (OPE) left-hand-cut extrapolation at the physical pion mass. It instead establishes five reproducible, independently certified theoretical, computational, statistical, and primary-source results directly addressing the theoretical spectrum, binding-mechanism inequalities, lattice-action discrepancy, near-threshold virtual state, and experimental discovery-potential modeling cited by the problem card (`arXiv:2207.14594v2`, `arXiv:2611.37496v1`, `arXiv:2601.11986v2`).

---

## Theorem 1 — Exact $\mathrm{SU}(3)_c \otimes \mathrm{SU}(2)_s$ Algebra, Virial Scaling Law, and Finite-$M/m$ Stability / No-Go Bounds

### 1.1 Color and Spin Recoupling Matrices

Let $Q_1 Q_2 \bar{q}_3 \bar{q}_4$ carry pairwise color-additive central interactions $V_{ij}(r_{ij}) = -\frac{3}{4} (F_i \cdot F_j) v(r_{ij})$, where $F_i^a = \frac{1}{2}\lambda_i^a$ (for quarks) or $-\frac{1}{2}\lambda_i^{a*}$ (for antiquarks), normalized so that a color-singlet $q\bar{q}$ pair has $F_1 \cdot F_3 = -4/3$ and thus $V_{q\bar{q}} = +v(r_{13})$ (attractive for $v(r) = -\kappa/r$).

In the diquark–antidiquark color-singlet basis $|T\rangle = |(12)_{\mathbf{\bar{3}}}(34)_{\mathbf{3}}\rangle_{\mathbf{1}}$, $|M\rangle = |(12)_{\mathbf{6}}(34)_{\mathbf{\bar{6}}}\rangle_{\mathbf{1}}$, exact $\mathrm{SU}(3)_c$ Casimirs $C_2(\mathbf{3}) = C_2(\mathbf{\bar{3}}) = 4/3$, $C_2(\mathbf{6}) = C_2(\mathbf{\bar{6}}) = 10/3$, $C_2(\mathbf{8}) = 3$, together with the unitary recoupling matrix from the meson–meson basis $(|\mathbf{1}_{13}\mathbf{1}_{24}\rangle, |\mathbf{8}_{13}\mathbf{8}_{24}\rangle)$:

$$U_{TM \to (13)(24)} = \begin{pmatrix} 1/\sqrt{3} & -\sqrt{2/3} \\ \sqrt{2/3} & 1/\sqrt{3} \end{pmatrix},$$

yield the exact pairwise color matrices (verified in SymPy, `data/certificates.json`):

$$F_1 \cdot F_2 = F_3 \cdot F_4 = \begin{pmatrix} -2/3 & 0 \\ 0 & 1/3 \end{pmatrix}, \qquad F_1 \cdot F_3 = F_2 \cdot F_4 = \begin{pmatrix} -1/3 & -\sqrt{2}/2 \\ -\sqrt{2}/2 & -5/6 \end{pmatrix}, \qquad F_1 \cdot F_4 = F_2 \cdot F_3 = \begin{pmatrix} -1/3 & \sqrt{2}/2 \\ \sqrt{2}/2 & -5/6 \end{pmatrix}.$$

They satisfy the exact color-singlet sum rule $\sum_{i<j} F_i \cdot F_j = -\frac{1}{2}\sum_{i=1}^4 C_2(\mathbf{3}) I_2 = -\frac{8}{3} I_2$, and the heavy-pair Casimir ratio $(F_1\cdot F_2)_{TT} / (F_1\cdot F_3)_{\mathbf{1}\mathbf{1}} = (-2/3)/(-4/3) = 1/2$.

For total spin $J = 1$ in the $(S_{12}, S_{34}) \in \{(1,0), (0,1), (1,1)\}$ basis versus the meson–meson spin basis $(S_{13}, S_{24}) \in \{(0,1), (1,0), (1,1)\}$, the exact orthogonal recoupling matrix (SymPy verified, $S_{\mathrm{tot}}^2 = 2 I_3$) is

$$U_{\mathrm{spin}}^{(J=1)} = \begin{pmatrix} -1/2 & 1/2 & \sqrt{2}/2 \\ 1/2 & -1/2 & \sqrt{2}/2 \\ \sqrt{2}/2 & \sqrt{2}/2 & 0 \end{pmatrix}.$$

For $bb\bar{u}\bar{d}$ with $I(J^P) = 0(1^+)$, Fermi statistics enforces $P_{12}^{\mathrm{space}} = -P_{12}^f P_{12}^c P_{12}^s$ and $P_{34}^{\mathrm{space}} = -P_{34}^f P_{34}^c P_{34}^s$ with $P_{12}^f = +1$ and $P_{34}^f = -1$. Of the $2 \times 3 = 6$ color-spin channels, **exactly two** are spatially even-even (pure $S$-wave diquark–antidiquark): $|T, (1,0)\rangle$ and $|M, (0,1)\rangle$. The remaining four carry odd exchange parity in at least one pair — $|T,(0,1)\rangle$ and $|M,(1,0)\rangle$ are $(-,-)$, $|T,(1,1)\rangle$ is $(+,-)$, and $|M,(1,1)\rangle$ is $(-,+)$ — yet are populated automatically by the asymptotic antisymmetrized $BB^*$ and $B^*B^*$ meson–meson states because $U_{\mathrm{spin}}^{(J=1)}$ mixes all three spin couplings. Our C++17 solver (Theorem 2) therefore retains **all six** color-spin channels with exact $(1-P_{12})(1-P_{34})$ antisymmetrization.

### 1.2 Power-Law Virial Scaling Theorem (Refuting Karliner–Rosner's OGE Eigenvalue Claim)

**Proposition 1a.** Let $H_1 = -\frac{1}{2\mu}\nabla^2 + g\,\mathrm{sgn}(\nu) r^\nu$ ($\nu > -2, \nu \neq 0$, $g > 0$) be a two-body central Hamiltonian with coupling $g$ for color-singlet $Q\bar{Q}_{\mathbf{1}}$, and let $H_{\bar{3}}$ have coupling $g/2$ for color-antitriplet $QQ_{\mathbf{\bar{3}}}$. Under the dilation $r = \lambda \rho$ with $\lambda = g^{-1/(2+\nu)}$, the kinetic and potential terms scale identically as $g^{2/(2+\nu)}$, so every bound-state or discrete eigenvalue satisfies the exact identity

$$\frac{E(QQ_{\mathbf{\bar{3}}})}{E(Q\bar{Q}_{\mathbf{1}})} = 2^{-2/(2+\nu)}.$$

Certified in SymPy and 80-dps `python-flint` Arb:

| Potential | $\nu$ | Exponent $2/(2+\nu)$ | Exact ratio $B_{\bar{3}}/B_1$ | 80-dps decimal |
|---|---:|---|---|---|
| Coulomb (OGE) | $-1$ | $2$ | $1/4$ | `0.250000000000...` |
| Linear (confining) | $+1$ | $2/3$ | $2^{1/3}/2$ | `0.629960524947...` |
| Harmonic | $+2$ | $1/2$ | $\sqrt{2}/2$ | `0.707106781187...` |

Consequently, the statement in Karliner & Rosner (`arXiv:1707.07666v2`, Sec. I, p. 2) that the eigenvalue relation $B(QQ_{\mathbf{\bar{3}}}) = \frac{1}{2} B(Q\bar{Q}_{\mathbf{1}})$ is *"exact in the one-gluon-exchange weak-coupling limit"* is **false**: only the *potential* obeys $V_{QQ}^{\mathbf{\bar{3}}}(r) = \frac{1}{2} V_{Q\bar{Q}}^{\mathbf{1}}(r)$, whereas the Coulomb binding energy scales as $\alpha_s^2$, giving $B_{\bar{3}}/B_1 = 1/4$ (a factor-of-2 discrepancy). In a Cornell central potential $V_1(r) = -\kappa/r + \lambda r$ (`AL1` values $\kappa = 0.5069$, $\lambda = 0.1653\,\mathrm{GeV}^2$), the strictly positive $2S$–$1S$ level-splitting ratio $\Delta E_{2S-1S}(\mathbf{\bar{3}})/\Delta E_{2S-1S}(\mathbf{1})$ decreases strictly monotonically with $m_Q$ from the linear limit $0.6300$ down toward the Coulomb limit $0.2500$:

| $m_Q$ (GeV) | $E_{1S}(\mathbf{1})$ (GeV) | $E_{1S}(\mathbf{\bar{3}})$ (GeV) | $\Delta E_{2S-1S}(\mathbf{1})$ (GeV) | $\Delta E_{2S-1S}(\mathbf{\bar{3}})$ (GeV) | Ratio $\Delta E(\mathbf{\bar{3}})/\Delta E(\mathbf{1})$ |
|---:|---:|---:|---:|---:|---:|
| $0.500$ | $+0.690070$ | $+0.482660$ | $0.728733$ | $0.442599$ | `0.607354` |
| $1.836$ ($c$) | $+0.238670$ | $+0.237203$ | $0.554120$ | $0.313915$ | `0.566511` |
| $5.227$ ($b$) | $-0.169762$ | $+0.057009$ | $0.558021$ | $0.268179$ | `0.480591` |
| $15.00$ | $-0.899522$ | $-0.180039$ | $0.884028$ | $0.307493$ | `0.347832` |
| $50.00$ | $-3.190671$ | $-0.783444$ | $2.464488$ | $0.655773$ | `0.266089` |
| $200.0$ | $-12.816311$ | $-3.205314$ | $9.625652$ | $2.421916$ | `0.251611` |

Notably, the ratio crosses $1/2$ near the physical $b$-quark mass (`0.4806` at $m_b = 5.227\,\mathrm{GeV}$), explaining why Karliner & Rosner's empirical factor $1/2$ works numerically in the bottom/charm sector even though it fails in the weak-coupling Coulomb limit ($1/4$).

### 1.3 Rigorous Finite-$M/m$ Hall–Post Lower Bound and Exact Finite-$M/m$ Variational Upper Bound

Consider pure color-additive Coulomb attraction ($v(r) = -\kappa/r$) for $Q_1 Q_2 \bar{q}_3 \bar{q}_4$ with masses $(M, M, m, m)$ and ratio $R \equiv M/m$. The two-meson threshold is $E_{2M}(R) = -\frac{R}{R+1}\,m\kappa^2$ (for $\kappa=1, m=1$ in a.u.).

**Proposition 1b (Exact finite-$M/m$ variational upper bound with recoil and finite heavy-pair separation).** Introduce Jacobi coordinates $\mathbf{x} = \mathbf{r}_1 - \mathbf{r}_2$, $\mathbf{u} = \mathbf{r}_3 - \mathbf{R}_{12}$, and $\mathbf{v} = \mathbf{r}_4 - \mathbf{R}_{12}$ with $\mathbf{R}_{12} = \frac{1}{2}(\mathbf{r}_1 + \mathbf{r}_2)$. In the center-of-mass frame ($\sum_{i=1}^4 \mathbf{p}_i = 0$), the exact kinetic energy including heavy-pair recoil and mass polarization is

$$T = \frac{\boldsymbol{\pi}_x^2}{M} + \left(\frac{1}{2m} + \frac{1}{4M}\right)(\boldsymbol{\pi}_u^2 + \boldsymbol{\pi}_v^2) + \frac{\boldsymbol{\pi}_u \cdot \boldsymbol{\pi}_v}{2M}.$$

Take the Fermi–Pauli-allowed ($P_{12}^{\mathrm{space}} = P_{34}^{\mathrm{space}} = +1$) product-exponential trial wavefunction in the fixed color-$\mathbf{\bar{3}}_c \otimes \mathbf{3}_c$ channel $|T, (1,0)\rangle$,

$$\Psi(\mathbf{x}, \mathbf{u}, \mathbf{v}) = e^{-\alpha |\mathbf{x}|}\, e^{-\beta(|\mathbf{u}| + |\mathbf{v}|)}, \qquad \alpha, \beta > 0.$$

Evaluating $\langle \Psi | H_{\mathbf{\bar{3}}\mathbf{3}} | \Psi \rangle / \langle \Psi | \Psi \rangle$ **at strictly finite $R = M/m$** (in units $m=1, \kappa=1$):
- Kinetic energy (including recoil): $\langle \boldsymbol{\pi}_x^2 \rangle = \alpha^2$, $\langle \boldsymbol{\pi}_u^2 \rangle = \langle \boldsymbol{\pi}_v^2 \rangle = \beta^2$, and $\langle \boldsymbol{\pi}_u \cdot \boldsymbol{\pi}_v \rangle = 0$ identically by parity ($\mathbf{u} \to -\mathbf{u}$), giving $\langle T \rangle = \frac{\alpha^2}{R} + \left(1 + \frac{1}{2R}\right)\beta^2$.
- Potential energy in color $\mathbf{\bar{3}}\mathbf{3}$: $\langle 1/r_{12} \rangle = \alpha$, $\langle 1/r_{34} \rangle = \frac{5}{8}\beta$, and (integrating $1/|\mathbf{u} - \frac{1}{2}\mathbf{x}|$ exactly via multipole expansion in SymPy, independently cross-checked by 2D `scipy.integrate.dblquad` at $(\alpha, \beta)=(1.3, 0.7)$ to `2.0e-10`):

$$\left\langle \frac{1}{r_{13}} \right\rangle = \left\langle \frac{1}{r_{14}} \right\rangle = \left\langle \frac{1}{r_{23}} \right\rangle = \left\langle \frac{1}{r_{24}} \right\rangle = \frac{2\alpha\beta(4\alpha^2 + 6\alpha\beta + \beta^2)}{(2\alpha + \beta)^3}.$$

Setting $\alpha(R) = c_1 R$ and $\beta = c_2$ with $(c_1, c_2) = (1/4, 3/5)$ at $R_0 = 41/5 = 8.20$ yields the exact rational certificate (SymPy verified, zero floating point):

$$E_{\mathbf{\bar{3}}\mathbf{3}}(41/5) \le -\frac{95749123}{106418575} \approx -0.899741 < -\frac{41}{46} \approx -0.891304 = E_{2M}(41/5), \qquad \Delta E \le -\frac{41298083}{4895254450} \approx -0.008436.$$

Moreover, since $\partial_\alpha \langle 1/r_{13}\rangle = \frac{2\beta^3(8\alpha + \beta)}{(2\alpha + \beta)^4} > 0$ for all $\alpha, \beta > 0$, we have for **every** $R \ge 41/5$:

$$\frac{d}{dR}\bigl[E_{\mathrm{trial}}(R; R/4, 3/5) - E_{2M}(R)\bigr] = -\frac{1}{16} - \frac{9}{50 R^2} - \frac{1}{4}\partial_\alpha\langle 1/r_{13}\rangle + \frac{1}{(R+1)^2} < -\frac{1}{16} + \frac{25}{2116} = -\frac{429}{8464} \approx -0.050685 < 0.$$

Thus **$(M/m)_c^{\mathrm{Coulomb}} \le 41/5 = 8.20$** holds rigorously for all $R \ge 8.20$ at strictly finite $M/m$ (a tighter rational certificate with $(c_1, c_2)=(1/4, 29/50)$ gives $R_0 = 161/20 = 8.05$, $\Delta E \le -0.000335$, slope upper bound $-26361/524176 < 0$; continuous optimization over $(\alpha, \beta)$ crosses at $R_c \le 8.037010$). *(Correction note: the earlier heavy-core $M\to\infty, r_{12}=0$ approximation $16(1 - 441/1024) = 583/64 = 9.109375$ omitted recoil and finite $r_{12}$ and used $E_{2M}(\infty)=-1$, so it is retracted as a finite-$M/m$ proof and retained in `certificates.json` solely for asymptotic comparison. At finite $M/m$, a single correlated Gaussian $\Phi = e^{-(\alpha r_{12}^2 + \beta r_{34}^2 + \gamma R_{12,34}^2)/2}$ gives the looser upper bound `29.0778` due to the Gaussian cusp deficit.)*

**Proposition 1c (Exact Hall–Post lower bound proving unmixed $\mathbf{\bar{3}}\mathbf{3}$ instability for all $R \in [1, 4.363921]$).** In the center-of-mass frame ($\sum_{i=1}^4 \mathbf{p}_i = 0$), let $w_{13} = \frac{R+1}{4R}$, $w_{12} = \frac{1}{R} - 4 w_{13} s^2$, $w_{34} = 1 - 4 w_{13}(1-s)^2$, and define canonical pair momenta $\mathbf{q}_{ab} = s\mathbf{p}_a - (1-s)\mathbf{p}_b$ ($a\in\{1,2\}, b\in\{3,4\}$, satisfying $[\mathbf{q}_{ab}, \mathbf{r}_a - \mathbf{r}_b] = -i$). The kinetic energy decomposes identically (verified **symbolically** in SymPy for arbitrary $(p_1, p_2, p_3, R, s)$ with $p_4 = -(p_1+p_2+p_3)$; residual = exact `0`):

$$T = w_{12} \mathbf{p}_{12}^2 + w_{34}\mathbf{p}_{34}^2 + w_{13}\sum_{a\in\{1,2\},\,b\in\{3,4\}} \mathbf{q}_{ab}^2.$$

Whenever $w_{12}, w_{34}, w_{13} > 0$, dropping pair correlations yields the rigorous lower bound in the **unmixed** color-$\mathbf{\bar{3}}\mathbf{3}$ channel:

$$E_{\mathbf{\bar{3}}\mathbf{3}}(R) \ge \sup_{s:\, w_{12}, w_{34} > 0} \left[-\frac{1}{4}\left(\frac{(1/2)^2}{w_{12}(s)} + \frac{(1/2)^2}{w_{34}(s)} + \frac{4(1/4)^2}{w_{13}}\right)\right] m\kappa^2.$$

At equal mass ($R=1$, $s=1/2$, $w_{12}=w_{34}=w_{13}=1/2$), this gives the exact closed-form inequality $E_{\mathbf{\bar{3}}\mathbf{3}}(1) \ge -\frac{3}{8} m\kappa^2 > -\frac{1}{2} m\kappa^2 = E_{2M}(1)$ (unbound by at least $25\%$ of threshold). To certify the **entire continuous interval** $R \in [1, 4]$ without relying on a discrete grid search, set the explicit closed-form choice $s(R) = \frac{1}{2\sqrt{R}}$ and write $t = \sqrt{R}$. Then:

$$w_{13} = \frac{t^2 + 1}{4t^2}, \qquad w_{12} = \frac{3t^2 - 1}{4t^4}, \qquad w_{34} = \frac{4t^3 - 5t^2 + 4t - 1}{4t^4},$$

$$E_{\mathrm{HP}}^{\mathbf{\bar{3}}\mathbf{3}}(t^2; \tfrac{1}{2t}) - E_{2M}(t^2) = \frac{-4t^9 + 2t^8 + 28t^7 - 41t^6 + 20t^5 + 8t^4 - 12t^3 + 3t^2}{4(t^2+1)(3t^2-1)(4t^3-5t^2+4t-1)}.$$

By exact integer **Sturm-theorem root counting** in SymPy (`count_roots(1, 2089/1000)`), the numerators of $w_{12}$, $w_{34}$, and $E_{\mathrm{HP}} - E_{2M}$ each have **exactly `0` real roots** on $t \in [1, 2.089]$ (while all are strictly positive at $t = 1$: $w_{12}=w_{34}=1/2$, gap $= +1/8$; at $t = 2$: gap $= +0.025837$). This proves full-space nonbinding in the **unmixed color-$\mathbf{\bar{3}}\mathbf{3}$** channel for **every real $R \in [1, 4.363921]$** (exact analytic root $R_{\max} \approx 4.364583$). The table compares $s(R) = 1/(2\sqrt{R})$ with the continuous golden-section optimum $s^*(R)$:

| $M/m$ | $s = 1/(2\sqrt{R})$ | $E_{\mathrm{HP}}(s)$ | $s^*(R)$ | $E_{\mathrm{HP}}(s^*)$ | $E_{2M}$ | Strictly unbound ($\mathbf{\bar{3}}\mathbf{3}$)? |
|---:|---:|---:|---:|---:|---:|---|
| 1.0 | `0.500000` | `-0.375000` | `0.500000` | `-0.375000` | `-0.500000` | Yes (Sturm-certified) |
| 1.5 | `0.408248` | `-0.460816` | `0.419688` | `-0.459971` | `-0.600000` | Yes (Sturm-certified) |
| 2.0 | `0.353553` | `-0.534155` | `0.365178` | `-0.533050` | `-0.666667` | Yes (Sturm-certified) |
| 3.0 | `0.288675` | `-0.660847` | `0.294648` | `-0.660414` | `-0.750000` | Yes (Sturm-certified) |
| 4.0 | `0.250000` | `-0.774163` | `0.250219` | `-0.774162` | `-0.800000` | Yes (Sturm-certified) |
| 6.0 | `0.204124` | `-0.983150` | `0.196261` | `-0.981440` | `-0.857143` | No (bound allowed) |
| 8.0 | `0.176777` | `-1.180931` | `0.164047` | `-1.174317` | `-0.888889` | No (bound allowed) |

*(Caveat: This Hall–Post inequality bounds the unmixed color-$\mathbf{\bar{3}}\mathbf{3}$ Hamiltonian only; it does **not** prove nonbinding in the full color-coupled $\mathbf{\bar{3}}\mathbf{3} \oplus \mathbf{6}\mathbf{\bar{6}}$ Hilbert space.)*

### 1.4 Heavy-Quark-Symmetry Checks (`arXiv:1707.09575`, `arXiv:1707.07666`)

Using PDF-printed Eqs. (4), (6), (7) and Tables I–II of Eichten & Quigg (`arXiv:1707.09575v2`, PRL **119**, 202002 (2017)):
- From $m(\Lambda_c)-m(D)=416.87\,\mathrm{MeV}$, $m(\Lambda_b)-m(B)=340.26\,\mathrm{MeV}$, $m_c=1.55\,\mathrm{GeV}$, $m_b=4.73\,\mathrm{GeV}$, we compute $\Delta_1 = 176.6246\,\mathrm{GeV}\!\cdot\!\mathrm{MeV}$ ($= 1.766\times 10^5\,\mathrm{MeV}^2$) and $\Delta_0 = 302.9186\,\mathrm{MeV}$ (printed $\Delta_0 = 303\,\mathrm{MeV}$, but $\Delta_1$ is printed with a factor-of-1000 unit typo as `176.6 MeV^2`).
- Eq. (6) gives $\delta\mathcal{K} = 0.02356\,\mathrm{GeV}^2$ (printed `0.0235 GeV^2`). Eq. (7) yields $\delta\mathcal{K}/(4m_c) = 3.80\,\mathrm{MeV}$ (**printed `2.80 MeV`**, a $1.00\,\mathrm{MeV}$ arithmetic slip!), $\delta\mathcal{K}/(2(m_c+m_b)) = 1.88\,\mathrm{MeV}$ (printed `1.87 MeV`), and $\delta\mathcal{K}/(4m_b) = 1.25\,\mathrm{MeV}$ (printed `1.24 MeV`).
- Across all 18 rows of Table II, three 1–2 MeV $\mathcal{Q}$-value mismatches occur: $\{cc\}\{qq\}\,1^+$ (`4167 - 3876 = 291`, printed `292`), $\{bc\}\{qq\}\,0^+$ (`7461 - 7146 = 315`, printed `317`), and $\{bc\}\{qq\}\,2^+$ (`7493 - 7146 = 347`, printed `349`).
- All three Karliner–Rosner (`arXiv:1707.07666v2`) Tables I–III sums match printed values identically: `Tbb = 10389.4`, `Tcc = 3882.2`, `Tbc = 7133.7 MeV`.

---

## Theorem 2 — Zero-Dependency ISO C++17 4-Body Correlated-Gaussian Variational Solver

We implement `cpp/tetraquark_gem.cpp` (`g++ -O3 -std=c++17 -Wall -Wextra -Werror`, zero external dependencies, deterministic fixed seed) solving the exact 4-body nonrelativistic Schrödinger equation in a multi-frame tempered correlated-Gaussian basis $\Phi_k(\mathbf{x}) = \exp(-\frac{1}{2}\mathbf{x}^T A_k \mathbf{x})$ spanning diquark–antidiquark $(12)(34)$, meson–meson $(13)(24)$, and fully correlated 6-pair geometries, with exact permutation symmetry $G_{\mathrm{id}} \subseteq \{1, P_{12}, P_{34}, P_{12}P_{34}\}$, exact closed-form integrals for kinetic, Coulomb $1/r$, power-law $r^p$, and smeared Gaussian chromomagnetic spin–spin potentials, exact canonical orthogonalization of the overlap matrix $S$, and Householder–QL diagonalization. Non-commuting observables ($P_{\mathbf{1}\mathbf{1}}(13,24)$, $P_{\mathbf{8}\mathbf{8}}(13,24)$, and $R_{13}$) are evaluated via the exact double sum over $G_{\mathrm{id}} \times G_{\mathrm{id}}$.

### 2.1 Benchmark Validation

- **Hydrogen $1s$ (radial FD, $N=1000$, $r_{\max}=30$):** $E_{\mathrm{num}} = -0.499888$ vs. exact $-0.500000$ ($|\Delta E| = 1.12\times 10^{-4}$).
- **`AP1-Meng2021` meson spectrum (10/10 benchmarks vs. `arXiv:2009.14493v1` Table I):** $\eta_b$ `9374.4` (`9375`), $\Upsilon$ `9433.0` (`9433`), $\eta_c$ `2984.4` (`2984`), $J/\psi$ `3102.0` (`3102`), $B$ `5280.8` (`5281`), $B^*$ `5335.8` (`5336`), $B_s$ `5347.5` (`5348`), $B_s^*$ `5409.3` (`5410`), $D$ `1870.2` (`1870`), $D^*$ `2018.2` (`2018`) MeV — every benchmark reproduced within $\le 0.65\,\mathrm{MeV}$. (`AL1-SB1996` thresholds also verified: $B = 5293.5$, $B^* = 5350.5$, $B_s = 5360.9$, $B_s^* = 5417.5$, $D = 1862.4$, $D^* = 2016.1\,\mathrm{MeV}$.)
- **Positronium molecule $\mathrm{Ps}_2$ ($e^+e^+e^-e^-$, abelian Coulomb, $N_{\mathrm{dim}}=240$):** $E_{\mathrm{num}} = -0.504712\,\mathrm{a.u.}$ ($E_{\mathrm{bind}} = -0.004712\,\mathrm{a.u.}$ strictly below the $2\,\mathrm{Ps}$ threshold $-0.500000\,\mathrm{a.u.}$; exact literature $-0.516002\,\mathrm{a.u.}$, residual cusp/correlation gap $0.01129\,\mathrm{a.u.}$ with $240$ unoptimized random Gaussians).
- **Symmetry and normalization:** All $17/17$ spectrum diagonalizations satisfy `sym_err = 0`, $P_{\mathbf{\bar{3}}\mathbf{3}} + P_{\mathbf{6}\mathbf{\bar{6}}} = 1$, $P_{\mathbf{1}\mathbf{1}}(13,24) + P_{\mathbf{8}\mathbf{8}}(13,24) = 1$, all probabilities in $[0,1]$, and all rms radii strictly positive (with $R_{13} = R_{14}$ identically for all identical-pair systems).

### 2.2 Tetraquark Spectrum in `AP1-Meng2021` and `AL1-SB1996`

All energies and bindings $\Delta E = E_{4q} - E_{\mathrm{thr}}$ are in MeV; radii in fm; `dim = 228–342` (`70` spatial Gaussians per channel; 84-spatial convergence run below deepens `AP1` $T_{bb}\,0(1^+)$ further to `-156.43 MeV`).

| Model | State | Thr. | $E_{4q}$ | $\Delta E$ | $P_{\mathbf{\bar{3}}\mathbf{3}}$ | $P_{\mathbf{6}\mathbf{\bar{6}}}$ | $P_{\mathbf{1}\mathbf{1}}$ | $P_{\mathbf{8}\mathbf{8}}$ | $R_{12}$ | $R_{34}$ | $R_{13}$ | $R_{14}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AP1` | $T_{bb}\,0(1^+)$ | $BB^*$ | `10475.4` | **`-141.3`** | `0.957` | `0.043` | `0.348` | `0.652` | `0.395` | `0.904` | `0.760` | `0.760` |
| `AP1` | $T_{bbs}\,\tfrac{1}{2}(1^+)$ | $B_sB^*$ | `10647.4` | **`-36.0`** | `0.892` | `0.108` | `0.369` | `0.631` | `0.456` | `0.852` | `0.767` | `0.623` |
| `AP1` | $T_{bb}\,1(0^+)$ | $BB$ | `10610.0` | `+48.3` | `0.577` | `0.423` | `0.474` | `0.526` | `0.959` | `1.347` | `0.980` | `0.980` |
| `AP1` | $T_{bb}\,1(1^+)$ | $BB^*$ | `10647.8` | `+31.2` | `0.601` | `0.399` | `0.466` | `0.534` | `1.090` | `1.502` | `1.078` | `1.078` |
| `AP1` | $T_{bb}\,1(2^+)$ | $B^*B^*$ | `10698.2` | `+26.5` | `0.681` | `0.319` | `0.440` | `0.560` | `1.492` | `1.803` | `1.297` | `1.297` |
| `AP1` | $bb\bar{s}\bar{s}\,0^+$ | $B_sB_s$ | `10716.3` | `+21.3` | `0.343` | `0.657` | `0.552` | `0.448` | `4.392` | `4.436` | `3.140` | `3.140` |
| `AP1` | $bb\bar{s}\bar{s}\,1^+$ | $B_sB_s^*$ | `10770.4` | `+13.6` | `0.347` | `0.653` | `0.551` | `0.449` | `1.921` | `1.996` | `1.430` | `1.430` |
| `AP1` | $T_{bc}\,0(0^+)$ | $BD$ | `7141.9` | `-9.1` | `0.508` | `0.492` | `0.497` | `0.503` | `1.053` | `1.262` | `0.954` | `0.954` |
| `AP1` | $T_{bc}\,0(1^+)$ | $B^*D$ | `7185.4` | `-20.7` | `0.593` | `0.407` | `0.469` | `0.531` | `0.888` | `1.190` | `0.906` | `0.906` |
| `AP1` | $T_{cc}\,0(1^+)$ | $DD^*$ | `3876.0` | `-12.4` | `0.649` | `0.351` | `0.450` | `0.550` | `0.963` | `1.184` | `0.936` | `0.936` |
| `AL1` | $T_{bb}\,0(1^+)$ | $BB^*$ | `10525.2` | **`-118.7`** | `0.937` | `0.063` | `0.354` | `0.646` | `0.417` | `0.828` | `0.714` | `0.714` |
| `AL1` | $T_{bbs}\,\tfrac{1}{2}(1^+)$ | $B_sB^*$ | `10675.9` | **`-35.5`** | `0.886` | `0.114` | `0.371` | `0.629` | `0.434` | `0.821` | `0.724` | `0.631` |
| `AL1` | $T_{bb}\,1(1^+)$ | $BB^*$ | `10702.8` | `+58.9` | `0.864` | `0.136` | `0.379` | `0.621` | `0.571` | `1.048` | `0.810` | `0.810` |
| `AL1` | $T_{bc}\,0(0^+)$ | $BD$ | `7144.2` | `-11.6` | `0.497` | `0.503` | `0.501` | `0.499` | `0.774` | `1.023` | `0.790` | `0.790` |
| `AL1` | $T_{bc}\,0(1^+)$ | $B^*D$ | `7201.0` | `-11.8` | `0.624` | `0.376` | `0.459` | `0.541` | `0.917` | `1.148` | `0.882` | `0.882` |
| `AL1` | $T_{cc}\,0(1^+)$ | $DD^*$ | `3878.6` | `+0.09` | `0.632` | `0.368` | `0.456` | `0.544` | `0.808` | `1.039` | `0.835` | `0.835` |
| `AL1` | $bb\bar{s}\bar{s}\,1^+$ | $B_sB_s^*$ | `10801.8` | `+23.4` | `0.355` | `0.645` | `0.548` | `0.452` | `1.656` | `1.765` | `1.263` | `1.263` |

Note the physical signature: $T_{bb}\,0(1^+)$ is compact ($R_{bb} \approx 0.39\text{–}0.42\,\mathrm{fm}$, $P_{\mathbf{\bar{3}}\mathbf{3}} \approx 94\text{–}96\%$), $T_{bbs}\,\tfrac{1}{2}(1^+)$ exhibits the expected flavor-mass asymmetry ($R_{b\bar{u}} = 0.767\,\mathrm{fm} > R_{b\bar{s}} = 0.623\,\mathrm{fm}$ in `AP1`), and all tested $I=1$ and $bb\bar{s}\bar{s}$ channels (plus `AL1` $T_{cc}$ at `+0.09 MeV`) yield positive variational offsets **within the tested finite bases** (as Rayleigh–Ritz upper bounds, positive offsets do not prove nonbinding in the full continuum Hilbert space). Similarly, deep-binding magnitudes sit $\sim 15\text{–}30\,\mathrm{MeV}$ conservative relative to `arXiv:2009.14493` `-173 MeV` and `arXiv:1910.13394` `-150 MeV`.

### 2.3 Color-Subspace Ablation, Variational Convergence, and Pure-Coulomb Mass-Ratio Scan

**Variational convergence (`AP1-Meng2021`, $T_{bb}\,0(1^+)$):**

| $N_{\mathrm{spat}}$ | `dim` | $E_{4q}$ (MeV) | $\Delta E$ (MeV) |
|---:|---:|---:|---:|
| 26 | 116 | `10619.82` | `+3.16` |
| 52 | 232 | `10473.78` | `-142.88` |
| 84 | 376 | `10460.23` | **`-156.43`** |

**Color-subspace ablation (`AP1-Meng2021`, $T_{bb}\,0(1^+)$, $N_{\mathrm{spat}} = 84$):**

| Subspace | `dim` | $\Delta E$ (MeV) | $P_{\mathbf{\bar{3}}\mathbf{3}}$ | $P_{\mathbf{6}\mathbf{\bar{6}}}$ | $P_{\mathbf{1}\mathbf{1}}$ | $P_{\mathbf{8}\mathbf{8}}$ | $R_{12}$ (fm) | $R_{34}$ (fm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full ($\mathbf{\bar{3}}\mathbf{3} \oplus \mathbf{6}\mathbf{\bar{6}}$) | 376 | **`-156.43`** | `0.969` | `0.031` | `0.344` | `0.656` | `0.355` | `0.849` |
| $\mathbf{\bar{3}}\mathbf{3}$ only | 188 | `-134.70` | `1.000` | `0.000` | `0.333` | `0.667` | `0.326` | `0.830` |
| $\mathbf{6}\mathbf{\bar{6}}$ only | 188 | `+155.76` | `0.000` | `1.000` | `0.667` | `0.333` | `0.579` | `1.013` |
| Antisymmetrized $|\mathbf{1}_{13}\mathbf{1}_{24}\rangle$ | 220 | `-151.59` | `0.969` | `0.031` | `0.344` | `0.656` | `0.366` | `0.844` |

Color-$\mathbf{6}\mathbf{\bar{6}}$ mixing lowers $T_{bb}$ by **`21.73 MeV`** below pure $\mathbf{\bar{3}}\mathbf{3}$ despite contributing only `3.1%` probability, while $\mathbf{6}\mathbf{\bar{6}}$ alone is unbound by `+155.8 MeV`. Remarkably, antisymmetrizing $|\mathbf{1}_{13}\mathbf{1}_{24}\rangle$ under $P_{34}$ automatically generates $|\mathbf{1}_{14}\mathbf{1}_{23}\rangle$, which has nonzero overlap with $|\mathbf{8}_{13}\mathbf{8}_{24}\rangle$, thereby recovering `96.9%` $\mathbf{\bar{3}}\mathbf{3}$ and `-151.59 MeV` (`96.9%` of the full binding).

**Pure color-additive Coulomb mass-ratio scan ($\kappa=1, m=1, E_{2M} = -R/(R+1)$, `dim=316`):**

| $M/m$ | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 | 15 | 20 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\Delta E$ (a.u.) | `+0.0600` | `+0.0237` | `+0.0248` | `+0.0385` | **`-0.0188`** | `-0.0716` | `-0.0872` | `-0.2027` | `-0.3398` | `-0.6292` | `-1.1589` |

Within the **tested finite `dim=316` random-tempered bases**, $\Delta E$ changes sign between $M/m = 6$ (`+0.0385`) and $M/m = 8$ (`-0.0188`). By the Rayleigh–Ritz variational principle, the negative value at $M/m = 8$ rigorously establishes a full color-coupled upper bound $(M/m)_c^{\mathrm{Coulomb}} \le 8$ (consistent with Proposition 1b's finite-$M/m$ upper bound $\le 41/5 = 8.20$ and $\le 161/20 = 8.05$, and above Proposition 1c's unmixed-$\mathbf{\bar{3}}\mathbf{3}$ lower bound $> 4.363921$), whereas the positive offsets at $M/m \in \{1, 2, 4, 6\}$ reflect nonbinding **only within the tested finite bases** and do not prove nonbinding in the full color-coupled Hilbert space. (Notice the non-monotonicity `+0.0237 -> +0.0248 -> +0.0385` across $R = 2, 4, 6$, directly reflecting finite-basis suboptimality.) In `AP1-Meng2021` (fixing $m_u = 0.277\,\mathrm{GeV}$), the tested `dim=276` basis gives positive offsets up to $m_Q = 1.826\,\mathrm{GeV}$ (`+6.8 MeV`) and binding starting at $m_Q = 2.50\,\mathrm{GeV}$ (`-40.5 MeV`), deepening to `-143.9 MeV` ($5.195\,\mathrm{GeV}$) and `-247.7 MeV` ($12.0\,\mathrm{GeV}$).

---

## Theorem 3 — Coupled-Channel $2\times 2$ Born–Oppenheimer Scattering, Stump (2026) Virtual State Audit, and Lattice Meta-Analysis

### 3.1 Exact $2\times 2$ Coupled-Channel BO Solver (`arXiv:1612.02758v1`)

Inside `cpp/tetraquark_gem.cpp`, we solve the $I(J^P) = 0(1^+)$ $BB^*$–$B^*B^*$ coupled-channel radial Schrödinger equation of Bicudo, Scheunert, and Wagner (`arXiv:1612.02758v1`, PRD **95**, 034502 (2017)), Eq. (14):

$$H_0 = \mathrm{diag}(m_B + m_{B^*},\, 2m_{B^*}) + \frac{p^2}{2\mu} I_2, \qquad H_{\mathrm{int}}(r) = \frac{1}{2}\begin{pmatrix} V_5(r) + V_j(r) & V_j(r) - V_5(r) \\ V_j(r) - V_5(r) & V_5(r) + V_j(r) \end{pmatrix},$$

with $\mu = m_b/2$, $m_b = 4.977\,\mathrm{GeV}$, $m_B = 5.280\,\mathrm{GeV}$, $m_{B^*} = 5.325\,\mathrm{GeV}$, $\alpha_5 = 0.34 \pm 0.03$, $d_5 = 0.45^{+0.12}_{-0.10}\,\mathrm{fm}$, $\alpha_j = 0.10 \pm 0.07$, and $d_j = 0.28 \pm 0.17\,\mathrm{fm}$.

**Sign reconciliation with Fig. 2 of `arXiv:1612.02758v1`:** Although Eq. (11) writes $V_X(r) = -(\alpha_X/r) e^{-(r/d_X)^2}$ for both $X = 5, j$ and Sec. IV.C prints $\alpha_j = 0.10 \pm 0.07$ without a minus sign (alongside the subscript typo `d_5` for `d_j`, and Eq. (17) omitting the factor of $\frac{1}{2}$ present in Eq. (14b)), **Sec. II.A** states that for $I = 0$, $V_5$ is attractive and $V_j$ is **repulsive**, and **Figure 2** (`potentials.pdf`) unambiguously plots $V_5(r) < 0$ (green) and $V_j(r) > 0$ (blue, reaching $\approx +0.099\,\mathrm{GeV}$ at $r = 0.15\,\mathrm{fm}$, matching $+(\alpha_j/r) e^{-(r/d_j)^2} = +0.0987\,\mathrm{GeV}$). Our solver therefore enforces

$$V_5(r) = -\frac{\alpha_5}{r} e^{-(r/d_5)^2} < 0, \qquad V_j(r) = +\frac{\alpha_j}{r} e^{-(r/d_j)^2} > 0,$$

and retains a diagnostic row with flipped $V_j < 0$ solely to quantify sensitivity.

**Coupled-channel bound-level counting & exact Sheet-II virtual poles:** Bound levels of the **coupled $2\times 2$** system are counted directly across $[1.25\,E_0(V_5),\, -0.02\,\mathrm{MeV}]$ via Gram-Schmidt-stabilized inward–outward $4\times 4$ RK4 Wronskian shooting with adaptive matching point $r_m = \mathrm{clamp}(1.2/\max(0.4,\kappa_1),\, 0.12,\, 2.0)\,\mathrm{fm}$ (separately from $V_5$-only counts), and independently cross-checked against an interleaved symmetric banded finite-difference matrix (`scipy.linalg.eig_banded`, matching all 8 checked cases in bound-level count, ground/excited energies to $\le 2.0\,\mathrm{MeV}$, and $P(BB^*)$ to $\le 0.002$). Unphysical Sheet-II virtual poles are searched directly on $\kappa_1 \in [0.0005, 2.5]\,\mathrm{fm}^{-1}$ ($E = -\kappa_1^2/(2\mu)$) using positive-diagonal Gram-Schmidt outward RK4 integration imposing a **growing** $BB^*$ channel ($u_1'(r_{\mathrm{end}}) - \kappa_1 u_1(r_{\mathrm{end}}) = 0$) and a **decaying** $B^*B^*$ channel ($u_2'(r_{\mathrm{end}}) + \kappa_2 u_2(r_{\mathrm{end}}) = 0$, $\kappa_2 = \sqrt{2\mu(\Delta_{B^*B} - E)}$), verified for stability under $r_{\mathrm{end}} \to r_{\mathrm{end}} + 1.0\,\mathrm{fm}$ (all reported poles shift by $< 0.007\,\mathrm{MeV}$, and $< 3\times 10^{-8}\,\mathrm{MeV}$ for $d_5 \ge 0.80\,\mathrm{fm}$):

| Case | $(\alpha_5, d_5\,[\mathrm{fm}])$ | $m_Q$ (GeV) | $N_b^{2\times 2}$ ($N_b^{V_5}$) | Coupled bound (MeV) | $\Delta E_{V_5}$ (MeV) | $P(BB^*)$ | $P(B^*B^*)$ | $r_{\mathrm{rms}}(bb)$ (fm) | $a_0$ (fm) | $r_0$ (fm) | Exact Sheet-II virt. (MeV) | ERE virt. (MeV) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| Central ($V_j>0$) | `(0.34, 0.45)` | `4.977` | `1` (`1`) | **`-52.13`** | `-71.37` | `0.626` | `0.374` | `0.395` | `+0.440` | `+0.003` | none | none |
| Diag. ($V_j<0$) | `(0.34, 0.45)` | `4.977` | `1` (`1`) | `-52.95` | `-71.37` | `0.660` | `0.340` | `0.395` | `+0.433` | `-0.050` | none | none |
| Shallow corner | `(0.31, 0.35)` | `4.977` | `1` (`1`) | `-11.18` | `-28.56` | `0.713` | `0.287` | `0.636` | `+0.851` | `+0.024` | none | none |
| Deep corner | `(0.37, 0.57)` | `4.977` | `1` (`1`) | `-96.73` | `-116.49` | `0.597` | `0.403` | `0.345` | `+0.262` | `-0.116` | none | none |
| $\alpha_j = 0$ | `(0.34, 0.45)` | `4.977` | `1` (`1`) | `-52.46` | `-71.37` | `0.640` | `0.360` | `0.395` | `+0.437` | `-0.017` | none | none |
| $m_Q = 1.6$ | `(0.34, 0.45)` | `1.600` | `0` (`0`) | unbound | `+0.84` | — | — | — | `-0.283` | `+0.439` | **`-102.61`** | `-132.58` |
| $m_Q = 3.0$ | `(0.34, 0.45)` | `3.000` | `1` (`1`) | `-0.32` | `-10.30` | `0.950` | `0.050` | `3.231` | `+6.458` | `+0.154` | none | none |
| $m_Q = 10.0$ | `(0.34, 0.45)` | `10.00` | `1` (`1`) | `-218.91` | `-237.46` | `0.544` | `0.456` | `0.188` | `-0.306` | `+2.199` | **`-7.83`** | `-6.87` |
| $m_Q = 20.0$ | `(0.34, 0.45)` | `20.00` | `2` (`2`) | **`-528.57, -48.07`** | `-529.21, -65.33` | `0.520` | `0.480` | `0.098` | `+0.311` | `+0.169` | none | none |
| $d_5 = 0.80$ | `(0.34, 0.80)` | `4.977` | `1` (`1`) | `-93.75` | `-113.68` | `0.597` | `0.403` | `0.379` | `-0.016` | `+973.2` | **`-13.82`** | `-1.01` *(invalid)* |
| $d_5 = 1.00$ | `(0.34, 1.00)` | `4.977` | **`1`** (`2`) | **`-103.17`** | `-123.19, -0.50` | `0.593` | `0.407` | `0.383` | `-1.730` | `+2.722` | **`-1.16`** | `-1.13` |

Three precise findings follow: (i) the reconciled central binding `-52.13 MeV` (corner envelope `[-96.73, -11.18] MeV`, vs. `-52.95 MeV` if $V_j$ is flipped negative) agrees within $1\sigma$ with Bicudo–Scheunert–Wagner's `-59^{+30}_{-38}\,\mathrm{MeV}$ (with $V_j$ repulsion contributing only `+0.33 MeV` centrally, though `+5.82 MeV` at the shallow corner where $\alpha_j = 0.17, d_j = 0.45\,\mathrm{fm}$ is largest); (ii) the $45\,\mathrm{MeV}$ $B^* - B$ splitting reduces central binding by `19.25 MeV` relative to $V_5$-only (`-71.37 MeV`) and shifts $P(B^*B^*)$ down to `37.4%`, while at $m_Q = 20\,\mathrm{GeV}$ the adaptive matching point cleanly recovers the expected heavy-quark limit ($P(BB^*) = 0.520$, $P(B^*B^*) = 0.480$, $r_{\mathrm{rms}} = 0.098\,\mathrm{fm}$, two coupled bound levels `-528.57, -48.07 MeV`); and (iii) **direct Sheet-II continuation is essential**: at $d_5 = 0.80\,\mathrm{fm}$, $a_0 \approx -0.016\,\mathrm{fm}$ drives a near-threshold effective-range blowup ($r_0 = 973\,\mathrm{fm}$), making the 2-parameter ERE pole (`-1.01 MeV`) spurious compared with the exact Sheet-II pole (`-13.82 MeV`), and at $d_5 = 1.00\,\mathrm{fm}$ the **coupled** system supports only **one** bound level (`-103.17 MeV`, **not** two; the `-0.50 MeV` 2nd level belongs solely to $V_5$-only) plus a Sheet-II virtual pole at `-1.16 MeV` (shift $1.5\times 10^{-10}\,\mathrm{MeV}$). *(Scope withdrawal: we explicitly **withdraw** our earlier inference that a physical near-threshold virtual state requires additional long-range dynamics. Short-range potentials can generate arbitrarily shallow bound or virtual poles near threshold crossings, and static BO omits finite-mass/light-quark dynamics, OPE, and higher thresholds; finding no virtual pole at the fixed central ETMC parameters `(0.34, 0.45)` establishes only a property of that specific parameter point.)*

### 3.2 80-dps Arb Audit of Stump (`arXiv:2611.37496v1`) Shallow Virtual State

From Stump's Eq. (6.22) (thesis p. 71), $a_0 = -1.7(8)_{\mathrm{stat}}(5)_{\mathrm{sys}}\,\mathrm{fm}$ and $r_0 = 0.4(3)_{\mathrm{stat}}(3)_{\mathrm{sys}}\,\mathrm{fm}$ with $m_B \approx 5391.5\,\mathrm{MeV}$ and $m_{B^*} \approx 5429.5\,\mathrm{MeV}$ ($\mu \approx 2705.2\,\mathrm{MeV}$), solving $(r_0/2)\kappa^2 + \kappa + 1/a_0 = 0$ in 80-dps `python-flint` Arb gives:
- $\kappa = 0.531695\,\mathrm{fm}^{-1} = 104.918\,\mathrm{MeV}$,
- $B_v = \kappa^2/(2\mu) = 2.0345\,\mathrm{MeV}$ with linear-propagated uncertainties $\sigma_{\mathrm{stat}} = 1.767\,\mathrm{MeV}$ and $\sigma_{\mathrm{sys}} = 1.124\,\mathrm{MeV}$ (matching Stump's printed `2(2)_stat(1)_sys MeV`, a $\approx 0.97\sigma$ fluctuation from threshold).
- **OPE left-hand-cut proximity:** At $m_\pi = 420\,\mathrm{MeV}$, $\kappa_{\mathrm{lhc}} = m_\pi/2 = 210\,\mathrm{MeV}$ ($E_{\mathrm{lhc}} = -8.151\,\mathrm{MeV}$), so $\kappa/\kappa_{\mathrm{lhc}} = 0.4996 < 1$ (barely inside the ERE convergence disk). At physical $m_\pi = 135\,\mathrm{MeV}$, $E_{\mathrm{lhc}} = -0.859\,\mathrm{MeV}$ and $\kappa/\kappa_{\mathrm{lhc}} = 1.554 > 1$ (outside the ERE disk).

### 3.3 Correlated Random-Effects Meta-Analysis of Identified Physical-Point Lattice QCD $T_{bb}$ Determinations (2017–2026)

We compile the **identified published physical-point extrapolated** $T_{bb}$ determinations ($n = 10$ across 5 distinct gauge-ensemble families — this is a documented literature compilation, **not** claimed to be exhaustive), explicitly including **Hudspith & Mohler 2023** (`arXiv:2303.17295v1`, Phys. Rev. D **107**, 114510, CLS $N_f=2+1$: $\Delta_{ud\bar{b}\bar{b}} = -112.0(2.7)_{\mathrm{stat}}(4.5)_\chi(11.6)_a(3.3)_{B^*-B} = -112.0(13.2)\,\mathrm{MeV}$), including the full `± 20 MeV` systematic uncertainty of **Aoki et al. HAL QCD 2023** (`arXiv:2306.03565`, Eq. `eq:bindingenergy_phys_sys`: $83.0 \pm 10.2_{\mathrm{stat}} \pm 20_{\mathrm{sys}}\,\mathrm{MeV}$, quadrature $\sigma = 22.451\,\mathrm{MeV}$), and excluding superseded or non-chiral-extrapolated analyses (listed below with primary-source reasons):

| Study | Ensemble family | Methodology | $B$ (MeV) | $\sigma_{\mathrm{stat}}$ | $\sigma_{\mathrm{sys}}$ | $\sigma_{\mathrm{tot}}$ (MeV) |
|---|---|---|---:|---:|---:|---:|
| Junnarkar+ 2019 (`1810.12285`) | `MILC-HISQ` | wall-local NRQCD | `143.0` | `34.0` | — | `34.00` |
| Leskovec+ 2019 (`1904.04197`) | `RBC/UKQCD` | asym $5\times 3$ NRQCD | `128.0` | `24.0` | `10.0` | `26.00` |
| Hudspith & Mohler 2023 (`2303.17295`) | `CLS-Nf2+1` | wall-smear $4\times 4$ NRQCD | `112.0` | `2.7` | `4.5(χ), 11.6(a), 3.3(B*-B)` | `13.15` |
| Colquhoun+ 2024 (`2407.08816`) | `PACS-CS` | box-sink NRQCD | `115.0` | `17.0` | — | `17.00` |
| Alexandrou+ 2024 (`2404.03588`) | `MILC-HISQ` | sym $5\times 5$ NRQCD | `100.0` | `10.0` | `+51/-36` (sym `43.5`) | `44.63` |
| Tripathy+ 2025 (`2503.09760`) | `MILC-HISQ` | Lüscher NRQCD | `116.0` | `+36/-30` (sym `33.0`) | — | `33.00` |
| Aoki+ HAL QCD 2023 (`2306.03565`) | `PACS-CS` | coupled HAL QCD | `83.0` | `10.2` | `20.0` | `22.45` |
| Hoffmann–Meinel 2026 (`2603.12418`) | `RBC/UKQCD` | sym $3\times 3$ NRQCD | `74.0` | `17.0` | `10.0` | `19.72` |
| Hoffmann–Meinel 2026 (`2603.12418`) | `RBC/UKQCD` | sym $3\times 3$ RHQ | `76.0` | `23.0` | — | `23.00` |
| Bicudo+ 2017 (`1612.02758`) | `ETMC-Nf2` | static $2\times 2$ BO | `59.0` | `+30/-38` (sym `34.0`) | — | `34.00` |

**Explicitly excluded studies (not in the primary `n = 10` physical-point extrapolated pool):**
- *Superseded:* Francis+ 2017 (`1607.05214`, `189(10) MeV`, PACS-CS wall-local) and Hudspith+ 2020 (`2006.14294`, $\sim 113\,\mathrm{MeV}$, single-$m_\pi \simeq 192\,\mathrm{MeV}$ prelim) — superseded by Colquhoun+ 2024 (`2407.08816`); Pflaumer+/Wagner+ 2022 proceedings (`103(8) MeV`) — superseded by Alexandrou+ 2024 (`2404.03588`).
- *Non-chiral / unextrapolated or omitted operators:* **Mohanta & Basak 2020** (`arXiv:2008.11146v2`, PRD **102**, 094516, `MILC-Asqtad` $N_f=2+1$: `189(18) MeV` finest-ensemble $3\times 3$ $\Lambda_b$-tuned GEVP, and `167(19) MeV` 3-ensemble $\mathcal{O}_D$ correlator-ratio average; note `2407.08816` p. 11 prints a typo `187(18)` while p. 2 correctly gives `189(18)` and `167(19)`) — excluded from the primary physical-point extrapolated pool because it uses fixed $am_l/am_s = 1/5$ with **no chiral extrapolation**, **no continuum extrapolation**, statistical errors only, dual $\Lambda_b$/$B$ light-quark tuning, and no nonlocal scattering operators (we report full $n = 11$ sensitivity rows for both `167(19)` and `189(18)` below!). Also excluded: Nagatsuka & Sasaki 2025 (`2507.20712`, omitted local 4-quark operators per `2603.12418` Fig. 6 caption), and finite-$m_\pi$ single-ensemble studies (`2510.17549` at $290\,\mathrm{MeV}$: `64(10)`; `2611.37496` at $420\,\mathrm{MeV}$: `53(8)`, `61(17) MeV`).

*(Shared-ensemble correlations: `2603.12418` reanalyzes the $3\times 3$ sub-blocks of `1904.04197` and shares 5/7 RBC/UKQCD ensembles across NRQCD/RHQ; `2407.08816` and `2306.03565` share PACS-CS ensembles; `1810.12285`, `2404.03588`, and `2503.09760` draw from the MILC HISQ suite; `2303.17295` (`CLS-Nf2+1`) and `1612.02758` (`ETMC-Nf2`) are distinct families.)*

**Pooled estimates (primary `n = 10`, correlated GLS, deduplicated 5-family, and `n = 11` sensitivity adding `2008.11146`):**

| Model / Sample | $n$ | FE mean (MeV) | $Q / \mathrm{dof}$ | $I^2$ | $\tau$ (MeV) | RE mean (MeV) |
|---|---:|---:|---:|---:|---:|---:|
| Primary physical-point pool ($\rho = 0$) | 10 | `101.6 ± 7.0` | `9.41 / 9 = 1.05` | `4.3%` | `4.9` | `101.4 ± 7.3` |
| GLS within-family $\rho = 0.3$ | 10 | `102.2 ± 7.9` | `11.19 / 9` | — | `10.7` | `100.9 ± 9.0` |
| GLS within-family $\rho = 0.5$ | 10 | `102.5 ± 8.3` | `14.17 / 9` | — | `15.0` | `100.3 ± 10.4` |
| GLS within-family $\rho = 0.7$ | 10 | `102.9 ± 8.5` | `21.48 / 9` | — | `19.4` | `99.7 ± 11.8` |
| Deduplicated 5-family (`HM-RHQ, Colq, Trip, HM2023, BSW`) | 5 | `104.3 ± 8.8` | `4.15 / 4 = 1.04` | `3.7%` | `4.1` | `103.9 ± 9.1` |
| Alt. 5-family (`HM-RHQ, Colq, Alex, HM2023, BSW`) | 5 | `103.2 ± 8.9` | `4.02 / 4 = 1.01` | `0.6%` | `1.7` | `103.2 ± 9.0` |
| Alt. 5-family (`HM-RHQ, HAL, Trip, HM2023, BSW`) | 5 | `97.3 ± 9.4` | `4.10 / 4 = 1.03` | `2.5%` | `3.6` | `97.0 ± 9.6` |
| Alt. 5-family (`HM-NRQCD, HAL, Alex, HM2023, BSW`) | 5 | `94.3 ± 9.2` | `4.22 / 4 = 1.05` | `5.2%` | `5.3` | `93.5 ± 9.7` |
| 4 full-QCD families (`HM-RHQ, Colq, Trip, HM2023`) | 4 | `107.5 ± 9.1` | `2.25 / 3 = 0.75` | `0.0%` | `0.0` | `107.5 ± 9.1` |
| *Sensitivity:* primary + `2008.11146` `167(19)` ($\rho = 0$) | 11 | `109.5 ± 6.6` | `19.82 / 10 = 1.98` | **`49.6%`** | `22.2` | `108.0 ± 9.9` |
| *Sensitivity:* primary + `2008.11146` `167(19)` (GLS $\rho = 0.7$) | 11 | `113.5 ± 7.7` | `30.98 / 10` | — | `24.1` | `109.5 ± 11.9` |
| *Sensitivity:* 6-family + `2008.11146` `167(19)` | 6 | `115.3 ± 8.0` | `13.13 / 5 = 2.63` | `61.9%` | `26.1` | `111.9 ± 14.0` |
| *Sensitivity:* primary + `2008.11146` `189(18)` ($\rho = 0$) | 11 | `113.2 ± 6.5` | `29.86 / 10 = 2.99` | **`66.5%`** | `31.3` | `110.2 ± 12.1` |
| *Sensitivity:* primary + `2008.11146` `189(18)` (GLS $\rho = 0.7$) | 11 | `118.5 ± 7.7` | `40.22 / 10` | — | `28.8` | `112.2 ± 13.0` |
| *Sensitivity:* 6-family + `2008.11146` `189(18)` | 6 | `120.6 ± 7.9` | `22.04 / 5 = 4.41` | `77.3%` | `37.3` | `114.8 ± 17.9` |

**Heterogeneity & descriptive subgroup summary (no causal attribution):** Within the primary $n = 10$ chiral-extrapolated pool (which now includes `Hudspith & Mohler 2023`, shifting FE from `97.5` to `101.6 MeV`), apparent heterogeneity is low at $\rho = 0$ ($Q/\mathrm{dof} = 1.05$, $I^2 = 4.3\%$, $\tau = 4.9\,\mathrm{MeV}$), **increases substantially under strong within-family correlation** ($Q = 21.48/9$, $\tau = 19.4\,\mathrm{MeV}$ at $\rho = 0.7$), and **jumps sharply to $I^2 = 49.6\%$ (`167(19)`) or $I^2 = 66.5\%$ (`189(18)`)** if the non-chiral-extrapolated `Mohanta & Basak 2020` study is included (note `2008.11146` uses local correlators without wall-source/point-sink asymmetry, yet yields the deepest binding). Descriptively within $n = 10$: (a) `wall-local / asym-5x3` (`n = 2`: `1810.12285`, `1904.04197`) vs. `improved-sink / sym / HAL / BO` (`n = 8`) gives `133.5 ± 20.7` vs. `97.5 ± 7.5 MeV` (diff `36.1 ± 22.0 MeV`, uncorrelated SE); (b) because `2303.17295` uses a **non-symmetric** `Wall-Sm` $4\times 4$ GEVP, grouping *all* non-symmetric matrices (`n = 3`) vs. symmetric/box/HAL/BO (`n = 7`) gives `118.2 ± 11.1` vs. `90.6 ± 9.1 MeV` (diff `27.6 ± 14.3 MeV`, uncorrelated SE). Because correlator methodology is confounded across studies with heavy/light actions, lattice spacings, chiral/continuum extrapolations, FV treatments, and shared `RBC/UKQCD`/`MILC-HISQ` ensembles, neither subgroup comparison isolates a causal correlator-method effect (earlier `7.96σ` split withdrawn). Hoffmann & Meinel's same-ensemble RHQ vs. NRQCD results (`76 ± 23` vs. `74 ± 17 ± 10 MeV`) differ by `2.0 MeV` (uncorrelated quadrature `30.3 MeV`, upper scale only because the cross-action covariance across 5/7 shared ensembles is unpublished).

---

## Theorem 4 — LHCb $T_{bc}$ Discovery-Potential Scaling and Exact Voigtian Tail-Loss Audit (`arXiv:2601.11986v2`)

1. **DPS cross section (Sec. II.A, p. 3):** $\frac{1}{2}\sigma_{B^\mp}\sigma_{D^\pm}/\sigma_{\mathrm{eff}} = \frac{1}{2}(86.6\pm 6.4)(834\pm 78)/15000 = 2.4075 \pm 0.2870\,\upmu\mathrm{b}$, matching the printed $(2.4 \pm 0.3)\,\upmu\mathrm{b}$.
2. **Exact 80-dps `mpmath` Voigtian ($\mathrm{BW} \otimes G$) window efficiency:** Feng, Li, and Shao (`arXiv:2601.11986v2`, Sec. II.D, p. 5) define the signal counting window as $\pm 3\sigma_{\mathrm{eff,res}}$ with $\sigma_{\mathrm{eff,res}} = \sqrt{(\Gamma/2.35)^2 + \sigma_{\mathrm{res}}^2}$ ($\sigma_{\mathrm{res}} = 6\,\mathrm{MeV}$). Because a Breit–Wigner decays algebraically rather than Gaussianly, integrating the exact Voigtian convolution over $[-3\sigma_{\mathrm{eff,res}}, +3\sigma_{\mathrm{eff,res}}]$ reveals substantial signal leakage relative to the Gaussian benchmark $\mathrm{erf}(3/\sqrt{2}) = 0.997300$:

| $\Gamma(T_{bc})$ (MeV) | $\sigma_{\mathrm{eff,res}}$ (MeV) | $\pm 3\sigma_{\mathrm{eff,res}}$ (MeV) | $\eta_{\mathrm{Voigt}}$ | Loss vs. Gaussian | $\mathcal{L}_{\min}$ penalty ($\sigma_{\mathrm{eff}}=5\text{–}30\,\mathrm{mb}$) |
|---:|---:|---:|---:|---:|---:|
| $0.5$ | $6.004$ | $\pm 18.01$ | `0.986921` | `1.04%` | `1.013–1.015×` |
| $5.0$ | $6.366$ | $\pm 19.10$ | `0.904585` | `9.30%` | `1.131–1.151×` |
| $10$ | $7.356$ | $\pm 22.07$ | `0.845893` | `15.18%` | `1.254–1.315×` |
| $40$ | $18.048$ | $\pm 54.14$ | `0.772444` | `22.55%` | `1.469–1.586×` |

In particular, the $(5\,\mathrm{mb}, 7229\,\mathrm{MeV}, 40\,\mathrm{MeV})$ benchmark in Table I increases from `66 fb^-1` to `104.7 fb^-1` when correcting for the $22.55\%$ Lorentzian tail loss outside $\pm 3\sigma_{\mathrm{eff,res}}$ (assuming the background scales identically within the fixed window).
3. **Table I–IV scaling audit:** Across the 8 finite pairs in Table II (p. 10), $\mathcal{L}_{5\sigma}/\mathcal{L}_{3\sigma}$ lies in `[2.691, 2.746]` — systematically `1.1–3.1%` below the exact fixed-$(s,b)$ scaling ratio $(5/3)^2 = 25/9 = 2.778$ (consistent with a $Z \approx 4.95$ rounding threshold, $(4.95/3)^2 = 2.7225$). Moreover, Table II's caption states that `"-"` marks entries exceeding `300 fb^-1`, yet five entries exceeding `300` are printed explicitly (`318, 335, 339, 368, 585`).

---

## Theorem 5 — Primary-Source Audit (`12` `checked_by_calculation`, `10` `manual_reading_only`, Zero Hardcoded Booleans)

Every status (`agrees` / `discrepancy`) in `data/certificates.json` (`theorem5.checked_by_calculation`) is computed dynamically from live numerical comparisons:

- **`A1` (discrepancy, card source `arXiv:2611.37496v1`, Sec. 6.5.3, p. 65):** Cites `50.9(1.1) MeV` from Hoffmann & Meinel (`arXiv:2603.12418`) as a $T_{bb}$ binding energy at $m_\pi \approx 431\,\mathrm{MeV}$. Direct arithmetic from `arXiv:2603.12418` Table IV (`C01`, $a^{-1}=1.7848\,\mathrm{GeV}$) yields $(3.0090 - 2.9805)\times 1784.8 = 50.867\,\mathrm{MeV}$ — the **$B^* - B$ hyperfine splitting** (Table V), **not** the $T_{bb}$ binding energy, which is $(5.9670 - 2.9805 - 3.0090)\times 1784.8 = -40.158\,\mathrm{MeV}$ (`-40(8) MeV` RHQ, `-39(7) MeV` NRQCD in Table VIII).
- **`A2` (discrepancy, `arXiv:2603.12418`, Sec. V, p. 9):** Cross-reference typo states that chiral/continuum extrapolations use *"results presented in Table V"* rather than **Table VIII** — directly explaining the upstream confusion caught in `A1`.
- **`A3` (discrepancy, `arXiv:1707.07666v2`, Sec. I, p. 2):** Claims $B(QQ_{\mathbf{\bar{3}}}) = \frac{1}{2} B(Q\bar{Q}_{\mathbf{1}})$ is *"exact in the one-gluon-exchange weak-coupling limit"*; exact virial scaling gives $1/4$ (Proposition 1a).
- **`A4` (agrees, `arXiv:1707.07666v2`, Tables I–III):** All three additive mass totals (`10389.4`, `3882.2`, `7133.7 MeV`) match printed values.
- **`A5` (discrepancy, `arXiv:1707.09575v2`, p. 2 below Eq. (4)):** Prints $\Delta_1 = 176.6\,\mathrm{MeV}^2$; dimensionally and numerically should be $176.62\,\mathrm{GeV}\!\cdot\!\mathrm{MeV} = 1.766\times 10^5\,\mathrm{MeV}^2$.
- **`A6` (discrepancy, `arXiv:1707.09575v2`, Table II, p. 3):** Three 1–2 MeV $\mathcal{Q}$-value mismatches (`291 vs 292`, `315 vs 317`, `347 vs 349`).
- **`A7` (discrepancy, `arXiv:1707.09575v2`, Eqs. (6)–(7), p. 2):** $\delta\mathcal{K}=0.02356\,\mathrm{GeV}^2$, `bc` (`1.88 vs 1.87`), and `bb` (`1.25 vs 1.24`) agree, but `cc` prints `2.80 MeV` instead of $\delta\mathcal{K}/(4m_c) = 3.80\,\mathrm{MeV}$ ($1.0\,\mathrm{MeV}$ arithmetic slip).
- **`A8` (agrees, card source `arXiv:2611.37496v1`, Eq. (6.22), p. 71):** 80-dps Arb confirms $B_v = 2.035\,\mathrm{MeV}$ (`stat 1.767`, `sys 1.124`), matching `2(2)_stat(1)_sys MeV`.
- **`A9` (agrees, card source `arXiv:2601.11986v2`, Sec. II.A, p. 3):** DPS cross section `2.4075 ± 0.2870 ub` matches `(2.4 ± 0.3) ub`.
- **`A10` (discrepancy, card source `arXiv:2601.11986v2`, Sec. II.D, p. 5):** Exact Voigtian integral shows `22.55%` signal loss outside $\pm 3\sigma_{\mathrm{eff,res}}$ at $\Gamma = 40\,\mathrm{MeV}, \sigma_{\mathrm{res}} = 6\,\mathrm{MeV}$.
- **`A11` (discrepancy, card source `arXiv:2601.11986v2`, Table II, p. 10):** Five values exceeding `300 fb^-1` are printed numerically despite the caption stating `"-"` denotes `> 300 fb^-1`.
- **`A12` (discrepancy, card source `arXiv:2601.11986v2`, Table II, p. 10):** $\mathcal{L}_{5\sigma}/\mathcal{L}_{3\sigma} \in [2.691, 2.746]$ vs. exact $25/9 = 2.778$ (`1.1–3.1%` systematic deficit).

Manual-reading-only items `M1`–`M10` (including `arXiv:2601.11986v2` Sec. IV p. 7 printing `0.5 nb` instead of `0.3 nb`, Table IV caption p. 11 printing `Run 4` instead of `Run 5`, `arXiv:1612.02758v1` Eq. (11)/Sec. IV.C `V_j` sign convention vs. Fig. 2, `d_5` for `d_j`, and Eq. (17) omitted `1/2`, Colquhoun+ 2024 supersession of Francis+ 2017, and Aoki+ HAL QCD `± 20 MeV` systematic error) are catalogued in `data/certificates.json` and `sources.md`.

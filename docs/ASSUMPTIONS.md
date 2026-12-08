# Documented Modeling Assumptions & Paper Gap Analysis

The source paper (`docs/Grid_Strength.pdf`) states that *"the specific IEEE bus-system designation, network modifications, solver settings and component data are not specified in the supplied numerical record"* (Section 4, p. 26). All modeling choices made to close these gaps are documented transparently below.

---

## 1. Benchmark Network & Weak POI Topology

- **Base network:** **IEEE 39-bus New England transmission system** (`pandapower.networks.case39()`, 100 MVA base, 345 kV transmission backbone, 10 synchronous generators at buses 30–39, 19 loads totaling ~6097 MW).
- **Weak POI construction:**
  - We select the northern/western weak-corridor region around **Bus 37 / Bus 25–26–28–29** (or extend Bus 29 via a dedicated radial/corridor 345 kV tie line to a new POI bus **Bus 40**, designated as the primary study POI $p^*$, with candidate multi-infeed POIs at Buses 26, 28, 29, 37, 38, and 40).
  - Specifically, creating **POI Bus 40** connected via a long transmission corridor (configurable series impedance $Z_{line}$, base $X/R \approx 10$) from Bus 29 / Bus 26 allows clean, repeatable control of baseline $Z_{th,p}$ while embedding the POI inside the full 39-bus meshed AC power-flow and fault-level network.
  - **Rationale:** Using `case39` provides realistic multi-machine interactions, multiple candidate POIs for Stage I screening ($\mathcal{P}$ and $\mathcal{P}_{weak}$), and multi-infeed coupling for WSCR, while the corridor to Bus 40 directly reproduces weak-POI voltage rise and fault-level degradation.

## 2. IRES Penetration Scaling & Synchronous Displacement (Cases C1–C6)

- **Mechanism (Table 6):** IRES penetration $\rho_R \in \{25\%, 50\%, 75\%, 90\%\}$ is realized by:
  1. De-committing synchronous generators progressively (starting from distant/high-dispatch units and units adjacent to the weak corridor, keeping Bus 31 slack/reference and remaining SGs online down to the target synchronous share $1 - \rho_R$), which removes their subtransient admittances $1/(j X''_{d,g})$ from the short-circuit admittance matrix $\mathbf{Y}_{sc}$.
  2. Shifting active power dispatch from displaced SGs to the aggregated IBR plant at the study POI ($S_{R,p^*} = 800\text{ MVA}$ base rating) and secondary system IBR plants at candidate POIs so total generation balances system load + losses while $\rho_R$ matches the target penetration.
- **Note on Paper's Table 7 AFL/SCR Inconsistency:**
  - In Table 7, the reported pairs $(AFL, SCR)$ are:
    - C1: $5.80\text{ GVA} / 7.25 \Rightarrow S_R = 800\text{ MVA}$
    - C2: $4.10\text{ GVA} / 4.10 \Rightarrow S_R = 1000\text{ MVA}$
    - C3: $2.35\text{ GVA} / 2.14 \Rightarrow S_R = 1098\text{ MVA}$
    - C4: $1.45\text{ GVA} / 1.81 \Rightarrow S_R = 801\text{ MVA}$
    - C5: $2.65\text{ GVA} / 3.31 \Rightarrow S_R = 801\text{ MVA}$
    - C6: $2.90\text{ GVA} / 3.63 \Rightarrow S_R = 799\text{ MVA}$
  - **Assumption:** Per Eq. (11), the denominator of SCR is the fixed connected IRES apparent-power rating $S_{R,p}$. We keep a **constant rating $S_{R,p^*} = 800\text{ MVA}$** across C1–C6 (calibrated around 800 MVA) rather than artificially changing converter MVA rating mid-sweep in C2/C3, and explicitly report the resulting C2/C3 SCR difference in `reports/reproduction_report.md`.
- **POI Voltage Rise Behavior (Fig. 4 & Table 7):**
  - Under weak GFL operation (C1 → C4), the IRES injects active power at near-unity/fixed power factor (or limited reactive absorption capability) over a high-$X_{th}$ corridor without local voltage regulation, causing $|V_p|$ to rise from ~1.012 pu (C1) to ~1.108 pu (C4). Adding SynCon (C5) absorbs reactive power / regulates POI voltage via AVR, pulling $|V_p|$ down toward ~1.054 pu, and GFM voltage control (C6) pulls it further toward ~1.039 pu.

## 3. Short-Circuit & Effective SCR Computation

- **Positive-sequence Thevenin network ($\mathbf{Y}_{red}$):**
  - Constructed from the 39-bus branch/transformer admittance matrix plus shunt subtransient admittances $y''_g = 1/(r_{a,g} + j X''_{d,g})$ of all *online* synchronous generators (and online SynCons when present), plus constant-impedance load equivalents.
  - $Z_{th,p} = [\mathbf{Y}_{sc}^{-1}]_{pp}$, giving $AFL_p = S_{base} \cdot |V_p|^2 / |Z_{th,p}|$.
  - Cross-checked against `pandapower.shortcircuit.calc_sc(..., case="max", ip=False)` (IEC 60909).
- **SynCon Fault-Level Contribution (Eqs. 29–30, 68):**
  - Both the **exact network-recomputed $S_{SC,p}^{eff}$** (adding the SynCon's subtransient admittance $1/(j X''_{d,c})$ at its bus in $\mathbf{Y}_{sc}$) and the **additive approximation** $S_{SC,p}^0 + \kappa_{pc} S_{SC,c}^{Syn}$ are computed and reported. The primary pipeline uses the exact network recomputation because fault-level additions through meshed impedances are not strictly linear.

## 4. Dynamic DAE Component Models (Phase 2)

Because the paper gives the DAE abstraction (Eqs. 17–35) without listing numerical converter/machine parameters, we use standard IEEE/literature parameters (aligned with Table 11 ranges):

- **Network Dynamic Reduction:** The 39-bus system outside the POI region (POI bus, converter, LCL+transformer, SynCon, and local corridor) is reduced via Kron/Ward reduction to a dynamic equivalent retaining the aggregated synchronous-machine equivalent (2-axis SG with IEEE Type-I / ST1A AVR and PSS, scaled in inertia $H_{eq}$ and impedance $Z_{th}$ according to the online SG set from the 39-bus operating point).
- **GFL Converter State-Space / DAE:**
  - SRF-PLL: 2nd-order PI loop tracking $v_q \to 0$ with bandwidth $\omega_{PLL} = 2\pi f_{PLL}$ ($f_{PLL} \in [5, 25]\text{ Hz}$, base 20 Hz, damping $\zeta_{PLL}=0.707$).
  - Inner $dq$ current controllers: PI regulators ($k_{pi}, k_{ii}$) with current limit $I_{\max} = 1.15\text{ pu}$ (soft saturation in nonlinear simulation).
  - Outer $P/Q$ (or $V_{dc}/Q$) controllers: PI loops regulating active power / DC-link voltage $V_{dc}$ ($C_{dc}$) and reactive power / terminal voltage droop.
  - LCL filter + step-up transformer ($R_f, L_f, C_f, L_t$).
  - Cyber/control delay $\tau_d \in [10, 150]\text{ ms}$ modeled via 2nd-order Padé approximation in the linearized/state-space model and transport/filter lag in time-domain ODE.
- **GFM Converter (VSG / Droop):**
  - Virtual synchronous generator swing equation ($H_v$, virtual damping $D_v \in [0.1, 1.2]\text{ pu}$), inner voltage & current cascade, and virtual impedance ($R_v + j X_v$) to ensure current-limited grid-forming voltage-source behavior.
  - **Hybrid mode:** Blended GFL + GFM parallel share $\eta_{GFM} \in (0, 1)$ (default 0.5) at the same POI.
- **Synchronous Condenser (SynCon):**
  - Subtransient reactance $X''_{d,c} \approx 0.16\text{ pu}$ on SynCon MVA base ($S_{SC,nom} \in [0, 350]\text{ Mvar}$), inertia $H_{SC} \approx 1.5\text{ s}$, damping $D_{SC} \approx 2.0\text{ pu}$, transient reactance $X'_d \approx 0.28\text{ pu}$, $T'_{d0} \approx 5.0\text{ s}$, fast AVR (ST1A-like) + optional PSS.
- **Linearization, $H_2$ Norm, and $dq$ Impedance:**
  - Central finite differences on $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \mathbf{y}(\mathbf{x},\mathbf{u},\mathbf{d}), \mathbf{u}, \mathbf{d})$ at the PF equilibrium.
  - **Disturbance & output scaling for $\|\mathbf{G}_{zd}\|_2$:** Fixed across all cases: $\mathbf{d} = [\Delta P_{IBR}, \Delta P_{load}, \Delta \theta_{PLL,noise}]^T$ with fixed diagonal scaling matrix $\mathbf{W}_d$; $\mathbf{z} = [\Delta |V_p|, \Delta f_p / f_0]^T$ with fixed $\mathbf{W}_z$. If $\max_k \text{Re}(\lambda_k) \ge 0$, `is_stable = False` and $\|\mathbf{G}_{zd}\|_2$ is flagged as `inf` / unstable (never assigned a finite score).
  - **$dq$ Impedance Scan:** Frequency sweep $f \in [0.5, 100]\text{ Hz}$ (log-spaced, 120 points). Grid impedance $\mathbf{Z}_g^{dq}(s)$ includes the reduced corridor + online SG/SynCon parallel impedance in the $dq$ frame; converter impedance $\mathbf{Z}_c^{dq}(s)$ is extracted directly from the linearized converter small-signal model $\Delta \mathbf{v}_{dq}(s) = -\mathbf{Z}_c^{dq}(s)\Delta \mathbf{i}_{dq}(s)$. Generalized Nyquist checks open-loop RHP poles of $\mathbf{L}_p(s)$ plus net clockwise encirclements of $(-1, j0)$ by $\det(\mathbf{I}+\mathbf{L}_p(j\omega))$.

## 5. Independent Reference Labeling Criteria (Phase 3)

Ground-truth stability labels for the 5000 scenarios are computed **exclusively from nonlinear time-domain simulation** (`scipy.integrate.solve_ivp` with `Radau`/`BDF` stiff solver) under three standardized disturbances: (a) 10% IBR active-power step, (b) 100 ms bolted 3-phase fault at POI bus with fault clearing, and (c) 10% local load step. **No ASC–DGSI formula or individual layer is ever read during labeling.**

Physical metrics measured on the post-disturbance waveforms ($t \in [0, 5.0]\text{ s}$):
1. **Voltage excursion & settling:** peak $|\Delta V_p|$, post-fault steady-state band violation ($|V_p| \notin [0.90, 1.10]\text{ pu}$), and 2% settling time $T_{settle,V}$.
2. **Frequency excursion & RoCoF:** nadir/zenith $|\Delta f|_{\max}$ and peak $|df/dt|$ (RoCoF).
3. **Observed waveform damping ($\zeta_{obs}$):** Prony / log-decrement damping of post-fault voltage/angle oscillations.
4. **Converter current saturation duration ($T_{sat}$)** and **loss of synchronism / PLL divergence** ($|\Delta \delta_{PLL}| > 90^\circ$ or voltage collapse).

Exact numeric boundaries for `Secure`, `Acceptable`, `Marginal`, and `Critical` are stored in `config/labels.yaml` (calibrated so that physical stability boundaries align with standard grid-code criteria: e.g., Secure = no limit violations, $\zeta_{obs} \ge 0.08$, $T_{settle} \le 1.5\text{ s}$, $|\Delta f| \le 0.25\text{ Hz}$; Critical = divergence/PLL loss, sustained oscillation $\zeta_{obs} < 0.03$, persistent voltage violation, or prolonged saturation).

## 6. Normalization Bounds, Sub-Weights, and Layer Weights (Phase 4 & 7)

- **Normalization Bounds $(x_{\min}, x_{\max})$:** Fixed globally across all scenarios and cases C1–C6, derived initially by least-squares matching against the Table 7 raw $\to$ layer pairs (e.g., $\zeta_{\min}: 0.124 \to 0.91$, $0.031 \to 0.22$) and refined during training-split calibration.
- **Layer Weights $\mathbf{w}$:**
  - The paper notes that its equal-weight audit ($w_k = 1/8$) gives $0.774, 0.641, 0.421, 0.244, 0.568, 0.700$ while the paper's reported aggregates are $0.77, 0.64, 0.42, 0.27, 0.58, 0.72$.
  - We implement and report all three schemes:
    1. **Equal weights** ($w_k = 1/8$).
    2. **Entropy / AHP weights** (data-driven Shannon entropy combined with engineering AHP prior).
    3. **Calibrated (fitted) weights** ($w_k \ge 0$, $\sum w_k = 1$) fitted on the training split of the 5000 scenarios against the independent time-domain labels (headline results use the calibrated weights, with equal-weight and entropy/AHP comparisons shown alongside).
- **Cyber-Control Index ($CSI_p$) Factors:**
  - $\omega_{g,p} = 2\pi \cdot 50\text{ Hz}$ (or $60\text{ Hz}$ per IEEE 39-bus; normalized ratio $\omega_{PLL}/\omega_g$ is frequency-base invariant if $\omega_g = 2\pi f_{nom}$ — we use $60\text{ Hz}$ for IEEE 39-bus New England and document the PLL Hz ratio), $\tau_d^{\max} = 150\text{ ms}$, $\psi_{GFM} > \psi_{HYB} > \psi_{GFL}$, and $\Psi_{dq,p} = \mathcal{N}^-(|\delta_{PLL,0} - \delta_{p,0}|)$ from steady-state $dq$ frame misalignment.

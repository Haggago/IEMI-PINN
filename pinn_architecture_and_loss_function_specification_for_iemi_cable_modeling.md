# Physics-Informed Neural Network (PINN) Architecture and Loss-Function Specification for Intentional Electromagnetic Interference (IEMI) Cable Modeling

## Executive Summary
This report provides a technical specification for implementing Physics-Informed Neural Networks (PINNs) to model cable coupling under intentional electromagnetic interference (IEMI). It builds on worst-case wideband radiated IEMI analysis for unshielded and shielded cables (Liang et al., 2019) [[26]](#ref-26) and aligns with established physics-informed machine learning practices [[1]](#ref-1), [[2]](#ref-2), [[5]](#ref-5), [[24]](#ref-24).

To capture the complex, wideband behavior of high-power electromagnetic (HPEM) pulses, the proposed architecture goes beyond standard multi-layer perceptrons (MLPs) by incorporating multi-branch designs [[5]](#ref-5), [[15]](#ref-15) and hybrid operators [[20]](#ref-20), [[26]](#ref-26). The loss function combines residuals from Telegrapher’s equations and Maxwell’s equations [[17]](#ref-17), [[18]](#ref-18), [[24]](#ref-24) with boundary constraints for terminal impedances and shielding effectiveness [[23]](#ref-23). This framework supports statistical susceptibility assessments by generating cumulative distribution functions (CDFs) for induced terminal voltages in critical-infrastructure EMC risk analysis.

## Table of Contents
- [1. Introduction](#1-introduction)
- [2. Physical Problem Definition: The IEMI Cable Model](#2-physical-problem-definition-the-iemi-cable-model)
  - [2.1. Governing Equations](#21-governing-equations)
  - [2.2. Uncertainty and Statistics](#22-uncertainty-and-statistics)
- [3. PINN Architecture Specification](#3-pinn-architecture-specification)
  - [3.1. Layer Topology and Neurons](#31-layer-topology-and-neurons)
  - [3.2. Activation Functions and Initialization](#32-activation-functions-and-initialization)
  - [3.3. Multi-Branch and Operator Variants](#33-multi-branch-and-operator-variants)
- [4. Loss Function Specification](#4-loss-function-specification)
  - [4.1. PDE Residuals (Telegrapher and Maxwell)](#41-pde-residuals-telegrapher-and-maxwell)
  - [4.2. Boundary and Interface Constraints](#42-boundary-and-interface-constraints)
  - [4.3. Data-Driven Components and Weighting Schemes](#43-data-driven-components-and-weighting-schemes)
- [5. Comparative Analysis of Architectures](#5-comparative-analysis-of-architectures)
- [6. Implementation Workflow and Gaps](#6-implementation-workflow-and-gaps)
- [7. Conclusion](#7-conclusion)
- [References](#references)

---

## 1. Introduction
Intentional Electromagnetic Interference (IEMI) poses a serious threat to information technology and critical infrastructure by radiating high-power electromagnetic (HPEM) pulses toward victim systems [[26]](#ref-26). In electromagnetic compatibility (EMC), a core challenge is predicting disturbances induced along cable harnesses, which serve as primary coupling paths for external fields. Conventional numerical solvers—such as the Finite-Difference Time-Domain (FDTD) method and the Method of Moments (MoM)—become computationally expensive when running large-scale statistical analyses over uncertain parameters such as incidence angle and wave polarization [[26]](#ref-26).

Physics-Informed Neural Networks (PINNs) offer a high-fidelity surrogate modeling alternative by embedding governing physical laws directly into training [[8]](#ref-8). Minimizing residuals of electromagnetic partial differential equations (PDEs) preserves physical consistency even when labeled data is scarce [[11]](#ref-11). This report specifies an implementation-ready PINN framework for cable coupling, separating established findings in the literature from adaptations needed for IEMI susceptibility analysis.

## 2. Physical Problem Definition: The IEMI Cable Model
The primary target metric is the worst-case peak voltage in the time-domain waveform induced at a cable-harness terminal by an HPEM pulse [[26]](#ref-26). The model considers unshielded or shielded cables of length $L$ at height $h$ above a ground plane, terminated with impedances $Z_1$ and $Z_2$.

### 2.1. Governing Equations
Field-to-wire formulations—such as the Agrawal, Taylor, and Rachidi models—extend Telegrapher’s equations to account for external incident fields [[24]](#ref-24), [[25]](#ref-25). For a single-wire line in the frequency domain, the induced voltage $V(x, \omega)$ and current $I(x, \omega)$ satisfy:

$$
\frac{dV(x, \omega)}{dx} + j\omega L' I(x, \omega) = E_x^i(x, \omega)
$$

$$
\frac{dI(x, \omega)}{dx} + j\omega C' V(x, \omega) = -j\omega C' \int E_z^i \, dz
$$

where $L'$ and $C'$ are per-unit-length inductance and capacitance, and $E^i$ is the incident HPEM field [[26]](#ref-26). The PINN learns the mapping from input parameters (spatial position, time or frequency, and field configuration) to these electromagnetic quantities.

### 2.2. Uncertainty and Statistics
Wave incidence angles $(\theta, \phi)$ and polarization $(\alpha)$ are modeled as random variables [[26]](#ref-26). Acting as a fast surrogate, the PINN generates the cumulative distribution function (CDF) of peak terminal voltage $V_{\text{peak}}$ across these uncertain inputs.

## 3. PINN Architecture Specification
While standard MLPs can model simple geometries, complex EMI problems generally require specialized architectures [[5]](#ref-5), [[7]](#ref-7).

### 3.1. Layer Topology and Neurons
For high-fidelity electromagnetic field approximation, Zhang [[5]](#ref-5) uses a multi-branch architecture with 12 hidden layers and 512 neurons per layer. Shallower networks can be sufficient for lower-dimensional or simpler problems: Barmada et al. [[12]](#ref-12) used 5 hidden layers of 15 neurons each for 2D Poisson problems, and Qian and Kheir [[9]](#ref-9) reported effective MLP EMI baselines with 2 hidden layers of 32 neurons.

**Baseline specification for cable IEMI:**
- **Inputs:** Spatial coordinate $x \in [0, L]$, time $t$ or angular frequency $\omega$, and configuration parameters $(h, \theta, \phi, \alpha)$.
- **Outputs:** Complex terminal voltage $\hat{V}$ and current $\hat{I}$ [[24]](#ref-24), or field components $(E_x, E_y, E_z, H_x, H_y, H_z)$ [[5]](#ref-5).
- **Depth:** 6–10 hidden layers.
- **Width:** 128–256 neurons per layer to resolve multi-scale frequency content in wideband pulses.

### 3.2. Activation Functions and Initialization
Activation smoothness matters because computing higher-order derivatives via automatic differentiation requires non-vanishing higher derivatives:
- **Tanh:** Commonly chosen for smooth field gradients [[7]](#ref-7), [[9]](#ref-9).
- **Modified ELU:** Used by Zhang [[5]](#ref-5) for high-fidelity electronic design automation (EDA) tasks.
- **SiLU:** Used by Fernandez [[15]](#ref-15) within multi-fidelity networks.
- **Initialization:** Glorot (Xavier) uniform initialization is standard practice [[7]](#ref-7).

### 3.3. Multi-Branch and Operator Variants
- **Multi-Branch PINNs:** Separate spatial and parametric inputs [[5]](#ref-5) or fuse low- and high-fidelity data streams [[15]](#ref-15). Jamshidi [[24]](#ref-24) uses an augmented parametric structure to incorporate environmental factors such as temperature and line sag.
- **Kolmogorov–Arnold Networks (KANs):** Place learnable activation functions on edges rather than fixed activations on nodes, offering stronger interpretability and faster convergence on selected Laplace and Helmholtz benchmarks [[4]](#ref-4), [[9]](#ref-9), [[16]](#ref-16).
- **Fourier Neural Operators (FNOs):** Learn mappings between function spaces, improving generalization across untrained wavelengths or pulse waveforms in broadband scattering and antenna problems [[20]](#ref-20), [[26]](#ref-26).

## 4. Loss Function Specification
The total training objective $\mathcal{L}_{\text{total}}$ combines physics, boundary, data, and regularization terms:

$$
\mathcal{L}_{\text{total}} = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{Data}} \mathcal{L}_{\text{Data}} + \lambda_{\text{Reg}} \mathcal{L}_{\text{Reg}}
$$

### 4.1. PDE Residuals (Telegrapher and Maxwell)
The PINN enforces governing physics by penalizing equation residuals across collocation points:
- **Maxwell’s Equations:** Full-wave formulations penalize residuals of Faraday’s law, Ampere’s law, and divergence constraints [[5]](#ref-5), [[18]](#ref-18). Kalala et al. [[6]](#ref-6) compute curls via Jacobian matrices in heterogeneous media.
- **Telegrapher’s Equations:** Transmission-line models penalize residuals of the Telegrapher PDEs [[17]](#ref-17), [[24]](#ref-24), [[25]](#ref-25).
- **Field-to-Wire Forcing:** IEMI coupling enters directly through external incident-field source terms such as $E_x^i(x, t)$ in the Telegrapher residuals [[26]](#ref-26).

### 4.2. Boundary and Interface Constraints
- **Terminal Impedances:** Enforce terminal relationships $V(0) = -I(0)Z_1$ and $V(L) = I(L)Z_2$ [[25]](#ref-25).
- **Shielding Effectiveness:** For shielded cables, couple external shield currents to internal conductors using the transfer impedance $Z_t$ relation [[26]](#ref-26).
- **Absorbing Boundaries:** Apply Silver–Müller conditions [[6]](#ref-6) or perfectly matched layers (PMLs) [[3]](#ref-3) to suppress artificial reflections at truncated domain boundaries.

### 4.3. Data-Driven Components and Weighting Schemes
PINNs can train purely from physics [[3]](#ref-3), or combine physics residuals with MoM, FDTD, or measurement data to speed up convergence [[2]](#ref-2).
- **Adaptive Weighting:** Use dynamic weight updates [[7]](#ref-7), [[10]](#ref-10) or hypernetwork-generated weights [[19]](#ref-19) to balance PDE and boundary loss terms that differ in scale.
- **Learning Rate Annealing:** Apply scheduled learning rate decay (for example, reducing by 30% every 1,000 epochs) to stabilize convergence [[3]](#ref-3).

## 5. Comparative Analysis of Architectures
A summary comparison across candidate architectures from the literature [[9]](#ref-9), [[20]](#ref-20), [[26]](#ref-26):

| Architecture | Strengths in EMI / Cable Modeling | Limitations |
| :--- | :--- | :--- |
| **Standard MLP** | Straightforward to implement; fast for 1D coupling [[7]](#ref-7), [[21]](#ref-21). | Struggles with high-frequency oscillations and multi-scale pulses. |
| **KAN** | Higher interpretability; potentially fewer parameters [[4]](#ref-4), [[16]](#ref-16). | Newer approach with less mature tooling and libraries. |
| **FNO / UFNO** | Strong on broadband spectra and global field patterns [[22]](#ref-22), [[26]](#ref-26). | Depends on regular/fixed-grid discretization for FFT layers. |
| **Multi-Branch** | Separates geometry/parameters from physics; handles heterogeneous media [[5]](#ref-5), [[14]](#ref-14). | Higher architectural complexity and tuning overhead. |

## 6. Implementation Workflow and Gaps
A practical workflow for building and validating the IEMI cable PINN:
1. **Source-Term Pre-Computation:** Compute incident fields $E^i(x, t)$ across sampled $(\theta, \phi, \alpha)$ configurations using plane-wave theory [[26]](#ref-26).
2. **Coordinate Normalization:** Normalize coordinates (such as $x \in [0, 1]$ and $t \in [0, 1]$) to improve numerical conditioning during training.
3. **Curriculum / Homotopy Training:** Start with lower-frequency regimes or apply homotopy continuation [[17]](#ref-17) to reduce convergence to poor local minima at higher frequencies.
4. **Validation:** Benchmark PINN-derived CDFs against Monte Carlo MoM reference results from Liang et al. (2019) [[26]](#ref-26).

### Open Challenges and Research Gaps
- **Discontinuous Media:** Modeling abrupt transitions in cable height, geometry, or termination impedance remains challenging for a single monolithic PINN [[13]](#ref-13).
- **High-Q Resonances:** Capturing sharp, high-quality-factor resonances in cable or antenna structures remains difficult without specialized frequency or domain handling [[20]](#ref-20).

## 7. Conclusion
Modeling cable coupling under IEMI requires physics-constrained architectures rather than generic baselines. Incorporating field-to-wire source terms into Telegrapher-based PINNs—paired with multi-branch, operator, or KAN designs and balanced loss weighting—provides a promising path to fast statistical EMC risk evaluation and worst-case terminal voltage CDF estimation.

## References
- <a id="ref-1"></a>**[1]** S.-X. Yan, X. Zhang, and C.-Y. Wang, “Efficient Physics-Informed Surrogate Modeling for Microwave Component,” vol. Volume1, pp. 1–3, May 2026, doi: `10.1109/iws69027.2026.11674704`.
- <a id="ref-2"></a>**[2]** S. Wang, G. Zeng, Y. Qian, J. Liu, B. Huang, and Z. Zhang, “Physics-Informed Neural Network-Based Prediction of Electromagnetic Radiation in Electric Servo Systems,” pp. 131–135, Dec. 2025, doi: `10.1109/icsge68440.2025.11441823`.
- <a id="ref-3"></a>**[3]** Alelaimat, “Predicting nonlinear optical scattering with physics-driven neural networks,” Aug. 2022, doi: `10.48550/arxiv.2208.05793`.
- <a id="ref-4"></a>**[4]** P. N. Kalala, C. T. Sony, and R. N. Kumbwa, “Physics-Informed Neural Networks (PINNs) for Solving Maxwell’s Equations in Heterogeneous Media with Absorbing Sources and Boundaries,” *Engineering and Technology Journal*, vol. 11, no. 05, May 2026, doi: `10.47191/etj/v11i05.21`.
- <a id="ref-5"></a>**[5]** Z. Huang, Y. Tian, J.-W. Zhang, and N. C. Panoiu, “Physics-Informed Neural Networks for 2D Plane Wave Scattering in Arbitrary Dielectric Structures,” July 2026, doi: `10.48550/arxiv.2607.27349`.
- <a id="ref-6"></a>**[6]** K. Qian and M. Kheir, “Investigating KAN-Based Physics-Informed Neural Networks for EMI/EMC Simulations,” May 2024, doi: `10.48550/arxiv.2405.11383`.
- <a id="ref-7"></a>**[7]** S. Lynch et al., “Physics-Guided Hierarchical Neural Networks for Maxwell’s Equations in Plasmonic Metamaterials,” *ACS Photonics*, July 2025, doi: `10.1021/acsphotonics.5c00552`.
- <a id="ref-8"></a>**[8]** Z. H. Lin, “Physics-Informed Neural Networks for Solving VLF Scattering of Receiving Antennas in the Anisotropic Ionosphere,” pp. 1–5, Nov. 2025, doi: `10.23919/piers-fall62445.2025.11394134`.
- <a id="ref-9"></a>**[9]** S. Barmada, P. D. Barba, A. Formisano, M. E. Mognaschi, and M. Tucci, “Physics-informed Neural Networks for the Resolution of Analysis Problems in Electromagnetics,” *Applied Computational Electromagnetics Society Journal*, pp. 841–848, Mar. 2024, doi: `10.13052/2023.aces.j.381102`.
- <a id="ref-10"></a>**[10]** M. Nohra and S. Dufour, “Approximating electromagnetic fields in discontinuous media using a single physics-informed neural network,” July 2024, doi: `10.48550/arxiv.2407.20833`.
- <a id="ref-11"></a>**[11]** B. Wu and X. Sheng, “A Physics-Informed Dual-Branch Neural Network for Scattering from 3D Dielectric Objects,” *IEEE Transactions on Antennas and Propagation*, doi: `10.1109/tap.2025.3635424`.
- <a id="ref-12"></a>**[12]** L. Fernandez, “Multi-Fidelity Physics-Informed Neural Networks for Fast Electromagnetic Simulation of RF Integrated-Circuit Passives,” *Journal of computing and electronic information management*, vol. 22, no. 1, pp. 19–24, July 2026, doi: `10.54097/q4brzy12`.
- <a id="ref-13"></a>**[13]** M. Kheir, Kun-qian, T. Ebel, M. Kheir, Kun-qian, and T. Ebel, “Modular Meshless Electromagnetic Simulation Using KAN-Based Physics-Informed Neural Networks,” *IEEE journal on multiscale and multiphysics computational techniques*, vol. 10, pp. 452–458, Jan. 2025, doi: `10.1109/jmmct.2025.3618590`.
- <a id="ref-14"></a>**[14]** A. Verma, D. Basu, A. Dasgupta, and S. Roy, “Efficient Stochastic Modeling of Distributed Transmission Line Networks Using Homotopy Assisted Physics Informed Neural Networks,” vol. 1, pp. 1–4, June 2026, doi: `10.1109/spi68887.2026.11594792`.
- <a id="ref-15"></a>**[15]** H. Zhang, “Physics-Informed Neural Networks for High-Fidelity Electromagnetic Field Approximation in VLSI and RF EDA Applications,” *Journal of computing and electronic information management*, vol. 18, no. 2, pp. 38–46, Sept. 2025, doi: `10.54097/5eqd7y93`.
- <a id="ref-16"></a>**[16]** C.-A. Sun, Z. Gao, Q. Wang, Z. Ma, Z. Liu, and L. Zhao, “Hypernetwork-Weighted Physics-Informed Neural Network for Virtual Sensing of Transient Electromagnetic Interference,” *IEEE sensors journal*, Jan. 2026, doi: `10.1109/jsen.2026.3727224`.
- <a id="ref-17"></a>**[17]** J. Bai, Q. Niu, S. Wang, Z. Xia, and 常胜江 Shengjiang Chang, “Physics-Inspired Fourier Neural Operator for Multifidelity Antenna Modeling,” *IEEE Antennas and Wireless Propagation Letters*, Jan. 2026, doi: `10.1109/lawp.2026.3727466`.
- <a id="ref-18"></a>**[18]** B. Kumaraswamy, “AI-Driven Signal Integrity and Electromagnetic Interference Prediction Using Physics-Informed Neural Networks and Explainable Edge Intelligence”, [Online]. Available: https://jidmis.org/index.php/jidmis/article/view/4812
- <a id="ref-19"></a>**[19]** Z. Wang, L. Zheng, Y. Shi, and K. Huang, “Rethinking channel estimation for fluid antenna systems: A physics-informed operator learning”, [Online]. Available: https://ieeexplore.ieee.org/abstract/document/11775035/
- <a id="ref-20"></a>**[20]** B. Goshu, “Predictive Shielding: A Machine Learning Framework for EMI Mitigation in High-speed PCB Design”, [Online]. Available: https://www.researchgate.net/profile/Belay-Goshu/publication/404376026_Predictive_Shielding_A_Machine_Learning_Framework_for_EMI_Mitigation_in_High-speed_PCB_Design/links/69f5e127a18fd41a39ee2682/Predictive-Shielding-A-Machine-Learning-Framework_for_EMI_Mitigation_in_High-speed_PCB_Design.pdf
- <a id="ref-21"></a>**[21]** M. B. Jamshidi, “A Physics-Informed Neural Network Framework for Lossy Telegrapher Equations with a Formulated Multi-Physics Environmental Extension,” *Computation (Basel)*, vol. 14, no. 9, pp. 208–208, Sept. 2026, doi: `10.3390/computation14090208`.
- <a id="ref-22"></a>**[22]** X. Su, “Physics-Informed Spatiotemporal Deep Learning for Cable Fault Detection and Localization in Smart Power Grids,” *Eksploatacja I Niezawodnosc-maintenance and Reliability*, Aug. 2026, doi: `10.17531/ein/225297`.
- <a id="ref-23"></a>**[23]** X. Jian et al., “Learning Function-to-Function Mappings: A Fourier Neural Operator for Next-Generation MIMO Systems,” Oct. 2025, doi: `10.48550/arxiv.2510.04664`.
- <a id="ref-24"></a>**[24]** M. N. Salem et al., “Physics-Informed Neural Networks for Solving Maxwell’s Equations in Electromagnetic Wave Propagation,” *Academia Open*, Nov. 2025, doi: `10.21070/acopen.10.2025.12939`.
- <a id="ref-25"></a>**[25]** M. Chen et al., “WaveY-Net: physics-augmented deep-learning for high-speed electromagnetic simulation and optimization,” vol. 12011, pp. 120110C-120110C, Mar. 2022, doi: `10.1117/12.2612418`.
- <a id="ref-26"></a>**[26]** T. Liang, G. Spadacini, F. Grassi, and S. A. Pignari, “Worst-Case Wideband Radiated IEMI for Unshielded and Shielded Cables: A Statistical Analysis of the Main Influencing Parameters,” *IEEE Transactions on Electromagnetic Compatibility*, vol. 61, no. 4, pp. 1244–1252, Aug. 2019, doi: `10.1109/TEMC.2019.2909824`.
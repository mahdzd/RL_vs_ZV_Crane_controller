# D-053 R1: does a time-only agent shape an unshaped command?

Base: unshaped trapezoid stretched to 8.5 s (2.38 deg, zero at 0.87 omega_n); target: ZV-shaped base (0.068 deg, zero at 1.006 omega_n). Achieved acceleration includes the brake impulse. Normalized L2 distance to each base.

| seed | primary | residual_deg | zero | zero_within_5pct | zero_order | band | L2_to_unshaped | L2_to_ZV | corr_unshaped | corr_ZV | closer_to_ZV | res_L0.8 | res_L0.9 | res_L1.1 | res_L1.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | no | 2.314 | 0.873 | no | 0.973 | 0.046 | 0.244 | 0.688 | 0.971 | 0.744 | no | 2.945 | 2.715 | 1.829 | 1.327 |
| 1 | no | 2.314 | 0.873 | no | 0.972 | 0.046 | 0.248 | 0.688 | 0.970 | 0.744 | no | 2.942 | 2.713 | 1.830 | 1.328 |
| 2 | no | 2.322 | 0.873 | no | 0.972 | 0.046 | 0.225 | 0.684 | 0.975 | 0.747 | no | 2.950 | 2.721 | 1.839 | 1.337 |
| 3 | no | 2.330 | 0.872 | no | 0.973 | 0.046 | 0.205 | 0.680 | 0.979 | 0.749 | no | 2.958 | 2.729 | 1.846 | 1.344 |
| 5 | no | 2.312 | 0.873 | no | 0.973 | 0.046 | 0.249 | 0.689 | 0.969 | 0.743 | no | 2.944 | 2.713 | 1.827 | 1.325 |
| 6 | no | 2.334 | 0.872 | no | 0.973 | 0.046 | 0.186 | 0.677 | 0.983 | 0.751 | no | 2.961 | 2.732 | 1.850 | 1.347 |
| 7 | no | 2.334 | 0.871 | no | 0.972 | 0.046 | 0.194 | 0.678 | 0.981 | 0.750 | no | 2.958 | 2.731 | 1.852 | 1.350 |
| 8 | no | 2.307 | 0.873 | no | 0.973 | 0.046 | 0.263 | 0.692 | 0.966 | 0.741 | no | 2.941 | 2.708 | 1.821 | 1.319 |
| 9 | no | 2.312 | 0.873 | no | 0.973 | 0.046 | 0.248 | 0.688 | 0.970 | 0.744 | no | 2.944 | 2.713 | 1.827 | 1.325 |

Rule 'RL learned to shape the unshaped command' (successful seeds with a zero within +-5 % of omega_n and closer to the ZV-shaped base): **0 of 0 successful seeds**.

Figures: `r1_accel.png`, `r1_spectrum.png`.
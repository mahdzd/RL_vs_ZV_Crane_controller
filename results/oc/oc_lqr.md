# Phase 2.3 OC+LQR

TV-LQR on the discrete linearization of the interval map along the 1.2 E_ZV optimal-control solution (family b). Q = diag(1/0.02^2, 1/0.05^2, 1/0.5deg^2, 1/1deg^2), R = 1/(2 V)^2, Qf = 10 Q; full true state; saturated at +-24 V.

## Nominal

| controller | kind | param | ratio | residual_deg | success | success_loose | pos_err_m | E_ratio_zv | failure |
|---|---|---|---|---|---|---|---|---|---|
| OC+LQR | oc | L | 1.0000 | 0.0000 | yes | yes | -0.0000 | 0.7375 | None |
| OC (1.2 E_ZV) open loop | oc | L | 1.0000 | 0.0000 | yes | yes | 0.0000 | 0.7375 | None |

## Sensitivity

| controller | kind | param | ratio | residual_deg | success | success_loose | pos_err_m | E_ratio_zv | failure |
|---|---|---|---|---|---|---|---|---|---|
| OC+LQR | oc | L | 0.7000 | 1.6816 | no | no | -0.0223 | 0.8016 | None |
| OC+LQR | oc | L | 0.8000 | 0.9824 | no | no | -0.0116 | 0.7760 | None |
| OC+LQR | oc | L | 0.9000 | 0.4044 | yes | yes | -0.0038 | 0.7544 | None |
| OC+LQR | oc | L | 1.0000 | 0.0000 | yes | yes | -0.0000 | 0.7375 | None |
| OC+LQR | oc | L | 1.1000 | 0.2226 | yes | yes | 0.0007 | 0.7444 | None |
| OC+LQR | oc | L | 1.2000 | 0.2941 | yes | yes | -0.0001 | 0.7752 | None |
| OC+LQR | oc | L | 1.3000 | 0.2715 | yes | yes | -0.0013 | 0.8080 | None |
| OC+LQR | oc | mp | 0.8000 | 0.0260 | yes | yes | -0.0011 | 0.7047 | None |
| OC+LQR | oc | mp | 0.9000 | 0.0127 | yes | yes | -0.0006 | 0.7186 | None |
| OC+LQR | oc | mp | 1.0000 | 0.0000 | yes | yes | -0.0000 | 0.7375 | None |
| OC+LQR | oc | mp | 1.1000 | 0.0121 | yes | yes | 0.0005 | 0.7640 | None |
| OC+LQR | oc | mp | 1.2000 | 0.0237 | yes | yes | 0.0011 | 0.7960 | None |
| OC+LQR | oc | f_coulomb | 0.8000 | 0.0017 | yes | yes | 0.0011 | 0.6759 | None |
| OC+LQR | oc | f_coulomb | 0.9000 | 0.0009 | yes | yes | 0.0005 | 0.7046 | None |
| OC+LQR | oc | f_coulomb | 1.0000 | 0.0000 | yes | yes | -0.0000 | 0.7375 | None |
| OC+LQR | oc | f_coulomb | 1.1000 | 0.0009 | yes | yes | -0.0005 | 0.7742 | None |
| OC+LQR | oc | f_coulomb | 1.2000 | 0.0018 | yes | yes | -0.0011 | 0.8128 | None |
| OC (1.2 E_ZV) open loop | oc | L | 0.7000 | 1.8176 | no | no | 0.0044 | 0.8139 | None |
| OC (1.2 E_ZV) open loop | oc | L | 0.8000 | 1.0639 | no | no | 0.0098 | 0.7794 | None |
| OC (1.2 E_ZV) open loop | oc | L | 0.9000 | 0.4313 | yes | yes | 0.0066 | 0.7542 | None |
| OC (1.2 E_ZV) open loop | oc | L | 1.0000 | 0.0000 | yes | yes | 0.0000 | 0.7375 | None |
| OC (1.2 E_ZV) open loop | oc | L | 1.1000 | 0.2332 | yes | yes | -0.0058 | 0.7418 | None |
| OC (1.2 E_ZV) open loop | oc | L | 1.2000 | 0.3095 | yes | yes | -0.0086 | 0.7686 | None |
| OC (1.2 E_ZV) open loop | oc | L | 1.3000 | 0.2797 | yes | yes | -0.0081 | 0.7985 | None |
| OC (1.2 E_ZV) open loop | oc | mp | 0.8000 | 0.1615 | yes | yes | 0.0009 | 0.7075 | None |
| OC (1.2 E_ZV) open loop | oc | mp | 0.9000 | 0.0757 | yes | yes | 0.0006 | 0.7202 | None |
| OC (1.2 E_ZV) open loop | oc | mp | 1.0000 | 0.0000 | yes | yes | 0.0000 | 0.7375 | None |
| OC (1.2 E_ZV) open loop | oc | mp | 1.1000 | 0.0674 | yes | yes | -0.0008 | 0.7607 | None |
| OC (1.2 E_ZV) open loop | oc | mp | 1.2000 | 0.1279 | yes | yes | -0.0019 | 0.7856 | None |
| OC (1.2 E_ZV) open loop | oc | f_coulomb | 0.8000 | 0.0399 | no | no | 0.0398 | 0.6848 | None |
| OC (1.2 E_ZV) open loop | oc | f_coulomb | 0.9000 | 0.0199 | yes | yes | 0.0199 | 0.7092 | None |
| OC (1.2 E_ZV) open loop | oc | f_coulomb | 1.0000 | 0.0000 | yes | yes | 0.0000 | 0.7375 | None |
| OC (1.2 E_ZV) open loop | oc | f_coulomb | 1.1000 | 0.0200 | yes | yes | -0.0199 | 0.7693 | None |
| OC (1.2 E_ZV) open loop | oc | f_coulomb | 1.2000 | 0.0399 | no | no | -0.0398 | 0.8025 | None |
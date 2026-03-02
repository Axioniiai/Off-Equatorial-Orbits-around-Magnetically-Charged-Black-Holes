# Off-Equatorial-Orbits-around-Magnetically-Charged-Black-Holes
Codes to generate theta-r relatioinship.

### `Static_theta_r.py`
Calculates the θ(r) relation for a charged particle orbiting a **static, spherically symmetric** MBH.

### `Rotating_theta_r.py`
Calculates the θ(r) relation for a charged particle orbiting a **rotating** MBH.

Note the numerical solver encounters difficulties near the photon ring radius. The results presented in the paper were obtained by extrapolating from regions where the solver converges reliably, and the extrapolated values were verified to satisfy the equations of motion. This extrapolation procedure is not included in the current repository. A more robust numerical method could potentially resolve this limitation and eliminate the need for extrapolation.

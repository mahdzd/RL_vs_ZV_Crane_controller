## Plain-language verdicts (written after reading the figures)

The rule-based labels above are mechanical; this section says what each policy does, with the
evidence. "Impulse" below means a short acceleration lump (width << T_d = 4.91 s), seen as a
jump in the phasor plot. Positive controls first: the tool recovers **ZV** from the env's own
ZV move ([0.53, 0.46] at [0, 0.50] T_d, R^2 0.99) and **ZVD** from the env's ZVD move
([0.25, 0.49, 0.24] at [0, 0.49, 0.99] T_d, R^2 0.99), so the method works on real sim data
with the motor lag and the PD tracker in the loop.

- **SAC SN s1, SAC SN s9, T3 s1, T3 s5, T3 s8 (all SAC, full observation): partly
  impulse-like, two-impulse (ZV-family) but not ZV; the zero residual is finished by feedback.**
  All open with one short, strong kick: 0.53-0.70 m/s of velocity in a lump ~0.1 T_d wide,
  centred at 0.16-0.21 s, carrying 55-72 % of the accelerating area: a clear first impulse of
  about half the move, as in ZV. The "second impulse" is not there: the equivalent shaper puts
  only 0.28-0.33 at 0.61-0.72 T_d (ZV: 0.5 at 0.5 T_d), the fixed ZV shaper explains the signal
  worse than its mean (R^2 < 0), and the best free fit reaches only R^2 0.76-0.81 (baselines
  0.99). The rest of the move is a broken-up deceleration (4-11 small lumps) that steers the
  phasor back to the origin. Feedforward content: open-loop width (L'/L range with
  <= 0.5 deg) 0.11-0.23, i.e. as narrow as or narrower than ZV (0.24), far from ZVD (0.41).
  Closed loop the same policies stay <= 0.5 deg over 0.7-1.5 L (SN s1), 0.8-1.5 L (SN s9) and
  the whole 0.5-1.5 L (T3 s5, T3 s8), where ZV holds only 0.9-1.0 L and ZVD 0.9-1.2 L: their
  robustness is feedback, not a wide-notch feedforward. Verdict: **"kick-then-feedback"**, a
  ZV-like first impulse plus closed-loop swing cancellation; neither ZV nor ZVD.
- **T3 s2: the closest to a ZV shaper.** Equivalent shaper 0.55 at 0 and 0.37 at 0.551 T_d
  (misses the pre-stated 0.5 +- 0.05 rule by 0.001 T_d), R^2 0.83; same kick as above.
  Residual 0.36 deg (not ZV-comparable), closed loop <= 0.5 deg over 0.9-1.5 L. Verdict:
  **nearly ZV-like in timing, under-sized second impulse**, residual above ZV level.
- **T3 s1** has the same structure with an extra small impulse at 0.29 T_d; residual 0.43 deg.
- **PPO Z2 s8 (best Z2 seed): the cleanest lump structure, ZV-like amplitudes, mistuned
  spacing.** Exactly two accel and two decel lumps; equivalent shaper 0.42 / 0.47 at
  0 / 0.43 T_d (+0.11 at 0.85), R^2 0.71. Two near-equal impulses spaced 0.43 T_d instead of
  0.5 T_d are a ZV shaper designed for ~1.16 omega_n; the residual is 0.23 deg at nominal and
  > 0.5 deg at 0.9 and 1.1 L (closed-loop width 0): **ZV-like in form, wrongly timed, not
  robust**.
- **ROC s3 (PPO residual on the minimum-energy OC command, trained with random L):
  three-impulse, wide-notch, but OC-shaped rather than ZVD.** Equivalent shaper 0.27 / 0.38 /
  0.31 at 0.03 / 0.46 / 0.85 T_d (n_eff 3.2, R^2 0.87), plus two sharp braking corrections near
  the end (-2.8 m/s^2 spikes at 6.8 and 8.3 s). Open-loop width 0.43, the only policy as wide as
  ZVD (0.41); closed loop <= 0.5 deg over 0.7-1.3 L. Verdict: **impulse-like, ZVD-flavoured
  (three impulses, wide insensitivity) but with compressed spacing**: it inherits the OC
  command's structure rather than a classical shaper.
- **T1 s2 (trolley-only, failing control): not impulse-like.** One smooth accelerate-coast-brake
  move (first lump 0.32 T_d wide, like the ZV baseline's 0.40) with no notch: the only way to
  describe it as a shaper is a smear of 8 small impulses (n_eff 6.1; the high R^2 0.98 only says
  that a smooth signal can be rebuilt from many delayed copies, which is why the rule above
  wrongly calls it impulse-like). Residual 2.6 deg at every L. Verdict: **neither ZV nor ZVD;
  smooth move without shaping.**

Answers to the three questions of the task:
1. *Impulse-like?* The successful closed-loop agents start with one genuine impulse (~half the
   move in ~0.5 s); after that the command is a feedback-driven sequence of small corrections,
   not a second clean impulse. Only ROC (three impulses) and Z2 s8 (two equal lumps) look like
   impulse trains throughout.
2. *ZV, ZVD or something else?* No RL policy reproduces ZV or ZVD timing within tolerance. The
   SAC agents are ZV-family (two-impulse, n_eff 2.3-2.9) in their feedforward part but with a
   small, late second impulse, and they rely on feedback to reach zero residual; Z2 s8 is a
   mistuned ZV (0.43 T_d); ROC is a three-impulse, ZVD-width command inherited from OC.
3. *Robustness to L?* Open-loop (feedforward) insensitivity of the RL commands is ZV-like or
   narrower (0.11-0.23) except ROC (0.43 ~ ZVD); in closed loop the SAC agents are much more
   robust than ZV and ZVD (up to the whole 0.5-1.5 L range for T3 s5 / s8), so their
   robustness comes from feedback, consistent with D-049.

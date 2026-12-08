"""Gymnasium crane environment: trolley + hanging payload driven by a DC motor (voltage action).

Episode (protocol P-8): a move phase of ``n_move`` control steps (dt_ctrl, zero-order hold,
``n_sub`` RK4 physics substeps each), then the trolley is braked instantly and the payload swings
freely for ``T_hold``. The hold phase is simulated inside the final ``step`` call so every agent
step has the same duration. The episode end is a true terminal (``terminated=True``), not a
truncation: the remaining time is part of the observation, so the horizon is part of the state
and PPO must not bootstrap past it. ``truncated`` is always False.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crane_rl.analysis.metrics import episode_metrics as phase1_metrics
from crane_rl.baselines.profiles import base_acceleration
from crane_rl.config import EnvConfig, compute_derived, config_from_dict, load_env_config
from crane_rl.dynamics.integrators import (
    crane_substeps,
    initial_augmented_state,
    simulate_fixed_pivot,
)
from crane_rl.dynamics.plant import brake_transition
from crane_rl.envs.observations import build_observation, observation_names
from crane_rl.envs.randomization import EpisodeParams, ParamSampler
from crane_rl.envs.rewards import (
    RewardFunction,
    StepContext,
    TerminalContext,
    make_reward,
    needs_energy_reference,
)
from crane_rl.envs.wrappers import ActionProcessor
from crane_rl.evaluation import spectral
from crane_rl.evaluation.metrics import compute_metrics
from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.utils.io import project_root

_T_TOL = 1e-9


def _resolve_config(config: EnvConfig | str | Path | None, overrides: list[str] | None
                    ) -> EnvConfig:
    if config is None:
        config = project_root() / "configs" / "env" / "crane_nominal.yaml"
    if isinstance(config, EnvConfig):
        return config_from_dict(config.to_dict(), overrides) if overrides else config
    path = Path(config)
    if not path.is_absolute() and not path.exists():
        path = project_root() / path
    return load_env_config(path, overrides)


class CraneEnv(gym.Env):
    """Overhead crane rest-to-rest task with energy accounting (see module docstring)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | str | Path | None = None,
                 overrides: list[str] | None = None, render_mode: str | None = None,
                 record: bool = False) -> None:
        """Build the env from an :class:`EnvConfig` or a YAML path (default: nominal config).

        Args:
            config: config object or path to a YAML file.
            overrides: dotted ``key=value`` overrides applied on top of ``config``.
            render_mode: ``None`` or ``"rgb_array"``.
            record: keep the last episode's :class:`Trajectory` for :meth:`get_trajectory`.
        """
        super().__init__()
        self.cfg = _resolve_config(config, overrides)
        # D-053 E1: energy reference f (x E_ZV) used by the reward's energy factor only; None =
        # the configured budget. The observation's E/E_budget normalizer never changes.
        self.reward_energy_ref: float | None = None
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.record = record
        self.d_nom = compute_derived(self.cfg)
        self.T_move = self.d_nom.T_move
        self.n_move = self.d_nom.n_move
        self.n_sub = self.d_nom.n_sub
        self.obs_names = observation_names(self.cfg)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(self.obs_names),),
                                            dtype=np.float32)
        self._sampler = ParamSampler(self.cfg.randomization, self.cfg.plant,
                                     self.cfg.action.delay_steps)
        a = self.cfg.action
        self._proc = ActionProcessor(a.delay_steps, a.rate_limit, a.lowpass_tau,
                                     self.cfg.sim.dt_ctrl)
        self._reward_fn: RewardFunction | None = None
        self._a_unshaped = base_acceleration(self.d_nom.D, self.cfg.task.base_profile,
                                             self.cfg.sim.dt_phys)
        self._theta_max = math.radians(self.cfg.failure.theta_max_deg)
        self._theta_tol = math.radians(self.cfg.task.tol_residual_deg)
        self._trajectory: Trajectory | None = None
        self._episode_params: EpisodeParams = self._sampler.nominal_params()
        self._d = self.d_nom
        self._y: tuple[float, ...] = initial_augmented_state(self.cfg.task.x0, 0.0, 0.0, 0.0)
        self._k = 0
        self._done = True

    # ------------------------------------------------------------------ energy references
    def _zv_energy(self, l: float) -> float:  # noqa: E741
        from crane_rl.evaluation.references import zv_energy

        return zv_energy(self.cfg, l)

    def _get_reward_fn(self) -> RewardFunction:
        if self._reward_fn is None:
            rp = self.cfg.reward
            E_ref = self._zv_energy(self.cfg.plant.l) if needs_energy_reference(rp) else 1.0
            self._reward_fn = make_reward(rp, self.cfg.task, E_ref)
        return self._reward_fn

    def _episode_zv_energy(self, l: float) -> float:  # noqa: E741
        """E_ZV(l) [J] for this episode (NaN if the energy budget is off)."""
        if self.cfg.reward.energy_budget.mode == "none":
            return math.nan
        return self._zv_energy(l)

    def set_reward_overrides(self, overrides: dict[str, Any]) -> None:
        """Forward a runtime reward change (curriculum) to the reward function; it takes effect
        at the next ``reset``. See :meth:`RewardFunction.set_overrides`."""
        self._get_reward_fn().set_overrides(overrides)

    # ------------------------------------------------------------------ properties
    @property
    def params(self) -> EpisodeParams:
        """The (possibly randomized) parameters of the current episode."""
        return self._episode_params

    @property
    def state(self) -> np.ndarray:
        """True physical state ``[x, xdot, theta, thetadot]`` [m, m/s, rad, rad/s]."""
        return np.array(self._y[:4])

    @property
    def step_index(self) -> int:
        """Number of control steps taken in the current episode."""
        return self._k

    @property
    def t(self) -> float:
        """Time since the episode start [s]."""
        return self._k * self.cfg.sim.dt_ctrl

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None
              ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode.

        ``options["params"]``: dict of plant fields (e.g. ``{"l": 7.2}``) overriding the sampled
        values; ``options["initial_state"]``: ``[x, xdot, theta, thetadot]``.
        """
        super().reset(seed=seed)
        options = options or {}
        ep = self._sampler.sample(self.np_random)
        if options.get("params"):
            ep = self._sampler.with_overrides(ep, options["params"])
        self._episode_params = ep
        self._d = compute_derived(self.cfg, ep.plant)
        s0 = options.get("initial_state")
        s0 = [self.cfg.task.x0, 0.0, 0.0, 0.0] if s0 is None else [float(v) for v in s0]
        self._y = initial_augmented_state(*s0)
        self._k = 0
        self._u_prev = 0.0
        self._proc.reset(ep.delay_steps)
        self._E_zv = self._episode_zv_energy(ep.plant.l)
        self._E_budget = self._get_reward_fn().reset(self._E_zv)
        self._rec: list[tuple[float, ...]] = []
        self._u_hist: list[float] = []
        self._r_hist: list[float] = []
        self._sat_i: list[bool] = []
        self._sat_v: list[bool] = []
        self._return = 0.0
        self._done = False
        self._trajectory = None
        info = {"params": ep.to_dict(), "T_move": self.T_move, "E_budget": self._E_budget,
                "E_zv": self._E_zv}
        return self._observe(), info

    def _observe(self) -> np.ndarray:
        x, xd, th, thd = self._y[:4]
        nz = self._episode_params.sensor_noise_std
        if self.cfg.obs.mode != "open_loop" and (nz.x or nz.xdot or nz.theta or nz.thetadot):
            e = self.np_random.standard_normal(4)
            x, xd, th, thd = (x + nz.x * e[0], xd + nz.xdot * e[1], th + nz.theta * e[2],
                              thd + nz.thetadot * e[3])
        d = self._d
        i_frac = 0.0
        if self.cfg.obs.mode == "full_v8":
            m = self.cfg.motor
            i = (self._u_prev * m.V_max - d.kv * self._y[1]) / m.R
            i_frac = min(max(i, -m.i_max), m.i_max) / m.i_max
        obs = build_observation(
            self.cfg.obs, (x, xd, th, thd), self.t, self.T_move, self.cfg.task.x_target,
            self.d_nom.D, self._y[4], self._E_budget, self._u_prev,
            d.omega_n / self.d_nom.omega_n_nominal, i_frac, self.d_nom.omega_n_nominal,
            self.cfg.task.base_profile.v_max)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one control step (and the hold phase if the move ends)."""
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        cfg = self.cfg
        a_raw = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        a_clip = min(max(a_raw, -1.0), 1.0) if math.isfinite(a_raw) else a_raw
        clipped = a_clip != a_raw
        u = self._proc(a_clip)
        V_cmd = u * cfg.motor.V_max
        y0 = self._y
        y, pk = crane_substeps(y0, V_cmd, self.n_sub, cfg.sim.dt_phys, self._episode_params.plant,
                               cfg.motor, self._d, record=self._rec)
        self._y = y
        self._k += 1
        rf = self._reward_fn
        assert rf is not None
        failure = self._check_failure(y)  # (pure; checked before the step reward since v8)
        ends = failure is not None or self._k >= self.n_move
        _, terms = rf.step(StepContext(
            dE_noregen=y[4] - y0[4], u=u, u_prev=self._u_prev, x=y0[0], x_next=y[0],
            theta=y[2], thetadot=y[3], saturated_i=pk.sat_i, saturated_v=pk.sat_v, t=self.t,
            T_move=self.T_move, dt=cfg.sim.dt_ctrl, xdot=y0[1], xdot_next=y[1],
            theta_prev=y0[2], thetadot_prev=y0[3], terminal=ends,
            omega_n=self.d_nom.omega_n_nominal))
        self._u_hist.append(u)
        self._sat_i.append(pk.sat_i)
        self._sat_v.append(pk.sat_v)

        terminated = False
        episode_metrics = None
        costs = {"energy_excess": 0.0, "residual_excess": 0.0}
        if failure is not None or self._k >= self.n_move:
            terminated = True
            episode_metrics, _ = self._finish(failure)
            m = episode_metrics
            xb, ts, jdu = self._shaping_features()
            _, t_terms, costs = rf.terminal(TerminalContext(
                pos_err_m=m["pos_err_m"], v_brake_mps=m["v_brake_mps"],
                residual_max_deg=m["residual_max_deg"], residual_rms_deg=m["residual_rms_deg"],
                residual_amp_lin_deg=m["residual_amp_lin_deg"], E_noregen_J=y[4],
                E_budget_J=(self._E_budget if self.reward_energy_ref is None
                            else self.reward_energy_ref * self._E_zv),
                E_ref_J=rf.E_ref, success=bool(m["success"]),
                failure=failure, band_excitation=xb, transit_swing=ts, J_du=jdu))
            terms.update(t_terms)
        reward = float(sum(terms.values()))
        self._r_hist.append(reward)
        self._return += reward
        self._u_prev = u
        dt = cfg.sim.dt_ctrl
        info: dict[str, Any] = {
            "t": self.t, "phase": "move", "V_cmd": V_cmd, "V_eff_peak": pk.V_abs,
            "i_peak": pk.i_abs, "P_el_mean": (y[5] - y0[5]) / dt,
            "E_noregen": y[4], "E_fullregen": y[5], "E_partial": y[6], "Q_cu": y[7],
            "saturated_v": pk.sat_v, "saturated_i": pk.sat_i, "action_clipped": clipped,
            "reward_terms": terms, "costs": costs,
        }
        if terminated:
            self._done = True
            assert episode_metrics is not None and self._trajectory is not None
            self._trajectory.reward = np.asarray(self._r_hist)
            episode_metrics["episode_return"] = self._return
            self._trajectory.metrics = episode_metrics
            info["failure"] = failure
            info["phase1_metrics"] = phase1_metrics(self._trajectory, cfg.sim.dt_ctrl)
            info["episode_metrics"] = episode_metrics
            if not self.record:
                self._trajectory = None
        return self._observe(), reward, terminated, False, info

    def set_reward_energy_ref(self, f: float | None) -> None:
        """Set the reward's energy reference to ``f`` x E_ZV (None: configured budget)."""
        self.reward_energy_ref = None if f is None else float(f)

    def _shaping_features(self) -> tuple[float, float, float]:
        """(band excitation, int theta^2 dt over the move [rad^2 s], J_du [1/s]) of the episode
        just finished (D-044); the band excitation only if the reward uses it."""
        tr = self._trajectory
        if tr is None:
            return math.nan, math.nan, math.nan
        mv = tr.move_mask
        dt = self.cfg.sim.dt_phys
        transit = float(np.sum(tr.theta[mv] ** 2) * dt)
        u = np.asarray(self._u_hist, dtype=float)
        du = np.diff(np.concatenate(([0.0], u))) / self.cfg.sim.dt_ctrl
        jdu = float(np.sum(du * du) * self.cfg.sim.dt_ctrl)
        v11 = self.cfg.reward.v11
        if v11 is None:
            return math.nan, transit, jdu
        wn = self.d_nom.omega_n_nominal
        if not hasattr(self, "_band_ref"):
            self._band_w = np.linspace(v11.band_lo, v11.band_hi, v11.n_freq) * wn
            self._band_ref = spectral.excitation_spectrum(self._a_unshaped, dt, self._band_w,
                                                          self.cfg.plant.zeta)
        X = spectral.excitation_spectrum(tr.xddot[mv], dt, self._band_w, self.cfg.plant.zeta)
        xb = float(np.sqrt(np.mean((X / self._band_ref) ** 2)))
        return xb, transit, jdu

    def _check_failure(self, y: tuple[float, ...]) -> str | None:
        x, xd, th, thd = y[:4]
        if not (math.isfinite(x) and math.isfinite(xd) and math.isfinite(th)
                and math.isfinite(thd) and math.isfinite(y[4])):
            return "nan"
        if x < self.cfg.failure.rail_min or x > self.cfg.failure.rail_max:
            return "rail"
        if abs(th) > self._theta_max:
            return "swing"
        return None

    def _finish(self, failure: str | None) -> tuple[dict[str, Any], dict[str, float]]:
        """Run the hold phase (if no failure), build the trajectory and compute metrics."""
        cfg, p, d = self.cfg, self._episode_params.plant, self._d
        dt = cfg.sim.dt_phys
        y = self._y
        rec = np.asarray(self._rec, dtype=float).reshape(-1, 9)
        n_mv = len(rec)
        cols = {
            "t": np.arange(n_mv) * dt, "x": rec[:, 0], "xdot": rec[:, 1], "theta": rec[:, 2],
            "thetadot": rec[:, 3], "E_noregen": rec[:, 4], "V": rec[:, 5], "i": rec[:, 6],
            "P_el": rec[:, 7], "xddot": rec[:, 8], "phase": np.zeros(n_mv, dtype=np.int8),
        }
        hold = {"pos_err": y[0] - cfg.task.x_target, "v_brake": y[1], "residual_max": math.nan}
        if failure is None:
            s = brake_transition(y[:4], p)
            th_t, th, thd = simulate_fixed_pivot(s[2], s[3], cfg.task.T_hold, dt, p, d)
            n_h = len(th_t)
            hold["residual_max"] = float(np.max(np.abs(th)))
            ext = {
                "t": self.t + th_t, "x": np.full(n_h, s[0]), "xdot": np.zeros(n_h), "theta": th,
                "thetadot": thd, "E_noregen": np.full(n_h, y[4]), "V": np.zeros(n_h),
                "i": np.zeros(n_h), "P_el": np.zeros(n_h), "xddot": np.zeros(n_h),
                "phase": np.ones(n_h, dtype=np.int8),
            }
            cols = {k: np.concatenate((v, ext[k])) for k, v in cols.items()}
        params = self._episode_params.to_dict()
        params.update({
            "omega_n": d.omega_n, "omega_ratio": d.omega_n / self.d_nom.omega_n_nominal,
            "T_move": self.T_move, "x_target": cfg.task.x_target, "tol_pos": cfg.task.tol_pos,
            "tol_vel": cfg.task.tol_vel, "tol_residual_deg": cfg.task.tol_residual_deg,
            "dt_phys": dt, "kF": d.kF, "E_zv": self._E_zv, "E_budget": self._E_budget,
            "E_fullregen_J": y[5], "E_partial_J": y[6], "Q_cu_J": y[7], "W_fric_J": y[8],
            "pos_err": hold["pos_err"], "v_brake": hold["v_brake"], "failure": failure,
            "rail_min": cfg.failure.rail_min, "rail_max": cfg.failure.rail_max,
            "X_unshaped": spectral.excitation(self._a_unshaped, dt, d.omega_n, p.zeta),
        })
        self._trajectory = Trajectory(
            **cols, t_ctrl=np.arange(len(self._u_hist)) * cfg.sim.dt_ctrl,
            u=np.asarray(self._u_hist), reward=np.zeros(0),
            sat_i=np.asarray(self._sat_i, dtype=np.int8),
            sat_v=np.asarray(self._sat_v, dtype=np.int8), params=params)
        m = compute_metrics(self._trajectory)
        m.update({"failure": failure, "v_brake": hold["v_brake"], "pos_err": hold["pos_err"],
                  "E_budget": self._E_budget, "params": self._episode_params.to_dict()})
        return m, hold

    def get_trajectory(self) -> Trajectory:
        """Trajectory of the last finished episode (requires ``record=True``)."""
        if not self.record:
            raise RuntimeError("construct the env with record=True to keep trajectories")
        if self._trajectory is None:
            raise RuntimeError("no finished episode yet")
        return self._trajectory

    def render(self) -> np.ndarray | None:
        """RGB frame of the current state (``render_mode="rgb_array"``), else ``None``."""
        if self.render_mode != "rgb_array":
            return None
        from crane_rl.viz.animation import render_frame

        return render_frame(self.state, self._episode_params.plant, self.cfg, t=self.t)

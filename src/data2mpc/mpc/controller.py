from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from data2mpc.config import Data2MPCConfig
from data2mpc.identification.linear import LinearModel
from data2mpc.mpc.constraints import constraint_bounds, weight_vector
from data2mpc.mpc.qp_builder import QPData, build_qp_data

ACCEPTED_OSQP_STATUSES = {"solved", "solved_inaccurate"}


@dataclass(frozen=True)
class MPCResult:
    control: np.ndarray
    predicted_states: np.ndarray
    status: str
    objective: float
    iterations: int
    solve_time_ms: float
    solver: str


@dataclass(init=False)
class LinearMPCController:
    model: LinearModel
    horizon: int
    q: np.ndarray
    r: np.ndarray
    terminal_q: np.ndarray
    state_min: np.ndarray
    state_max: np.ndarray
    input_min: np.ndarray
    input_max: np.ndarray
    solver: str = "auto"
    solver_options: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_solution: np.ndarray | None = field(default=None, repr=False)

    def __init__(
        self,
        model: LinearModel,
        config: Data2MPCConfig | None = None,
        horizon: int | None = None,
        q: np.ndarray | list[float] | None = None,
        r: np.ndarray | list[float] | None = None,
        terminal_q: np.ndarray | list[float] | None = None,
        state_min: np.ndarray | list[float] | None = None,
        state_max: np.ndarray | list[float] | None = None,
        input_min: np.ndarray | list[float] | None = None,
        input_max: np.ndarray | list[float] | None = None,
        solver: str = "auto",
        solver_options: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if config is not None:
            built = self.from_config(model, config)
            self.__dict__.update(built.__dict__)
            return

        nx, nu = model.nx, model.nu
        self.model = model
        self.horizon = int(horizon or 20)
        self.q = weight_vector(list(q) if q is not None else None, nx, 1.0)
        self.r = weight_vector(list(r) if r is not None else None, nu, 0.1)
        self.terminal_q = weight_vector(
            list(terminal_q) if terminal_q is not None else None,
            nx,
            float(np.max(self.q)),
        )
        self.state_min = np.asarray(state_min if state_min is not None else np.full(nx, -np.inf), dtype=float)
        self.state_max = np.asarray(state_max if state_max is not None else np.full(nx, np.inf), dtype=float)
        self.input_min = np.asarray(input_min if input_min is not None else np.full(nu, -np.inf), dtype=float)
        self.input_max = np.asarray(input_max if input_max is not None else np.full(nu, np.inf), dtype=float)
        self.solver = solver
        self.solver_options = solver_options or {}
        self.metadata = metadata or {}
        self.last_solution = None

    @classmethod
    def from_config(cls, model: LinearModel, config: Data2MPCConfig) -> LinearMPCController:
        nx, nu = model.nx, model.nu
        x_min, x_max, u_min, u_max = constraint_bounds(config.mpc.constraints, nx, nu)
        q = weight_vector(config.mpc.q, nx, 1.0)
        r = weight_vector(config.mpc.r, nu, 0.1)
        terminal_q = weight_vector(config.mpc.terminal_q, nx, float(np.max(q)))
        controller = cls.__new__(cls)
        controller.model = model
        controller.horizon = config.mpc.horizon
        controller.q = q
        controller.r = r
        controller.terminal_q = terminal_q
        controller.state_min = x_min
        controller.state_max = x_max
        controller.input_min = u_min
        controller.input_max = u_max
        controller.solver = config.mpc.solver.name
        controller.solver_options = config.mpc.solver.model_dump()
        controller.metadata = {"source": "Data2MPCConfig"}
        controller.last_solution = None
        return controller

    def compute_control(self, x: np.ndarray, ref_horizon: np.ndarray | list[float]) -> MPCResult:
        x0 = np.asarray(x, dtype=float)
        ref = self._normalize_reference(ref_horizon)
        qp = build_qp_data(
            self.model,
            self.horizon,
            self.q,
            self.r,
            self.terminal_q,
            x0,
            ref,
        )
        start = time.perf_counter()
        result = None
        if self.solver in {"auto", "osqp"}:
            result = self._solve_with_osqp(qp)
        if result is None and self.solver in {"auto", "scipy"}:
            result = self._solve_with_scipy(qp)
        if result is None:
            raise RuntimeError(f"MPC solve failed: {self.solver} returned no accepted solution")
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        control_sequence, status, objective, iterations, solver = result
        self.last_solution = control_sequence.copy()
        predicted = (qp.base_states + qp.prediction.Su @ control_sequence).reshape(
            self.horizon, self.model.nx
        )
        return MPCResult(
            control=control_sequence[: self.model.nu],
            predicted_states=predicted,
            status=status,
            objective=float(objective),
            iterations=int(iterations),
            solve_time_ms=float(elapsed_ms),
            solver=solver,
        )

    def solve(
        self,
        x0: np.ndarray | list[float],
        reference: np.ndarray | list[float],
    ) -> MPCResult:
        return self.compute_control(np.asarray(x0, dtype=float), reference)

    def control(
        self,
        x0: np.ndarray | list[float],
        reference: np.ndarray | list[float],
    ) -> MPCResult:
        return self.solve(x0=x0, reference=reference)

    def _normalize_reference(self, ref_horizon: np.ndarray | list[float]) -> np.ndarray:
        ref = np.asarray(ref_horizon, dtype=float)
        if ref.shape == (self.model.nx,):
            return np.tile(ref, (self.horizon, 1))
        if ref.shape == (self.horizon, self.model.nx):
            return ref
        raise ValueError(
            f"reference must have shape ({self.model.nx},) or "
            f"({self.horizon}, {self.model.nx}), got {ref.shape}"
        )

    def _initial_guess(self) -> np.ndarray:
        size = self.horizon * self.model.nu
        if self.last_solution is not None and self.last_solution.shape == (size,):
            shifted = np.roll(self.last_solution, -self.model.nu)
            shifted[-self.model.nu :] = self.last_solution[-self.model.nu :]
            return np.clip(
                shifted,
                np.tile(self.input_min, self.horizon),
                np.tile(self.input_max, self.horizon),
            )
        zeros = np.zeros(size)
        return np.clip(
            zeros,
            np.tile(self.input_min, self.horizon),
            np.tile(self.input_max, self.horizon),
        )

    def _objective(self, qp: QPData, u: np.ndarray) -> float:
        return float(0.5 * u @ qp.H @ u + qp.f @ u)

    def _solve_with_osqp(self, qp: QPData):
        try:
            import osqp  # type: ignore[import-not-found]
            from scipy import sparse
        except Exception:
            return None
        if self.solver not in {"auto", "osqp"}:
            return None

        horizon = self.horizon
        nu = self.model.nu
        u_lower = np.tile(self.input_min, horizon)
        u_upper = np.tile(self.input_max, horizon)
        x_lower = np.tile(self.state_min, horizon) - qp.base_states
        x_upper = np.tile(self.state_max, horizon) - qp.base_states
        matrix = sparse.vstack(
            [
                sparse.eye(horizon * nu, format="csc"),
                sparse.csc_matrix(qp.prediction.Su),
            ],
            format="csc",
        )
        lower = np.concatenate([u_lower, x_lower])
        upper = np.concatenate([u_upper, x_upper])
        problem = osqp.OSQP()
        problem.setup(
            P=sparse.csc_matrix(qp.H),
            q=qp.f,
            A=matrix,
            l=lower,
            u=upper,
            verbose=False,
            eps_abs=float(self.solver_options.get("eps_abs", 1e-5)),
            eps_rel=float(self.solver_options.get("eps_rel", 1e-5)),
            max_iter=int(self.solver_options.get("max_iter", 10000)),
            warm_starting=bool(self.solver_options.get("warm_start", True)),
        )
        solved = problem.solve()
        status = str(solved.info.status).lower().replace(" ", "_")
        if solved.x is None or status not in ACCEPTED_OSQP_STATUSES:
            return None
        return solved.x, status, self._objective(qp, solved.x), solved.info.iter, "osqp"

    def _solve_with_scipy(self, qp: QPData):
        horizon = self.horizon
        u_lower = np.tile(self.input_min, horizon)
        u_upper = np.tile(self.input_max, horizon)
        bounds = Bounds(u_lower, u_upper)
        constraints = []
        if np.isfinite(self.state_min).any() or np.isfinite(self.state_max).any():
            constraints.append(
                LinearConstraint(
                    qp.prediction.Su,
                    np.tile(self.state_min, horizon) - qp.base_states,
                    np.tile(self.state_max, horizon) - qp.base_states,
                )
            )

        def fun(u: np.ndarray) -> float:
            return self._objective(qp, u)

        def jac(u: np.ndarray) -> np.ndarray:
            return qp.H @ u + qp.f

        solved = minimize(
            fun,
            self._initial_guess(),
            jac=jac,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-8, "maxiter": 400, "disp": False},
        )
        if not solved.success or solved.x is None:
            return None
        return solved.x, "solved", solved.fun, solved.nit, "scipy-slsqp"

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_type": "linear_mpc",
            "horizon": self.horizon,
            "q": self.q.tolist(),
            "r": self.r.tolist(),
            "terminal_q": self.terminal_q.tolist(),
            "constraints": {
                "state_min": self.state_min.tolist(),
                "state_max": self.state_max.tolist(),
                "input_min": self.input_min.tolist(),
                "input_max": self.input_max.tolist(),
            },
            "solver": self.solver,
            "solver_options": self.solver_options,
            "model": self.model.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearMPCController:
        constraints = data["constraints"]
        return cls(
            model=LinearModel.from_dict(data["model"]),
            horizon=int(data["horizon"]),
            q=np.asarray(data["q"], dtype=float),
            r=np.asarray(data["r"], dtype=float),
            terminal_q=np.asarray(data["terminal_q"], dtype=float),
            state_min=np.asarray(constraints["state_min"], dtype=float),
            state_max=np.asarray(constraints["state_max"], dtype=float),
            input_min=np.asarray(constraints["input_min"], dtype=float),
            input_max=np.asarray(constraints["input_max"], dtype=float),
            solver=str(data.get("solver", "auto")),
            solver_options=dict(data.get("solver_options", {})),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LinearMPCController:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

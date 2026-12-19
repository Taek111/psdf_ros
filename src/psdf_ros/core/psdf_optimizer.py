import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import casadi as ca
import numpy as np
import rospy
import torch
import yaml
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from acados_template.utils import ACADOS_INFTY

from psdf_ros.core.analytic_psdf_casadi import AnalyticPSDFCasADi
from psdf_ros.core.cpu_distance import CPU_BACKENDS, CpuDistanceWrapper
from psdf_ros.core.psdf_wrapper import PSDFWrapper
from psdf_ros.core.utils import polygon_to_edges


class PSDFOptimizerConfig:
    def __init__(self):
        self.debug = False
        self.device = None  # Resolve after backend selection, without probing CUDA on CPU runs.
        self.psdf_backend = "auto"  # auto, cuda, torch, psdf_cpu or gjk_epa_cpu
        self.batch_solver_updates = False  # Set references and state bounds in one acados call.
        self.horizon = 20
        self.trust_region_stages = 5  # first future poses with bounds and tightening
        self.mat_Q = np.diag([1.0, 1.0, 0.1])
        self.mat_R = np.diag([0.2, 0.5])
        self.vehicle_model = 'differential'
        self.wheelbase = 1.0
        self.steering_min = -0.6
        self.steering_max = 0.6
        self.steering_rate_min = -0.8
        self.steering_rate_max = 0.8

        self.terminal_weight = 1.0

        # SQP specific parameters
        self.tf = 0.1 * self.horizon  # total time horizon
        self.qp_solver = 'PARTIAL_CONDENSING_HPIPM'  # qp solver to be used
        self.hessian_approx = 'GAUSS_NEWTON'  # Hessian approximation
        self.integrator_type = 'ERK'  # explicit Runge-Kutta
        self.nlp_solver_type = 'SQP_RTI'  # SQP solver
        self.qp_solver_iter_max = 50  # maximum iterations for QP solver
        self.nlp_solver_max_iter = 20  # maximum iterations for NLP solver
        self.tol = 1e-4  # convergence tolerance

        # Input constraints
        self.vmin, self.vmax = -0.7, 0.7
        self.omegamin, self.omegamax = -0.6, 0.6

        # Input derivative constraints
        self.amin, self.amax = -0.3, 0.3
        self.omegadot_min, self.omegadot_max = -0.8, 0.8

        # Safety distance parameter
        self.d_safe = 0.01  # minimum safe distance to obstacles

        # Soft-constraint parameters
        # Penalize non-negative obstacle-constraint slack with a quadratic cost.
        self.use_soft_constraint = False
        self.slack_weight = 1e16

        # Obstacle detection parameters
        self.detection_window_width = 4.0   # local window width [m]
        self.detection_window_height = 4.0  # local window height [m]
        self.detection_safety_margin = 0.05 # safety margin for obstacle caps [m]
        self.detection_frequency = 10.0     # obstacle detection frequency [Hz]

        self.max_clusters = 50
        self.max_edges_per_cluster = 4

    @staticmethod
    def from_yaml(file_path: str):
        """Load configuration from a YAML file."""
        cfg = PSDFOptimizerConfig()
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {}
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            if "dt" in data and "tf" not in data:
                cfg.tf = cfg.horizon * float(data["dt"])
        except Exception as e:
            rospy.logwarn("Failed to load optimizer config from %s: %s", file_path, e)
        return cfg


class PSDFOptimizer:
    """Shared acados MPC with selectable PSDF or GJK/EPA collision queries."""
    def __init__(self, variables=None, costs=None, dynamics_opt=None):
        self.debug = False
        self._last_debug_log = None
        self.ocp = None
        self.solver = None
        self.solver_times = []
        self.last_active_clusters = None
        self.last_query_sec = None
        self.state = None
        self.reference_trajectory = None
        self.N = None
        self.nx = None
        self.nu = None
        self.variables = {}
        self.costs = {} if costs is None else costs
        self.dynamics_opt = dynamics_opt
        self.psdf_wrapper = None
        self.psdf_model = None
        # ROS subscribers and the service can run concurrently. Each linearization
        # must see a complete set of edges and masks from a single update.
        self._psdf_lock = Lock()
        self._is_initialized = False
        self.param = None
        self._system = None
        self._next_nominal = None
        self.vehicle_model = 'differential'

        # Local window obstacle detector
        self.obstacle_detector = None
        self.detection_frequency = 10.0  # Hz
        self.last_detection_time = 0.0

        self._codegen = None
        self._batch_data = None

        # Store nominal input bounds for runtime scaling
        self._nominal_lbu = None
        self._nominal_ubu = None
        # Track last applied slowdown scales (v_scale, omega_or_steer_scale)
        self._last_slowdown = (1.0, 1.0)

    def cleanup(self):
        """Release the solver before removing its private generated files."""
        self.ocp = None
        self.solver = None
        self._batch_data = None
        if self._codegen is not None:
            self._codegen.cleanup()
            self._codegen = None
        self.solver_times = []
        if isinstance(self.psdf_wrapper, PSDFWrapper):
            self.psdf_wrapper._reset_cuda_graph()
        self.psdf_wrapper = None
        self.psdf_model = None
        self._is_initialized = False
        self.param = None
        self._system = None
        self._next_nominal = None
        self._last_slowdown = (1.0, 1.0)
        self._last_debug_log = None

    def reset(self):
        """Release generated solver files and reset the optimizer."""
        self.cleanup()

    def set_state(self, state):
        self.state = state

    def set_reference_trajectory(self, reference_trajectory):
        """Set the reference trajectory for the optimizer"""
        self.reference_trajectory = reference_trajectory
        if self.solver is not None and reference_trajectory is not None:
            if self._batch_data is not None:
                # Defer the solver write until the measured state and nominal are ready.
                ref = np.asarray(reference_trajectory)
                if ref.ndim != 2 or ref.shape[0] < self.N or ref.shape[1] != self.nx:
                    raise ValueError(f"Expected at least {self.N} reference poses of size {self.nx}")
                rows = self._batch_data[1:].reshape(-1, self.nx)
                rows[2:self.N + 2] = ref[:self.N]
                rows[self.N + 2] = ref[-1]
                return
            # Set stage costs
            for i in range(self.N):
                yref = np.zeros(self.nx + self.nu)
                yref[:self.nx] = reference_trajectory[i, :]
                self.solver.set(i, "yref", yref)

            # Set terminal cost
            yref_e = reference_trajectory[-1, :]
            # Use terminal reference key explicitly
            try:
                self.solver.set(self.N, "yref_e", yref_e)
            except Exception:
                # Fallback for older acados interfaces
                self.solver.set(self.N, "yref", yref_e)

    def create_model(self, param):
        """Create the acados model for the robot dynamics"""
        vehicle_model = getattr(param, 'vehicle_model', 'differential')
        self.vehicle_model = vehicle_model

        if vehicle_model == 'ackermann':
            nx = 3  # x, y, theta
            nu = 2  # longitudinal speed, steering angle
            wheelbase = float(getattr(param, 'wheelbase', 1.0))
            if wheelbase <= 0:
                raise ValueError("wheelbase must be positive")
            self.wheelbase = wheelbase
            x = ca.MX.sym('x', nx)
            xdot = ca.MX.sym('xdot', nx)
            u = ca.MX.sym('u', nu)
            v = u[0]
            delta = u[1]
            yaw_rate = v / wheelbase * ca.tan(delta)
            f_expl = ca.vertcat(
                v * ca.cos(x[2]),
                v * ca.sin(x[2]),
                yaw_rate
            )
            model_name = 'ackermann_psdf'
        else:
            nx = 3  # x, y, theta
            nu = 2  # v, omega
            self.wheelbase = None
            x = ca.MX.sym('x', nx)
            xdot = ca.MX.sym('xdot', nx)
            u = ca.MX.sym('u', nu)
            f_expl = ca.vertcat(
                u[0] * ca.cos(x[2]),
                u[0] * ca.sin(x[2]),
                u[1]
            )
            model_name = 'differential_drive_psdf'

        model = AcadosModel()
        model.f_expl_expr = f_expl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.name = model_name
        return model

    def _setup_pose_bounds(self, param):
        """Inscribe the SQP position box in the disk from Proposition 1."""
        stages = param.trust_region_stages
        if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 0:
            raise ValueError("trust_region_stages must be a nonnegative integer")
        self.last_trust_stage = min(int(stages), self.N)
        v_max = float(param.vmax)
        if not np.isfinite(v_max) or v_max < 0:
            raise ValueError("vmax must be finite and nonnegative")
        if self.vehicle_model == 'ackermann':
            max_steering = max(abs(param.steering_min), abs(param.steering_max))
            if max_steering >= np.pi / 2:
                raise ValueError("Ackermann steering limits must lie within (-pi/2, pi/2)")
            omega_max = v_max * np.tan(max_steering) / self.wheelbase
        else:
            omega_max = max(abs(param.omegamin), abs(param.omegamax))
        self.rho_p = v_max * self.dt
        self.rho_theta = omega_max * self.dt
        xy = self.rho_p / np.sqrt(2.0)
        self.pose_half_width = np.array([xy, xy, self.rho_theta])

        # acados shares the path dimensions. Leave the tail unbounded and
        # center finite boxes on stages 1..Ntr before each solve.
        bounds = self.ocp.constraints
        bounds.idxbx = np.arange(self.nx)
        bounds.idxbx_e = np.arange(self.nx)
        width = (self.pose_half_width if self.last_trust_stage == self.N
                 else np.full(self.nx, ACADOS_INFTY))
        bounds.lbx = -width
        bounds.ubx = width.copy()
        bounds.lbx_e = -width
        bounds.ubx_e = width.copy()

    def setup_ocp(self, param, reference_trajectory):
        """Setup the optimal control problem"""
        self.ocp = AcadosOcp()

        # Create model
        model = self.create_model(param)
        self.ocp.model = model

        # Dimensions
        nx = model.x.size()[0]
        nu = model.u.size()[0]
        N = param.horizon
        if N <= 0 or not np.isfinite(param.tf) or param.tf <= 0:
            raise ValueError("horizon and tf must be positive")
        self.N = N
        self.nx = nx
        self.nu = nu
        self.dt = param.tf / N

        # Set dimensions
        self.ocp.dims.N = N

        # Set cost
        self.ocp.cost.cost_type = 'LINEAR_LS'
        self.ocp.cost.cost_type_e = 'LINEAR_LS'

        # Weight matrices
        Q = param.mat_Q
        R = param.mat_R

        # Cost matrices for reference tracking and input
        self.ocp.cost.W = np.block([[Q, np.zeros((nx, nu))],
                                   [np.zeros((nu, nx)), R]])
        # Terminal cost (weighted by terminal_weight)
        self.ocp.cost.W_e = Q * param.terminal_weight

        # Reference tracking
        self.ocp.cost.Vx = np.zeros((nx + nu, nx))
        self.ocp.cost.Vx[:nx, :nx] = np.eye(nx)
        self.ocp.cost.Vu = np.zeros((nx + nu, nu))
        self.ocp.cost.Vu[nx:, :] = np.eye(nu)
        self.ocp.cost.Vx_e = np.eye(nx)

        # Set reference trajectory
        yref_init = np.zeros((nx + nu,))
        if reference_trajectory.size > 0:
            yref_init[:nx] = reference_trajectory[0, :]
        self.ocp.cost.yref = yref_init
        self.ocp.cost.yref_e = reference_trajectory[-1, :]

        # Set constraints
        # Input constraints
        if self.vehicle_model == 'ackermann':
            lbu = np.array([param.vmin, param.steering_min])
            ubu = np.array([param.vmax, param.steering_max])
        else:
            lbu = np.array([param.vmin, param.omegamin])
            ubu = np.array([param.vmax, param.omegamax])

        self.ocp.constraints.lbu = lbu
        self.ocp.constraints.ubu = ubu
        self.ocp.constraints.idxbu = np.array([0, 1], dtype=np.int64)
        # Keep copies for runtime scaling
        self._nominal_lbu = lbu.copy()
        self._nominal_ubu = ubu.copy()

        # Initial state constraint
        if self.state is not None:
            self.ocp.constraints.x0 = self.state._x
        else:
            self.ocp.constraints.x0 = np.zeros(nx)
        self._setup_pose_bounds(param)

        # Set options
        self.ocp.solver_options.qp_solver = param.qp_solver
        self.ocp.solver_options.hessian_approx = param.hessian_approx
        self.ocp.solver_options.integrator_type = param.integrator_type
        if param.integrator_type == 'ERK':
            # Match the RK4 step used to extend the shifted nominal.
            self.ocp.solver_options.sim_method_num_stages = 4
            self.ocp.solver_options.sim_method_num_steps = 1
        self.ocp.solver_options.nlp_solver_type = param.nlp_solver_type
        self.ocp.solver_options.qp_solver_iter_max = param.qp_solver_iter_max
        self.ocp.solver_options.nlp_solver_max_iter = param.nlp_solver_max_iter
        self.ocp.solver_options.tol = param.tol
        # Set warm start options
        self.ocp.solver_options.qp_solver_warm_start = 2
        self.ocp.solver_options.nlp_solver_warm_start_first_qp = True
        # Set prediction horizon
        self.ocp.solver_options.tf = param.tf

        # Store reference trajectory
        self.reference_trajectory = reference_trajectory

    def create_solver(self):
        """Compile the affine CasADi model in a directory owned by this solver."""
        self._codegen = TemporaryDirectory(prefix="psdf_ros_")
        self.ocp.code_export_directory = os.path.join(self._codegen.name, "code")
        json_file = os.path.join(self._codegen.name, "acados_ocp.json")
        self.variables["x"] = "x"
        self.variables["u"] = "u"
        if getattr(self.param, "batch_solver_updates", False):
            self._configure_batch_update()
        self.solver = AcadosOcpSolver(self.ocp, json_file=json_file)

    def _configure_batch_update(self):
        """Build the custom update alongside this solver's generated acados code."""
        dest = Path(self.ocp.code_export_directory)
        dest.mkdir(parents=True, exist_ok=True)
        opts = self.ocp.solver_options
        opts.custom_update_copy = False
        opts.custom_update_filename = "psdf_update.c"
        opts.custom_update_header_filename = "psdf_update.h"
        for name in (opts.custom_update_filename, opts.custom_update_header_filename):
            source = Path(__file__).with_name("acados") / (name + ".in")
            text = source.read_text().replace("@MODEL@", self.ocp.model.name)
            text = text.replace("@TRUST_STAGES@", str(self.last_trust_stage))
            (dest / name).write_text(text)

        # Completion flag, x0, half-width, N stage references, terminal reference,
        # then the nominal poses for the bounded stages. Match acados' initial yref.
        self._batch_data = np.empty(1 + self.nx * (self.N + 3 + self.last_trust_stage))
        rows = self._batch_data[1:].reshape(-1, self.nx)
        rows[1] = self.pose_half_width
        rows[2:self.N + 2] = self.ocp.cost.yref[:self.nx]
        rows[self.N + 2] = self.ocp.cost.yref_e

    def _update_state_bounds(self, nominal):
        if self._batch_data is not None:
            data = self._batch_data
            rows = data[1:].reshape(-1, self.nx)
            rows[0] = self.state._x
            rows[self.N + 3:] = nominal[1:self.last_trust_stage + 1]
            # Some acados templates discard the C callback's return value.
            # The callback clears this flag only after every setter succeeds.
            data[0] = 1.
            self.solver.custom_update(data)
            if data[0] != 0.:
                raise RuntimeError("acados failed to update references and state bounds")
            return
        self.solver.set(0, "lbx", self.state._x)
        self.solver.set(0, "ubx", self.state._x)
        for stage in range(1, self.last_trust_stage + 1):
            self.solver.constraints_set(stage, "lbx", nominal[stage] - self.pose_half_width)
            self.solver.constraints_set(stage, "ubx", nominal[stage] + self.pose_half_width)

    def apply_slowdown(self, v_scale: float = 1.0, omega_scale: float = 1.0):
        """Apply runtime slowdown by scaling input bounds across all stages.
        - For differential model: scales v and omega bounds.
        - For ackermann model: scales speed (u0) and steering angle (u1).
        """
        try:
            if self.solver is None or self._nominal_lbu is None or self._nominal_ubu is None:
                return
            # Avoid redundant updates
            if (abs(v_scale - self._last_slowdown[0]) < 1e-6 and
                abs(omega_scale - self._last_slowdown[1]) < 1e-6):
                return

            lbu_scaled = self._nominal_lbu.copy()
            ubu_scaled = self._nominal_ubu.copy()

            # Scale linear speed bounds (index 0)
            lbu_scaled[0] = float(self._nominal_lbu[0]) * float(v_scale)
            ubu_scaled[0] = float(self._nominal_ubu[0]) * float(v_scale)

            # Scale turning bounds (index 1): omega for differential, steering for ackermann
            lbu_scaled[1] = float(self._nominal_lbu[1]) * float(omega_scale)
            ubu_scaled[1] = float(self._nominal_ubu[1]) * float(omega_scale)

            # Apply to all stages 0..N-1
            for i in range(int(self.N)):
                self.solver.set(i, "lbu", lbu_scaled)
                self.solver.set(i, "ubu", ubu_scaled)

            self._last_slowdown = (float(v_scale), float(omega_scale))
            if self.debug:
                rospy.loginfo_throttle(1.0, "MPC slowdown: v_scale=%.2f, turn_scale=%.2f",
                                       v_scale, omega_scale)
        except Exception as ex:
            rospy.logwarn_throttle(1.0, f"[MPC_OPTIMIZER] apply_slowdown failed: {ex}")

    def update_edge_clusters(self, clusters_A, clusters_B):
        with self._psdf_lock:
            self.psdf_wrapper.update_edge_clusters(clusters_A, clusters_B)

    def update_obstacles(self, obstacles_geo):
        """Load polygonal obstacles into the PSDF buffers."""
        if self.psdf_wrapper is not None:
            all_clusters_A = []
            all_clusters_B = []
            for obs_geo in obstacles_geo:
                edgesA, edgesB = polygon_to_edges(obs_geo)
                all_clusters_A.append(edgesA)
                all_clusters_B.append(edgesB)

            # Passing empty lists also clears all previous edges.
            limit = self.psdf_wrapper.K_max
            self.update_edge_clusters(all_clusters_A[:limit], all_clusters_B[:limit])
        else:
            rospy.logwarn("PSDF wrapper not initialized; skipping obstacle update")

    def add_obstacle_avoidance_constraint(self, param, system, obstacles_geo):

        self.update_obstacles(obstacles_geo)

        # Add obstacle avoidance constraint using PSDF model
        if self.psdf_model is not None and self.ocp is not None:
            # The stage parameter for phi already includes the tightening.
            constraint_expr = self.psdf_model(self.ocp.model.x) - param.d_safe

            # Set up nonlinear constraint
            self.ocp.constraints.constr_type = 'BGH'

            # Expose real-time Taylor coefficients as acados parameters.
            p_sym = self.psdf_model.get_sym_params()  # (np, 1)
            self.ocp.model.p = p_sym
            self.ocp.dims.np = p_sym.shape[0]
            # Provide default parameter values (will be overwritten each iteration)
            self.ocp.parameter_values = np.zeros((p_sym.shape[0], ))

            # Safety is imposed at every future pose, including stage N.
            self.ocp.model.con_h_expr = constraint_expr
            self.ocp.model.con_h_expr_e = constraint_expr
            self.ocp.constraints.lh = np.array([0.0])
            self.ocp.constraints.uh = np.array([1e8])  # effectively no upper bound
            self.ocp.constraints.lh_e = self.ocp.constraints.lh.copy()
            self.ocp.constraints.uh_e = self.ocp.constraints.uh.copy()

            if getattr(param, "use_soft_constraint", False):
                # Soften only the PSDF row. Both slack minima default to zero.
                self.ocp.constraints.idxsh = np.array([0])
                self.ocp.constraints.idxsh_e = np.array([0])
                slack_w = float(getattr(param, "slack_weight", 1e4))
                self.ocp.cost.Zl = np.array([slack_w])
                self.ocp.cost.Zu = np.array([slack_w])
                self.ocp.cost.zl = np.zeros(1)
                self.ocp.cost.zu = np.zeros(1)
                self.ocp.cost.Zl_e = self.ocp.cost.Zl.copy()
                self.ocp.cost.Zu_e = self.ocp.cost.Zu.copy()
                self.ocp.cost.zl_e = self.ocp.cost.zl.copy()
                self.ocp.cost.zu_e = self.ocp.cost.zu.copy()

        else:
            rospy.logwarn("PSDF model not initialized; skipping obstacle avoidance constraint")

    def add_warm_start(self, param, system):
        """Use the same nominal for the RTI iterate, pose bounds and PSDF."""
        if self._next_nominal is None:
            # ROS builds the solver before receiving odometry. Start from the
            # latest measurement, also after a failed solve, and roll out braking.
            states = np.empty((self.N + 1, self.nx))
            inputs = np.empty((self.N, self.nu))
            states[0] = self.state._x
            scale = self._last_slowdown[0]
            speed = np.clip(self.state._u[0], param.vmin * scale, param.vmax * scale)
            for stage in range(self.N):
                states[stage + 1], inputs[stage] = system.nominal_safe_controller(
                    states[stage], self.dt, speed, param.amin, param.amax
                )
                speed = inputs[stage, 0]
        else:
            states, inputs = self._next_nominal
            # Rebase the entire trajectory if measured yaw crossed +/- pi.
            turns = np.rint((self.state._x[2] - states[0, 2]) / (2 * np.pi))
            states[:, 2] += turns * (2 * np.pi)

        self.solver.set_flat("x", states.ravel())
        self.solver.set_flat("u", inputs.ravel())
        return states

    def _shifted_solution(self, solution):
        """Shift one stage and extend the terminal pose with the last input."""
        states = solution.get_state_trajectory().T
        inputs = solution.get_input_trajectory().T
        v, turn = inputs[-1]
        omega = v * np.tan(turn) / self.wheelbase if self.vehicle_model == 'ackermann' else turn

        # Classical RK4 for constant speed and yaw rate over one sampling period.
        x, y, yaw = states[-1]
        mid = yaw + 0.5 * self.dt * omega
        end = yaw + self.dt * omega
        step = self.dt * v / 6.0
        terminal = np.array([
            x + step * (np.cos(yaw) + 4 * np.cos(mid) + np.cos(end)),
            y + step * (np.sin(yaw) + 4 * np.sin(mid) + np.sin(end)),
            end,
        ])
        return np.vstack((states[1:], terminal)), np.vstack((inputs[1:], inputs[-1]))

    def setup(self, param, system, reference_trajectory, obstacles):
        """Setup the complete optimization problem"""
        self.debug = bool(getattr(param, "debug", False))
        self.param = param
        self._system = system
        self.set_state(system._state)

        if not self._is_initialized:
            # Setup the OCP Problem
            self.setup_ocp(param, reference_trajectory)
            self.initialize_psdf_model(
                system, obstacles, E_max=param.max_edges_per_cluster,
                K_max=param.max_clusters, device=param.device,
                backend=getattr(param, "psdf_backend", "auto"),
            )
            self.add_obstacle_avoidance_constraint(param, system, obstacles)
            # Create the acados solver
            self.create_solver()
            self._is_initialized = True

        else:
            # Set the reference trajectory
            self.set_reference_trajectory(reference_trajectory)
            # ROS obstacle callbacks update the PSDF buffers separately.

    def _log_debug_diagnostics(self, solve_time):
        """Log solver diagnostics and evaluate PSDF at most once per wall second."""
        if not self.debug:
            return
        now = time.monotonic()
        if self._last_debug_log is not None and now - self._last_debug_log < 1.0:
            return
        self._last_debug_log = now

        rospy.loginfo("MPC solve time: %.6fs", solve_time)
        if self.state is None:
            return
        rospy.loginfo("MPC state: %s, control: %s", self.state._x, self.state._u)
        if self.psdf_model is None:
            return
        try:
            with self._psdf_lock, torch.no_grad():
                sdf_value = self.psdf_model.get_params(self.state._x)[3]
            rospy.loginfo("Signed distance at current state: %.6f", sdf_value)
        except Exception as exc:
            rospy.logwarn("Failed to evaluate distance diagnostics: %s", exc)

    def _query_and_update_bounds(self, nominal):
        """Prepare the distance linearization and pose bounds under the scene lock."""
        # Wall latency until the CPU can use phi and its gradient. On CUDA
        # independent acados work runs while the query is pending.
        query_started = time.perf_counter()
        pending = self.psdf_model.start_params(nominal)
        try:
            self._update_state_bounds(nominal)
        finally:
            # Drain even if a setter fails before the next callback or solve.
            if pending is not None:
                params = pending.finish(dtype=float)
        if pending is None:
            query_started = time.perf_counter()
            params = self.psdf_model.get_params(nominal).astype(float, copy=False)
        self.last_query_sec = time.perf_counter() - query_started
        return params

    def solve_nlp(self):
        """Linearize about the RTI nominal and solve using the measured x0."""
        start = time.perf_counter()
        nominal = self.add_warm_start(self.param, self._system)
        # One N+1 query, including the terminal pose. Keep the same obstacle
        # snapshot through the asynchronous read and the decision to tighten.
        with self._psdf_lock:
            params = self._query_and_update_bounds(nominal)
            active_clusters = self.psdf_wrapper.active_clusters
            self.last_active_clusters = active_clusters
        if active_clusters > 0:
            # [pose, phi, gradient]. Tighten only the intercept on stages 1..Ntr
            # (Eqs. 20-23). Never relax the row in deep penetration.
            phi = params[1:self.last_trust_stage + 1, 3]
            gamma = 0.5 * (self.r_max + phi) * self.rho_theta**2 + self.rho_p * self.rho_theta
            phi -= np.maximum(gamma, 0.0)
        self.solver.set_flat("p", params.ravel())

        status = self.solver.solve()
        solve_time = time.perf_counter() - start

        # Record solver time
        self.solver_times.append(solve_time)
        self._log_debug_diagnostics(solve_time)

        solution = AcadosSolution(self.solver, self.N, self.variables, status)
        self._next_nominal = self._shifted_solution(solution) if status == 0 else None
        if status != 0:
            rospy.logwarn("Acados solver failed with status %s", status)
        return solution

    def solve(self, state, reference_trajectory):
        """
        Solve the optimization problem with given state and reference trajectory.

        Args:
            state: Current state vector [x, y, theta]
            reference_trajectory: Reference trajectory for MPC

        Returns:
            tuple: (success, u_opt, x_traj, info) where:
                success: bool indicating if solve was successful
                u_opt: [speed, yaw rate] or [speed, steering angle]
                x_traj: optimized state trajectory with shape (nx, N+1)
                info: additional solver information
        """
        # A failure before the distance query must not reuse the previous count.
        self.last_active_clusters = None
        self.last_query_sec = None
        try:
            # Set current state
            self.set_state(state)

            # Set reference trajectory
            self.set_reference_trajectory(reference_trajectory)

            # Solve the optimization problem
            solution = self.solve_nlp()

            # Extract trajectories
            x_traj = solution.get_state_trajectory()
            u_traj = solution.get_input_trajectory()

            if u_traj is not None and u_traj.size > 0:
                u0 = u_traj[:, 0]
                u_opt = [float(u0[i]) for i in range(min(len(u0), self.nu))]

                # Check solver status
                stats = solution.stats()
                success = stats.get('return_status', 'failure') == 'success'
                if not success:
                    u_opt = [0.0, 0.0]

                info = {
                    'solver_time': getattr(self, 'solver_times', [0])[-1] if hasattr(self, 'solver_times') else 0,
                    'status': stats.get('return_status', 'unknown'),
                    'vehicle_model': self.vehicle_model
                }
                if self.vehicle_model == 'ackermann':
                    info['steering_cmd'] = float(u_opt[1]) if len(u_opt) > 1 else 0.0

                return success, u_opt, x_traj, info
            else:
                rospy.logwarn("[MPC_OPTIMIZER] Solve failed: No solution found")
                return False, [0.0, 0.0], None, {'error': 'No solution found'}

        except Exception as e:
            self._next_nominal = None
            rospy.logerr(f"[MPC_OPTIMIZER] Exception in solve: {str(e)}")
            import traceback
            traceback.print_exc()
            return False, [0.0, 0.0], None, {'error': str(e)}

    def initialize_psdf_model(self, system, obstacles, E_max=100, K_max=50, device=None, *,
                              backend="auto"):
        """
        Initialize the collision query from the robot footprint.

        Args:
            system: robot system with geometry
            obstacles: initial obstacles list
            E_max: maximum number of edges to handle
            K_max: maximum number of clusters to handle
            device: torch device (defaults to CUDA when available, CPU otherwise)
            backend: auto (prefer fused CUDA), cuda, torch, psdf_cpu or gjk_epa_cpu
        """
        if getattr(system, "_geometry", None) is None:
            raise ValueError("System must have a polygonal footprint")
        vertices = system._geometry.get_ccw_vertices()
        self.r_max = float(np.linalg.norm(vertices, axis=1).max())
        if backend in CPU_BACKENDS:
            self.device = "cpu"
            self.psdf_wrapper = CpuDistanceWrapper(vertices, K_max, E_max, backend)
        else:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.psdf_wrapper = PSDFWrapper(
                verts=torch.tensor(vertices, dtype=torch.float32, device=self.device),
                E_max=E_max,
                K_max=K_max,
                device=self.device,
                backend=backend,
                graph_batch_size=self.N + 1 if self.N is not None else None,
            )
            self.psdf_wrapper.warmup_mpc()

        # The wrapper returns both distance and analytic gradient without autograd.
        self.psdf_model = AnalyticPSDFCasADi(self.psdf_wrapper, device=self.device)


class AcadosSolution:
    """Snapshot the solved trajectories once for both the caller and RTI shift."""

    def __init__(self, solver, N, variables, status):
        self.solver = solver
        self.N = N
        self.variables = variables
        self.status = status
        self._states = solver.get_flat("x").reshape(N + 1, -1).T
        self._inputs = solver.get_flat("u").reshape(N, -1).T

    def value(self, var_expr):
        """Get the value of a variable expression"""
        if var_expr == "x":
            return self._states
        elif var_expr == "u":
            return self._inputs
        else:
            raise NotImplementedError("Only 'x' and 'u' supported in AcadosSolution.value")

    def get_state_trajectory(self):
        """Get the optimized state trajectory"""
        return self.value("x")

    def get_input_trajectory(self):
        """Get the optimized input trajectory"""
        return self.value("u")

    def stats(self):
        """Get solver statistics"""
        return {
            "return_status": "success" if int(self.status) == 0 else "failure",
            "status_code": int(self.status)
        }

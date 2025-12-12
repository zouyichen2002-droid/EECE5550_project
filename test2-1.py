import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================
# 1. Global System Parameters
# ==========================================
dt = 0.2
N = 10     # Slightly increased horizon for better look-ahead
gamma = 0.4 

# State: [x, y, vx, vy], Input: [ax, ay]
n_states = 4
n_inputs = 2

# Discrete Time System Matrices
A = np.array([
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
])
B = np.array([
    [0.5 * dt**2, 0],
    [0, 0.5 * dt**2],
    [dt, 0],
    [0, dt]
])

# Weights
Q = 10 * np.eye(4)
R = 1 * np.eye(2)
P = 100 * np.eye(4)

# Constraints
x_max = 6
u_max = 1

# [cite_start]--- DEFINING MULTIPLE OBSTACLES [cite: 341] ---
# Defined as a list of dictionaries for scalability
obstacles = [
    # Original obstacle (Large, middle)
    {'x': -2.0, 'y': -2.25, 'r': 1.5},
    # New obstacle (Smaller, blocking the direct path early on)
    {'x': -4.0, 'y': -4.0, 'r': 0.8}
]

# Start and Goal
x_start = np.array([-5, -5, 0, 0])
x_goal = np.array([0, 0, 0, 0])

# ==========================================
# 2. Solver Function
# ==========================================
def solve_mpc_cbf(current_state, obs_list):
    """
    Solves MPC with CBF constraints for a list of obstacles
    """
    opti = ca.Opti()

    # Variables
    X = opti.variable(n_states, N + 1)
    U = opti.variable(n_inputs, N)

    # Initial State Constraint
    opti.subject_to(X[:, 0] == current_state)

    cost = 0

    for k in range(N):
        # [cite_start]--- Dynamics [cite: 154] ---
        state_next = ca.mtimes(A, X[:, k]) + ca.mtimes(B, U[:, k])
        opti.subject_to(X[:, k+1] == state_next)

        # [cite_start]--- Input/State Constraints [cite: 155] ---
        opti.subject_to(opti.bounded(-x_max, X[:, k], x_max))
        opti.subject_to(opti.bounded(-u_max, U[:, k], u_max))

        # [cite_start]--- Cost Function [cite: 152] ---
        cost += ca.mtimes([X[:, k].T, Q, X[:, k]]) + ca.mtimes([U[:, k].T, R, U[:, k]])

        # ==========================================================
        # [cite_start]--- Multi-Obstacle CBF Loop [cite: 158] ---
        # We apply the barrier condition for EVERY obstacle in the list
        # ==========================================================
        for obs in obs_list:
            # Calculate h(x) for the specific obstacle
            # h(x) = (x - x_obs)^2 + (y - y_obs)^2 - r^2
            h_next = (X[0, k+1] - obs['x'])**2 + (X[1, k+1] - obs['y'])**2 - obs['r']**2
            h_curr = (X[0, k] - obs['x'])**2 + (X[1, k] - obs['y'])**2 - obs['r']**2
            
            # Enforce decay constraint: h_{k+1} >= (1 - gamma) * h_k
            opti.subject_to(h_next >= (1 - gamma) * h_curr)

    # Terminal Cost
    cost += ca.mtimes([X[:, N].T, P, X[:, N]])
    
    opti.minimize(cost)
    
    # Solver Options (Silence output)
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.tol': 1e-4}
    opti.solver('ipopt', opts)

    try:
        sol = opti.solve()
        return sol.value(U[:, 0]), True
    except RuntimeError:
        return np.zeros(n_inputs), False

# ==========================================
# 3. Main Simulation Loop
# ==========================================
def run_simulation():
    print(f"Starting Simulation with {len(obstacles)} obstacles...")
    
    history_x = [x_start]
    current_x = x_start
    
    max_steps = 150
    
    for t in range(max_steps):
        u_opt, feasible = solve_mpc_cbf(current_x, obstacles)
        
        if not feasible:
            print(f"Infeasible at step {t}. Stopping.")
            break
            
        # System evolution
        next_x = A @ current_x + B @ u_opt
        history_x.append(next_x)
        current_x = next_x
        
        # Check Goal
        if np.linalg.norm(current_x[:2] - x_goal[:2]) < 0.1:
            print(f"Goal reached at step {t}!")
            break
            
    return np.array(history_x)

# ==========================================
# 4. Visualization
# ==========================================
traj = run_simulation()

fig, ax = plt.subplots(figsize=(10, 10))

# Loop to draw all obstacles
for i, obs in enumerate(obstacles):
    circle = patches.Circle((obs['x'], obs['y']), obs['r'], 
                            linewidth=1, edgecolor='r', facecolor='orange', alpha=0.4, 
                            label='Obstacles' if i == 0 else None)
    ax.add_patch(circle)
    ax.text(obs['x'], obs['y'], f'Obs {i+1}', ha='center', va='center', fontweight='bold')

# Draw Trajectory
ax.plot(traj[:, 0], traj[:, 1], 'k.-', linewidth=2, label='MPC-CBF Trajectory')

# Draw Start/Goal
ax.scatter(x_start[0], x_start[1], c='blue', marker='D', s=100, label='Start')
ax.scatter(x_goal[0], x_goal[1], c='green', marker='*', s=150, label='Goal')

ax.set_xlim(-6, 1)
ax.set_ylim(-6, 1)
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title(f'Multi-Obstacle MPC-CBF Simulation\nRef: Paper Eq (6) & (10f)')
ax.legend()
ax.grid(True)

plt.show()
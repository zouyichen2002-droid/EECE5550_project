import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================
# 1. Parameters
# ==========================================
dt = 0.2
N = 10     
gamma = 0.4 

n_states = 4
n_inputs = 2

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

Q = 10 * np.eye(4)
R = 1 * np.eye(2)
P = 100 * np.eye(4)

x_max = 6
u_max = 1

# --- OBSTACLE DEFINITIONS ---
obstacles = [
    # 1. Square: defined by center (x,y) and 'size' (half-width)
    {'type': 'square', 'x': -4.0, 'y': -4.0, 'size': 0.8},
    
    # 2. Circle: defined by center and radius 'r'
    {'type': 'circle', 'x': -2.0, 'y': -2.25, 'r': 1.2},
    
    # 3. Triangle: For solver stability, we approximate its collision
    #    boundary as a circle 'r', but visualize it as a triangle.
    {'type': 'triangle', 'x': -0.5, 'y': -1.0, 'r': 0.6}
]

x_start = np.array([-5, -5, 0, 0])
x_goal = np.array([0, 0, 0, 0])

# ==========================================
# 2. Solver
# ==========================================
def solve_mpc_cbf(current_state, obs_list):
    opti = ca.Opti()

    X = opti.variable(n_states, N + 1)
    U = opti.variable(n_inputs, N)

    opti.subject_to(X[:, 0] == current_state)
    cost = 0

    for k in range(N):
        state_next = ca.mtimes(A, X[:, k]) + ca.mtimes(B, U[:, k])
        opti.subject_to(X[:, k+1] == state_next)
        opti.subject_to(opti.bounded(-x_max, X[:, k], x_max))
        opti.subject_to(opti.bounded(-u_max, U[:, k], u_max))
        
        cost += ca.mtimes([X[:, k].T, Q, X[:, k]]) + ca.mtimes([U[:, k].T, R, U[:, k]])

        # --- SHAPE-SPECIFIC CBF ---
        for obs in obs_list:
            if obs['type'] == 'circle' or obs['type'] == 'triangle':
                # Standard Quadratic CBF: (x-xc)^2 + (y-yc)^2 - r^2 >= 0
                h_next = (X[0, k+1] - obs['x'])**2 + (X[1, k+1] - obs['y'])**2 - obs['r']**2
                h_curr = (X[0, k] - obs['x'])**2 + (X[1, k] - obs['y'])**2 - obs['r']**2
                opti.subject_to(h_next >= (1 - gamma) * h_curr)
                
            elif obs['type'] == 'square':
                # Quartic CBF (Superellipse): ((x-xc)/a)^4 + ((y-yc)/a)^4 - 1 >= 0
                a = obs['size'] # half-width
                h_next = ((X[0, k+1] - obs['x'])/a)**4 + ((X[1, k+1] - obs['y'])/a)**4 - 1
                h_curr = ((X[0, k] - obs['x'])/a)**4 + ((X[1, k] - obs['y'])/a)**4 - 1
                opti.subject_to(h_next >= (1 - gamma) * h_curr)

    cost += ca.mtimes([X[:, N].T, P, X[:, N]])
    opti.minimize(cost)
    
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.tol': 1e-4}
    opti.solver('ipopt', opts)

    try:
        sol = opti.solve()
        return sol.value(U[:, 0]), True
    except RuntimeError:
        return np.zeros(n_inputs), False

# ==========================================
# 3. Main Loop
# ==========================================
def run_simulation():
    print(f"Simulating Shapes...")
    history_x = [x_start]
    current_x = x_start
    
    for t in range(100):
        u_opt, feasible = solve_mpc_cbf(current_x, obstacles)
        if not feasible: break
        
        next_x = A @ current_x + B @ u_opt
        history_x.append(next_x)
        current_x = next_x
        
        if np.linalg.norm(current_x[:2] - x_goal[:2]) < 0.1:
            print("Goal Reached!")
            break
            
    return np.array(history_x)

# ==========================================
# 4. Visualization
# ==========================================
if __name__ == "__main__":
    traj = run_simulation()
    fig, ax = plt.subplots(figsize=(10, 10))

    for obs in obstacles:
        if obs['type'] == 'circle':
            p = patches.Circle((obs['x'], obs['y']), obs['r'], color='orange', alpha=0.4)
            ax.add_patch(p)
            ax.text(obs['x'], obs['y'], 'Circle', ha='center', va='center')
            
        elif obs['type'] == 'square':
            xy = (obs['x'] - obs['size'], obs['y'] - obs['size'])
            p = patches.Rectangle(xy, 2*obs['size'], 2*obs['size'], color='purple', alpha=0.4)
            ax.add_patch(p)
            ax.text(obs['x'], obs['y'], 'Square', ha='center', va='center', color='white')
            
        elif obs['type'] == 'triangle':
            r = obs['r']
            # Simple Equilateral Triangle drawing
            v1 = [obs['x'], obs['y'] + r]
            v2 = [obs['x'] - r*0.866, obs['y'] - r*0.5]
            v3 = [obs['x'] + r*0.866, obs['y'] - r*0.5]
            p = patches.Polygon([v1, v2, v3], color='green', alpha=0.4)
            ax.add_patch(p)
            ax.text(obs['x'], obs['y']-0.1, 'Triangle', ha='center', va='center')

    ax.plot(traj[:, 0], traj[:, 1], 'k.-', linewidth=2, label='Trajectory')
    ax.scatter(x_start[0], x_start[1], c='blue', marker='D', s=100, label='Start')
    ax.scatter(x_goal[0], x_goal[1], c='green', marker='*', s=150, label='Goal')

    ax.set_xlim(-6, 2)
    ax.set_ylim(-6, 2)
    ax.legend()
    ax.grid(True)
    plt.title('MPC-CBF with Different Shapes')
    plt.show()
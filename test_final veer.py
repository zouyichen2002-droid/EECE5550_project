import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time

# ==========================================
# 1. 最终版控制器类 (含 Soft Constraints)
# ==========================================
class Controller:
    def __init__(self, method_name, N, gamma_type='fixed', fixed_gamma_val=0.5, safety_margin=0.0):
        self.method_name = method_name
        self.N = N
        self.dt = 0.2
        self.gamma_type = gamma_type 
        self.fixed_gamma_val = fixed_gamma_val
        self.safety_margin = safety_margin
        
        self.n_states = 4
        self.n_inputs = 2
        self.obs = {'x': -2.0, 'y': -2.25, 'r': 1.5}
        
        self.prev_U = np.zeros((self.n_inputs, self.N))
        self.prev_X = np.zeros((self.n_states, self.N + 1))
        
        self._build_solver()

    def _build_solver(self):
        self.opti = ca.Opti()
        
        self.X = self.opti.variable(self.n_states, self.N + 1)
        self.U = self.opti.variable(self.n_inputs, self.N)
        self.Slacks = self.opti.variable(self.N) # 松弛变量
        
        self.p_x_curr = self.opti.parameter(self.n_states)
        self.p_gamma  = self.opti.parameter()
        
        dt = self.dt
        A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        B = np.array([[0.5*dt**2, 0], [0, 0.5*dt**2], [dt, 0], [0, dt]])
        
        Q = 10 * np.eye(4)
        R = 1 * np.eye(2)
        P = 100 * np.eye(4)
        W_SLACK = 1000000 

        cost = 0
        self.opti.subject_to(self.X[:, 0] == self.p_x_curr)

        for k in range(self.N):
            state_next = ca.mtimes(A, self.X[:, k]) + ca.mtimes(B, self.U[:, k])
            self.opti.subject_to(self.X[:, k+1] == state_next)
            self.opti.subject_to(self.opti.bounded(-5, self.X[:, k], 5))
            self.opti.subject_to(self.opti.bounded(-1, self.U[:, k], 1))
            
            cost += ca.mtimes([self.X[:, k].T, Q, self.X[:, k]]) + ca.mtimes([self.U[:, k].T, R, self.U[:, k]])
            cost += W_SLACK * self.Slacks[k]**2
            self.opti.subject_to(self.Slacks[k] >= 0)

            eff_r = self.obs['r'] + self.safety_margin
            h_next = (self.X[0, k+1] - self.obs['x'])**2 + (self.X[1, k+1] - self.obs['y'])**2 - eff_r**2
            h_curr = (self.X[0, k] - self.obs['x'])**2 + (self.X[1, k] - self.obs['y'])**2 - eff_r**2
            
            if self.method_name == 'MPC-DC':
                self.opti.subject_to(h_next >= 0.0 - self.Slacks[k])
            else:
                self.opti.subject_to(h_next >= (1 - self.p_gamma) * h_curr - self.Slacks[k])

        cost += ca.mtimes([self.X[:, self.N].T, P, self.X[:, self.N]])
        self.opti.minimize(cost)

        p_opts = {'expand': True}
        s_opts = {'max_iter': 500, 'print_level': 0, 'sb': 'yes', 'tol': 1e-4, 'acceptable_tol': 1e-2}
        self.opti.solver('ipopt', p_opts, s_opts)

    def solve(self, current_state, adaptive_gamma_val=None):
        self.opti.set_value(self.p_x_curr, current_state)
        
        # 确定这一步真正使用的 Gamma 值
        if self.gamma_type == 'fixed':
            use_gamma = self.fixed_gamma_val
        else:
            use_gamma = adaptive_gamma_val if adaptive_gamma_val is not None else 0.5
            
        self.opti.set_value(self.p_gamma, use_gamma)
        self.opti.set_initial(self.X, self.prev_X)
        self.opti.set_initial(self.U, self.prev_U)
        self.opti.set_initial(self.Slacks, 0)

        try:
            sol = self.opti.solve()
            self.prev_X = sol.value(self.X)
            self.prev_U = sol.value(self.U)
            # 【修改点】返回 use_gamma 以便绘图
            return sol.value(self.U[:, 0]), True, use_gamma
        except RuntimeError:
            return np.array([0.0, 0.0]), False, use_gamma

# ==========================================
# 2. 辅助函数
# ==========================================
def get_adaptive_gamma(state, obs):
    dist = np.linalg.norm(state[:2] - np.array([obs['x'], obs['y']])) - obs['r']
    return np.interp(dist, [0.5, 3.0], [0.2, 0.9])

# ==========================================
# 3. 实验配置
# ==========================================
configs = [
    {'name': 'MPC-DC (Baseline)', 'N': 12, 'method': 'MPC-DC', 'g_type': 'fixed', 'val': 1.0, 'margin': 0.0},
    {'name': 'DCLF-DCBF (N=1)',   'N': 1,  'method': 'DCLF-DCBF', 'g_type': 'fixed', 'val': 0.5, 'margin': 0.0},
    {'name': 'MPC-CBF (Fixed)',   'N': 12, 'method': 'MPC-CBF', 'g_type': 'fixed', 'val': 0.4, 'margin': 0.0},
    {'name': 'Adaptive (Ours)',   'N': 12, 'method': 'MPC-CBF', 'g_type': 'adaptive', 'val': None, 'margin': 0.2}
]

# ==========================================
# 4. 运行仿真
# ==========================================
def run_comparison():
    results = []
    x_start = np.array([-5, -5, 0, 0])
    x_goal = np.array([0, 0, 0, 0])
    
    for cfg in configs:
        print(f"Running {cfg['name']} ...")
        ctrl = Controller(cfg['method'], cfg['N'], cfg['g_type'], cfg['val'], cfg['margin'])
        
        curr = x_start.copy()
        traj = [curr]
        dists = []
        gammas = [] # 【修改点】新增列表记录 Gamma
        
        comp_times = []
        path_length = 0.0
        
        success = False
        status = "Running"
        
        for t in range(150):
            g_adapt = get_adaptive_gamma(curr, ctrl.obs)
            
            t0 = time.time()
            # 【修改点】接收返回的 g_used
            u, feasible, g_used = ctrl.solve(curr, g_adapt)
            t1 = time.time()
            
            gammas.append(g_used) # 记录
            comp_times.append((t1 - t0) * 1000)
            
            if not feasible:
                u = np.array([-1.0 * np.sign(curr[2]), -1.0 * np.sign(curr[3])])
                status = "Emergency Brake"
            
            prev_pos = curr[:2].copy()
            
            dt = 0.2
            A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
            B = np.array([[0.5*dt**2, 0], [0, 0.5*dt**2], [dt, 0], [0, dt]])
            curr = A @ curr + B @ u
            traj.append(curr)
            path_length += np.linalg.norm(curr[:2] - prev_pos)
            
            d = np.linalg.norm(curr[:2] - np.array([-2.0, -2.25])) - 1.5
            dists.append(d)
            
            if d < 0: status = "Collision"
            if np.linalg.norm(curr[:2] - x_goal[:2]) < 0.1:
                success = True
                status = "Success"
                break
        
        results.append({
            'cfg': cfg, 'traj': np.array(traj), 'dists': np.array(dists),
            'gammas': np.array(gammas), # 保存 Gamma 数据
            'status': status, 'min_dist': np.min(dists),
            'avg_time': np.mean(comp_times), 'path_len': path_length
        })
        
    return results

# ==========================================
# 5. 绘图 (布局改为 2x2)
# ==========================================
res_list = run_comparison()

fig = plt.figure(figsize=(16, 10))

# --- 图 1 (左上): 轨迹对比 ---
ax1 = fig.add_subplot(2, 2, 1)
obs = patches.Circle((-2, -2.25), 1.5, color='orange', alpha=0.3, label='Obstacle')
ax1.add_patch(obs)
ours_margin = configs[3]['margin']
ax1.add_patch(patches.Circle((-2, -2.25), 1.5 + ours_margin, fill=False, edgecolor='blue', linestyle=':', label='Ours Margin'))

colors = ['red', 'gray', 'green', 'blue']
styles = ['-.', '--', '--', '-']
widths = [1.5, 1.5, 1.5, 2.5]

for i, res in enumerate(res_list):
    ax1.plot(res['traj'][:,0], res['traj'][:,1], color=colors[i], ls=styles[i], lw=widths[i], label=res['cfg']['name'])

ax1.scatter([-5], [-5], c='k', marker='D', label='Start')
ax1.scatter([0], [0], c='r', marker='D', label='Goal')
ax1.set_title("1. Trajectory Comparison")
ax1.legend(loc='lower right', fontsize=9)
ax1.grid(True)
ax1.set_aspect('equal')

# --- 图 2 (右上): 距离对比 ---
ax2 = fig.add_subplot(2, 2, 2)
for i, res in enumerate(res_list):
    ax2.plot(res['dists'], color=colors[i], ls=styles[i], lw=widths[i], label=res['cfg']['name'])
ax2.axhline(0, color='k', linewidth=1.5, label='Collision')
ax2.axhline(ours_margin, color='blue', linestyle=':', label='Target Margin')
ax2.set_title("2. Distance to Obstacle")
ax2.grid(True)
ax2.set_ylabel("Distance (m)")
ax2.set_ylim(-0.5, 2.5)

# --- 图 3 (左下): Gamma 变化趋势 (新增!) ---
ax3 = fig.add_subplot(2, 2, 3)
for i, res in enumerate(res_list):
    # MPC-DC 实际上不用 Gamma，我们可以不画或者画成透明的
    if res['cfg']['method'] == 'MPC-DC':
        continue 
        
    ax3.plot(res['gammas'], color=colors[i], ls=styles[i], lw=widths[i], label=res['cfg']['name'])

ax3.set_title("3. Adaptive Gamma Strategy")
ax3.set_ylabel("Gamma Value ($\gamma$)")
ax3.set_xlabel("Time Steps")
ax3.set_ylim(0, 1.0)
ax3.grid(True)
ax3.legend(loc='upper right', fontsize=9)

# --- 图 4 (右下): 数据表格 ---
ax4 = fig.add_subplot(2, 2, 4)
ax4.axis('off')
cols = ["Method", "N", "Gamma", "Time(ms)", "Path(m)", "MinDist", "Result"]
cell_text = []

for res in res_list:
    cfg = res['cfg']
    if cfg['method'] == 'MPC-DC': gamma_str = "N/A"
    elif cfg['g_type'] == 'fixed': gamma_str = f"{cfg['val']}"
    else: gamma_str = "Adapt"
        
    min_d = res['min_dist']
    if min_d < 0: res_str = "COLLISION"; c="#FFCCCC"
    elif min_d < 0.05: res_str = "Risky"; c="#FFF4CC"
    else: res_str = "SAFE"; c="#CCFFCC"
        
    row = [cfg['name'], f"{cfg['N']}", gamma_str, f"{res['avg_time']:.1f}", f"{res['path_len']:.2f}", f"{min_d:.4f}", res_str]
    cell_text.append(row)

table = ax4.table(cellText=cell_text, colLabels=cols, loc='center', cellLoc='center')
table.scale(1, 1.8)
table.auto_set_font_size(False)
table.set_fontsize(10)
# 表头灰色
for (row, col), cell in table.get_celld().items():
    if row == 0: cell.set_facecolor('#E0E0E0')

ax4.set_title("4. Quantitative Metrics", pad=20)

plt.tight_layout()
plt.show()
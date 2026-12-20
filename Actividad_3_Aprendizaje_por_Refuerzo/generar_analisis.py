"""
Tarea Complementaria 3 — Aprendizaje por Refuerzo (Q-Learning)
Parte A: Diagnóstico del agente roto en CartPole-v1
Parte B: Nuevo entorno MountainCar-v0
Parte C: Entorno propio simulado en Python puro (Gestión de Inventario MDP)
Autor: Carlos Antonio Alvaro Torres · ESPOCH · Ingeniería de Software (7mo Semestre)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gymnasium as gym

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figuras")
os.makedirs(FIG_DIR, exist_ok=True)

SEED = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "savefig.dpi": 210,
    "savefig.bbox": "tight",
})


def moving_average(x, window=100):
    arr = np.asarray(x, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


# =============================================================================
# PARTE A — DIAGNÓSTICO DEL AGENTE ROTO (CartPole-v1)
# =============================================================================
print("=== PARTE A: CartPole-v1 (Roto vs Corregido) ===")

N_BINS = 10
limites_cp = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
bins_cp = [np.linspace(l, h, N_BINS - 1) for l, h in limites_cp]


def disc_cp(obs):
    return tuple(int(np.digitize(obs[i], bins_cp[i])) for i in range(4))


# 1) Agente ROTO (lógica exacta del enunciado con los 4 errores conceptuales)
env = gym.make("CartPole-v1")
Q_roto = np.zeros([N_BINS] * 4 + [2])
ALPHA = 0.1; GAMMA = 0.0; EPSILON = 1.0; EPS_MIN = 0.01; EPS_DECAY = 1.0
rewards_roto = []

for ep in range(3000):
    obs, _ = env.reset(seed=SEED + ep)
    s = disc_cp(obs); total = 0; done = False
    while not done:
        a = np.argmax(Q_roto[s])  # Error 3: siempre explotar (sin exploración epsilon-greedy)
        obs2, r, done, trunc, _ = env.step(a)
        s2 = disc_cp(obs2); done = done or trunc
        # Error 1 (GAMMA=0.0) y Error 4 (falta Q[s][a] + ...)
        Q_roto[s][a] = ALPHA * (r + GAMMA * np.max(Q_roto[s2]) - Q_roto[s][a])
        s = s2; total += r
    rewards_roto.append(total)
env.close()

# 2) Agente CORREGIDO (los 4 errores resueltos)
env = gym.make("CartPole-v1")
rng_cp = np.random.default_rng(SEED)
Q_corr = np.zeros([N_BINS] * 4 + [2])
ALPHA_C = 0.15
GAMMA_C = 0.99          # Corrección 1: valorar recompensas futuras (retorno G_t)
EPSILON_C = 1.0
EPS_MIN_C = 0.02
EPS_DECAY_C = 0.9985    # Corrección 2: decaimiento gradual de exploración
rewards_corr = []
eps_history_cp = []

for ep in range(3000):
    obs, _ = env.reset(seed=SEED + ep)
    s = disc_cp(obs); total = 0; done = False
    while not done:
        # Corrección 3: política epsilon-greedy (explorar vs explotar)
        if rng_cp.random() < EPSILON_C:
            a = int(rng_cp.integers(0, 2))
        else:
            a = int(np.argmax(Q_corr[s]))
        obs2, r, terminated, truncated, _ = env.step(a)
        s2 = disc_cp(obs2)
        done = terminated or truncated
        # Corrección 4: actualización incremental de Bellman (sumando Q_corr[s][a])
        target = r if terminated else r + GAMMA_C * np.max(Q_corr[s2])
        Q_corr[s][a] += ALPHA_C * (target - Q_corr[s][a])
        s = s2; total += r
    rewards_corr.append(total)
    eps_history_cp.append(EPSILON_C)
    EPSILON_C = max(EPS_MIN_C, EPSILON_C * EPS_DECAY_C)
env.close()

# Evaluación en 20 episodios sin exploración (epsilon = 0)
def eval_cartpole(Q_table, n_ep=20):
    e = gym.make("CartPole-v1")
    scores = []
    for i in range(n_ep):
        obs, _ = e.reset(seed=10000 + i)
        s = disc_cp(obs); total = 0; done = False
        while not done:
            a = int(np.argmax(Q_table[s]))
            obs2, r, term, trunc, _ = e.step(a)
            s = disc_cp(obs2); total += r; done = term or trunc
        scores.append(float(total))
    e.close()
    return {
        "mean": round(float(np.mean(scores)), 2),
        "max": round(float(np.max(scores)), 2),
        "min": round(float(np.min(scores)), 2),
        "std": round(float(np.std(scores)), 2),
    }

eval_roto = eval_cartpole(Q_roto, 20)
eval_corr = eval_cartpole(Q_corr, 20)
print("Eval 20 ep (sin exploración) — Roto:     ", eval_roto)
print("Eval 20 ep (sin exploración) — Corregido:", eval_corr)

# Punto aproximado donde la media móvil del corregido supera 100 pasos (útil para Pregunta 21)
ma_roto = moving_average(rewards_roto, 100)
ma_corr = moving_average(rewards_corr, 100)
ep_despegue = int(np.argmax(ma_corr > 100)) + 100 if np.any(ma_corr > 100) else 1500
eps_en_despegue = round(float(eps_history_cp[min(ep_despegue, len(eps_history_cp) - 1)]), 3)
print(f"Despegue de aprendizaje (>100 pasos): episodio ~{ep_despegue}, epsilon ~{eps_en_despegue}")

# Gráfico Parte A: Roto vs Corregido (media móvil de 100 episodios)
fig, ax = plt.subplots(figsize=(9.2, 4.9))
x_ma = np.arange(100, len(rewards_corr) + 1)
ax.plot(np.arange(1, len(rewards_corr) + 1), rewards_corr, color="#93C5FD", alpha=0.22, linewidth=0.7)
ax.plot(x_ma, ma_roto, color="#DC2626", linewidth=2.3, label=f"Agente Roto (media móvil 100 ep · eval: {eval_roto['mean']})")
ax.plot(x_ma, ma_corr, color="#0A6E3A", linewidth=2.4, label=f"Agente Corregido (media móvil 100 ep · eval: {eval_corr['mean']})")
ax.axvline(ep_despegue, color="#D97706", linestyle="--", linewidth=1.4,
           label=f"Despegue (~ep {ep_despegue}, ε ≈ {eps_en_despegue})")
ax.set_xlabel("Episodio de entrenamiento")
ax.set_ylabel("Recompensa acumulada (pasos en pie)")
ax.set_title("Parte A: CartPole-v1 — Agente Roto vs. Agente Corregido (Media Móvil 100 ep.)")
ax.legend(loc="upper left", frameon=True, facecolor="white")
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "parte_a_roto_vs_corregido.png"))
plt.close()


# =============================================================================
# PARTE B — NUEVO ENTORNO: MountainCar-v0
# =============================================================================
print("\n=== PARTE B: MountainCar-v0 ===")
env_mc = gym.make("MountainCar-v0")
obs_low = env_mc.observation_space.low
obs_high = env_mc.observation_space.high
n_actions_mc = env_mc.action_space.n
print("Espacio observaciones:", env_mc.observation_space, "| low:", obs_low, "| high:", obs_high)
print("Espacio acciones:", env_mc.action_space)

# 5 episodios aleatorios
rng_mc_rand = np.random.default_rng(SEED)
rand_mc_rewards = []
for i in range(5):
    obs, _ = env_mc.reset(seed=SEED + i)
    tot = 0; done = False
    while not done:
        a = int(rng_mc_rand.integers(0, n_actions_mc))
        obs, r, term, trunc, _ = env_mc.step(a)
        tot += r; done = term or trunc
    rand_mc_rewards.append(float(tot))
print("5 episodios aleatorios en MountainCar-v0:", rand_mc_rewards)

# Discretización 20x20 -> 400 estados x 3 acciones = 1,200 entradas en Q-table
MC_BINS = (20, 20)
mc_low0, mc_low1 = float(obs_low[0]), float(obs_low[1])
mc_scale0 = (MC_BINS[0] - 1) / float(obs_high[0] - obs_low[0])
mc_scale1 = (MC_BINS[1] - 1) / float(obs_high[1] - obs_low[1])


def disc_mc(obs):
    b0 = int((obs[0] - mc_low0) * mc_scale0)
    b1 = int((obs[1] - mc_low1) * mc_scale1)
    if b0 < 0: b0 = 0
    elif b0 >= MC_BINS[0]: b0 = MC_BINS[0] - 1
    if b1 < 0: b1 = 0
    elif b1 >= MC_BINS[1]: b1 = MC_BINS[1] - 1
    return (b0, b1)


# Q-Learning para MountainCar-v0 (7,000 episodios, hiperparámetros justificados distintos a CartPole)
N_EP_MC = 7000
ALPHA_MC = 0.20          # Mayor tasa de aprendizaje inicial para propagar rápido el hallazgo de la meta
ALPHA_MIN_MC = 0.05
GAMMA_MC = 0.99          # Alto factor de descuento: recompensas -1 en ~130 pasos requieren horizonte largo
EPS_MC = 1.0
EPS_MIN_MC = 0.01
EPS_DECAY_MC = 0.9992    # Decaimiento más lento que CartPole para sostener exploración prolongada

rng_mc = np.random.default_rng(SEED)
Q_mc = np.zeros((MC_BINS[0], MC_BINS[1], n_actions_mc))
rewards_mc = []
success_mc = []

for ep in range(N_EP_MC):
    obs, _ = env_mc.reset(seed=SEED + ep)
    s = disc_mc(obs); total = 0; done = False
    alpha_cur = max(ALPHA_MIN_MC, ALPHA_MC * (0.9998 ** ep))
    while not done:
        if rng_mc.random() < EPS_MC:
            a = int(rng_mc.integers(0, n_actions_mc))
        else:
            a = int(np.argmax(Q_mc[s]))
        obs2, r, terminated, truncated, _ = env_mc.step(a)
        s2 = disc_mc(obs2)
        done = terminated or truncated
        target = r if terminated else r + GAMMA_MC * np.max(Q_mc[s2])
        Q_mc[s][a] += alpha_cur * (target - Q_mc[s][a])
        s = s2; total += r
    rewards_mc.append(float(total))
    success_mc.append(1 if total > -200 else 0)
    EPS_MC = max(EPS_MIN_MC, EPS_MC * EPS_DECAY_MC)
env_mc.close()

# Evaluación MountainCar en 20 episodios sin exploración
env_mc_eval = gym.make("MountainCar-v0")
eval_mc_scores = []
for i in range(20):
    obs, _ = env_mc_eval.reset(seed=20000 + i)
    s = disc_mc(obs); tot = 0; done = False
    while not done:
        a = int(np.argmax(Q_mc[s]))
        obs, r, term, trunc, _ = env_mc_eval.step(a)
        s = disc_mc(obs); tot += r; done = term or trunc
    eval_mc_scores.append(float(tot))
env_mc_eval.close()

eval_mc = {
    "mean": round(float(np.mean(eval_mc_scores)), 2),
    "max": round(float(np.max(eval_mc_scores)), 2),
    "min": round(float(np.min(eval_mc_scores)), 2),
    "tasa_exito_pct": round(float(np.mean([s > -200 for s in eval_mc_scores]) * 100), 1),
    "tasa_exito_ultimos_500_pct": round(float(np.mean(success_mc[-500:]) * 100), 1),
}
print("Eval 20 ep MountainCar-v0:", eval_mc)

# Gráfico Parte B: Curva de aprendizaje MountainCar-v0 (media móvil 100 ep.)
ma_mc = moving_average(rewards_mc, 100)
fig, ax = plt.subplots(figsize=(9.2, 4.9))
ax.plot(np.arange(1, N_EP_MC + 1), rewards_mc, color="#FCA5A5", alpha=0.22, linewidth=0.6)
ax.plot(np.arange(100, N_EP_MC + 1), ma_mc, color="#1E3A8A", linewidth=2.3,
        label=f"Media móvil 100 ep. (eval sin exploración: {eval_mc['mean']})")
ax.axhline(-200, color="#DC2626", linestyle="--", linewidth=1.3, label="Agente aleatorio (-200: nunca llega)")
ax.axhline(-110, color="#0A6E3A", linestyle=":", linewidth=1.4, label="Referencia resuelto (-110)")
ax.set_xlabel("Episodio de entrenamiento")
ax.set_ylabel("Recompensa acumulada por episodio")
ax.set_title(f"Parte B: MountainCar-v0 — Curva de Aprendizaje Q-Learning ({N_EP_MC:,} episodios)")
ax.legend(loc="lower right", frameon=True, facecolor="white")
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "parte_b_mountaincar.png"))
plt.close()


# =============================================================================
# PARTE C — ENTORNO PROPIO SIMULADO EN PYTHON PURO: InventarioEnv
# =============================================================================
print("\n=== PARTE C: Entorno Propio InventarioEnv ===")


class InventarioEnv:
    """
    Entorno MDP simulado en Python puro (sin Gymnasium) para gestión diaria de inventario.
      - Estado s = (stock, temporada):
          * stock in {0, ..., 20} (21 niveles)
          * temporada in {0: Baja (λ=2), 1: Normal (λ=5), 2: Alta (λ=8)} (3 regímenes)
          Total de estados discretos: 21 * 3 = 63.
      - Acciones a in {0, 1, 2, 3}:
          * 0: No ordenar (+0 u.)
          * 1: Pedido pequeño (+4 u.)
          * 2: Pedido mediano (+8 u.)
          * 3: Pedido grande (+12 u.)
      - Horizonte del episodio: 30 días.
      - Recompensa diaria:
          R = +6 * ventas - 1.2 * stock_final - 9 * quiebre - 3 * I(a>0) - 4 * exceso_bodega
    """
    CAPACIDAD_MAX = 20
    HORIZONTE = 30
    PEDIDOS = [0, 4, 8, 12]
    LAMBDAS = [2.0, 5.0, 8.0]  # Demanda promedio según temporada (Baja, Normal, Alta)

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.stock = 8
        self.temporada = 1
        self.dia = 0

    def reset(self):
        self.stock = 8
        self.temporada = 1
        self.dia = 0
        return (self.stock, self.temporada)

    def step(self, action):
        pedido = self.PEDIDOS[int(action)]
        stock_bruto = self.stock + pedido
        exceso = max(0, stock_bruto - self.CAPACIDAD_MAX)
        stock_disp = min(self.CAPACIDAD_MAX, stock_bruto)

        # Demanda estocástica condicionada a la temporada actual
        demanda = int(self.rng.poisson(self.LAMBDAS[self.temporada]))
        ventas = min(stock_disp, demanda)
        quiebre = max(0, demanda - stock_disp)
        self.stock = stock_disp - ventas

        costo_orden = 3.0 if pedido > 0 else 0.0
        recompensa = (
            6.0 * ventas
            - 1.2 * self.stock
            - 9.0 * quiebre
            - costo_orden
            - 4.0 * exceso
        )

        self.dia += 1
        # Transición de temporada cada 10 días (ciclo Normal -> Alta -> Baja)
        if self.dia < 10:
            self.temporada = 1
        elif self.dia < 20:
            self.temporada = 2
        else:
            self.temporada = 0

        done = self.dia >= self.HORIZONTE
        return (self.stock, self.temporada), float(recompensa), done


# Baseline aleatorio en InventarioEnv (50 episodios)
env_inv_rand = InventarioEnv(seed=SEED)
rng_inv_rand = np.random.default_rng(SEED)
rand_inv_scores = []
for _ in range(50):
    s = env_inv_rand.reset(); tot = 0; done = False
    while not done:
        a = int(rng_inv_rand.integers(0, 4))
        s, r, done = env_inv_rand.step(a)
        tot += r
    rand_inv_scores.append(tot)
rand_inv_mean = round(float(np.mean(rand_inv_scores)), 2)

# Entrenamiento Q-Learning en InventarioEnv (2,500 episodios)
env_inv = InventarioEnv(seed=SEED)
rng_inv = np.random.default_rng(SEED)
Q_inv = np.zeros((21, 3, 4))  # 63 estados x 4 acciones = 252 entradas
N_EP_INV = 2500
ALPHA_INV = 0.12
GAMMA_INV = 0.95
EPS_INV = 1.0
EPS_MIN_INV = 0.02
EPS_DECAY_INV = 0.998
rewards_inv = []

for ep in range(N_EP_INV):
    s = env_inv.reset(); tot = 0; done = False
    while not done:
        if rng_inv.random() < EPS_INV:
            a = int(rng_inv.integers(0, 4))
        else:
            a = int(np.argmax(Q_inv[s]))
        s2, r, done = env_inv.step(a)
        target = r if done else r + GAMMA_INV * np.max(Q_inv[s2])
        Q_inv[s][a] += ALPHA_INV * (target - Q_inv[s][a])
        s = s2; tot += r
    rewards_inv.append(tot)
    EPS_INV = max(EPS_MIN_INV, EPS_INV * EPS_DECAY_INV)

# Evaluación del agente entrenado (50 episodios sin exploración)
env_inv_eval = InventarioEnv(seed=999)
eval_inv_scores = []
for _ in range(50):
    s = env_inv_eval.reset(); tot = 0; done = False
    while not done:
        a = int(np.argmax(Q_inv[s]))
        s, r, done = env_inv_eval.step(a)
        tot += r
    eval_inv_scores.append(tot)

eval_inv = {
    "aleatorio_mean": rand_inv_mean,
    "entrenado_mean": round(float(np.mean(eval_inv_scores)), 2),
    "entrenado_max": round(float(np.max(eval_inv_scores)), 2),
    "entrenado_min": round(float(np.min(eval_inv_scores)), 2),
}
print("Eval InventarioEnv (50 ep):", eval_inv)

# Gráfico Parte C: Curva de aprendizaje del entorno propio (media móvil 100 ep.)
ma_inv = moving_average(rewards_inv, 100)
fig, ax = plt.subplots(figsize=(9.2, 4.9))
ax.plot(np.arange(1, N_EP_INV + 1), rewards_inv, color="#A7F3D0", alpha=0.28, linewidth=0.7)
ax.plot(np.arange(100, N_EP_INV + 1), ma_inv, color="#0A6E3A", linewidth=2.4,
        label=f"Agente Q-Learning (media móvil 100 ep. · eval: {eval_inv['entrenado_mean']})")
ax.axhline(rand_inv_mean, color="#DC2626", linestyle="--", linewidth=1.5,
           label=f"Política aleatoria ({rand_inv_mean})")
ax.set_xlabel("Episodio de entrenamiento (30 días cada uno)")
ax.set_ylabel("Utilidad neta acumulada por episodio")
ax.set_title("Parte C: Entorno Propio InventarioEnv — Curva de Aprendizaje Q-Learning")
ax.legend(loc="lower right", frameon=True, facecolor="white")
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "parte_c_entorno_propio.png"))
plt.close()

# Traza de un episodio de ejemplo (primeros 10 días) para documentación
env_demo = InventarioEnv(seed=2026)
s = env_demo.reset()
demo_trace = []
temp_names = {0: "Baja", 1: "Normal", 2: "Alta"}
for dia in range(1, 31):
    a = int(np.argmax(Q_inv[s]))
    s2, r, done = env_demo.step(a)
    demo_trace.append({
        "dia": dia,
        "estado_inicial": f"(stock={s[0]}, {temp_names[s[1]]})",
        "accion": f"Pedir +{InventarioEnv.PEDIDOS[a]} u.",
        "recompensa": round(r, 1),
        "estado_siguiente": f"(stock={s2[0]}, {temp_names[s2[1]]})",
    })
    s = s2

# Exportar JSON de resultados exactos
resumen = {
    "parte_a": {
        "eval_roto_20ep": eval_roto,
        "eval_corregido_20ep": eval_corr,
        "ma100_final_roto": round(float(ma_roto[-1]), 2),
        "ma100_final_corregido": round(float(ma_corr[-1]), 2),
        "ep_despegue": ep_despegue,
        "eps_en_despegue": eps_en_despegue,
        "q_shape_cartpole": list(Q_corr.shape),
        "q_entries_cartpole": int(Q_corr.size),
    },
    "parte_b": {
        "obs_low": [round(float(x), 3) for x in obs_low],
        "obs_high": [round(float(x), 3) for x in obs_high],
        "n_actions": int(n_actions_mc),
        "random_5ep": rand_mc_rewards,
        "mc_bins": list(MC_BINS),
        "q_shape_mc": list(Q_mc.shape),
        "q_entries_mc": int(Q_mc.size),
        "n_episodios": N_EP_MC,
        "eval_20ep": eval_mc,
        "ma100_final_mc": round(float(ma_mc[-1]), 2),
    },
    "parte_c": {
        "q_shape_inv": list(Q_inv.shape),
        "q_entries_inv": int(Q_inv.size),
        "n_episodios": N_EP_INV,
        "eval_50ep": eval_inv,
        "ma100_final_inv": round(float(ma_inv[-1]), 2),
        "demo_primeros_6_dias": demo_trace[:6],
    },
}

with open(os.path.join(BASE_DIR, "resultados_tarea_3.json"), "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)

print("\nResultados exactos exportados a resultados_tarea_3.json")

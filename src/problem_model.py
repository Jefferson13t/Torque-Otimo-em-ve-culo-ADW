import numpy as np

from pymoo.core.problem import ElementwiseProblem

from src.classes import WeelTork, CarParams, Reference, Vehicle_state

# Função para velocidade angular de cada motor
def motor_speeds(params: CarParams, vx: float = 0.0, omega: float = 0.0):
    """
    Velocidade angular de cada motor [w_fl, w_fr, w_rl, w_rr] [rad/s].

    Sem derrapagem, cada roda gira com a velocidade linear do seu ponto de contato:
        lado esquerdo : v = vx + omega * d / 2
        lado direito  : v = vx - omega * d / 2
    O motor gira gear_ratio vezes mais rápido que a roda.
    """
    r = params.wheel_radius
    i0 = params.gear_ratio
    d = params.track_width

    w_left = i0 * (vx + omega * d / 2) / r
    w_right = i0 * (vx - omega * d / 2) / r

    return np.array([w_left, w_right, w_left, w_right])

# Função de perda de cada motor
def motor_losses(T_vec, w_vec, params: CarParams):
    """
    Perda de cada motor [W] (vetor de 4 posições, ordem Fl, Fr, Rl, Rr):

        P_i = k_cu*T_i**2 + k_fe2*w_i**2 + (k_fe1 + k_mech)*|w_i| + p_0
    """
    T_vec = np.asarray(T_vec, dtype=float)
    w_vec = np.asarray(w_vec, dtype=float)

    return (
        params.k_cu * T_vec ** 2
        + params.k_fe2 * w_vec ** 2
        + (params.k_fe1 + params.k_mech) * np.abs(w_vec)
        + params.p_0
    )

def model(T: WeelTork, params: CarParams, state: Vehicle_state):
    """
    Modelo simplificado de distribuição de torque para veículo
    com quatro motores nas rodas.

    Parameters
    ----------
    T : WeelTork
        Torques [T_fl, T_fr, T_rl, T_rr] em N.m.

    params : CarParams
        Parâmetros do veículo.

    Returns
    -------
    Fx : float
        Força longitudinal [N].

    Mz : float
        Momento de guinada [N.m].

    Ploss : float
        Perdas totais dos motores [W].
    """

    r = params.wheel_radius
    i0 = params.gear_ratio
    d = params.track_width

    # Força longitudinal total
    Fx = (i0 / r) * (T.Fl + T.Fr + T.Rl + T.Rr)

    # Momento de guinada
    Mz = (d * i0 / (2 * r)) * (
        T.Fl - T.Fr + T.Rl - T.Rr
    )

    # Modelo simplificado de perdas dos motores
    # Ploss = k_loss * T^2
    k_loss = params.loss_coeff

    # Ploss = k_loss * np.sum(np.asarray([T.Fl, T.Fr, T.Rl, T.Rr]) ** 2)

    w_motor = motor_speeds(params, state.vx, state.omega)
    Ploss = np.sum(motor_losses([T.Fl, T.Fr, T.Rl, T.Rr], w_motor, params))

    return Fx, Mz, Ploss


# Tem uma restricao de diferenca de torque 2 objetivos
class TorqueDistributionProblemRestrictionBased(ElementwiseProblem):
# n_var: Número de variáveis de decisão

# n_obj: Número de funções objetivo

# n_ieq_constr: Número de restrições de desigualdade

# n_eq_constr: Número de restrições de igualdade

# xl: Limites inferiores das variáveis

# xu: Limites superiores das variáveis

# X: Valores das variáveis de decisão recebidos pelo modelo


# out: Dicionário utilizado para armazenar os resultados

# out["F"]: valores das funções objetivo.

# out["G"]: valores das restrições de desigualdade.

# out["H"]: valores das restrições de igualdade.

    def __init__(
        self,
        params: CarParams,
        ref: Reference,
        # T_prev: WeelTork,
        state: Vehicle_state,
        weights=None,
        delta_T_max=0.1,
    ):

        self.params = params

        self.Fx_ref = ref.Fx
        self.Mz_ref = ref.Mz

        self.state = state

        # self.T_prev = np.asarray([T_prev.Fl, T_prev.Fr, T_prev.Rl, T_prev.Rr], dtype=float)

        if weights is None:
            weights = {
                "force": 1.0,
                "yaw": 1.0,
                "energy": 0.1,
                "torque_change": 0.01
            }

        self.weights = weights

        # Limites de torque por motor
        T_min = params.T_min
        T_max = params.T_max

        # Escalas para normalização
        self.Fx_scale = max(abs(self.Fx_ref), 100.0)
        self.Mz_scale = max(abs(self.Mz_ref), 100.0)
        self.Ploss_scale = params.Ploss_scale
        self.T_scale = max(abs(T_max), abs(T_min), 1.0)

        self.delta_T_max = delta_T_max

        super().__init__(
            n_var=4,
            n_obj=2,
            n_ieq_constr=4,
            xl=np.full(4, T_min),
            xu=np.full(4, T_max)
        )

    def _evaluate(self, x, out, *args, **kwargs):

        T = WeelTork(
            Fl=x[0],
            Fr=x[1],
            Rl=x[2],
            Rr=x[3],
        )

        Fx, Mz, Ploss = model(T, self.params, self.state)

        # Objetivos
        f1 = (Mz - self.Mz_ref)**2
        f2 = Ploss

        f1_norm = f1 / 0.00015
        f2_norm = f2 / 0.008

        out["F"] = np.array([f1_norm, f2_norm])

        # Restrição Fx
        alpha = 0.01

        epsilon_Fx = max(
            alpha * abs(self.Fx_ref),
            0.05
        )

        g1 = (
            self.Fx_ref - Fx - epsilon_Fx
        ) / self.Fx_scale

        g2 = (
            Fx - self.Fx_ref - epsilon_Fx
        ) / self.Fx_scale

        # Restrição Mz
        beta = 0.01

        epsilon_Mz = max(
            beta * abs(self.Mz_ref),
            0.01
        )

        g3 = (
            self.Mz_ref - Mz - epsilon_Mz
        ) / self.Mz_scale

        g4 = (
            Mz - self.Mz_ref - epsilon_Mz
        ) / self.Mz_scale

        out["G"] = np.array([g1, g2, g3, g4])

# minimiza a funcao de erro de torque tem 3 objetivos
class TorqueDistributionProblemObjectiveBased(ElementwiseProblem):
# n_var: Número de variáveis de decisão

# n_obj: Número de funções objetivo

# n_ieq_constr: Número de restrições de desigualdade

# n_eq_constr: Número de restrições de igualdade

# xl: Limites inferiores das variáveis

# xu: Limites superiores das variáveis

# X: Valores das variáveis de decisão recebidos pelo modelo


# out: Dicionário utilizado para armazenar os resultados

# out["F"]: valores das funções objetivo.

# out["G"]: valores das restrições de desigualdade.

# out["H"]: valores das restrições de igualdade.

    def __init__(
        self,
        params: CarParams,
        ref: Reference,
        # T_prev: WeelTork,
        state: Vehicle_state,
        weights=None,
    ):

        self.params = params

        self.Fx_ref = ref.Fx
        self.Mz_ref = ref.Mz

        self.state = state

        # self.T_prev = np.asarray([T_prev.Fl, T_prev.Fr, T_prev.Rl, T_prev.Rr], dtype=float)

        if weights is None:
            weights = {
                "force": 1.0,
                "yaw": 1.0,
                "energy": 0.1,
                "torque_change": 0.01
            }

        self.weights = weights

        # Limites de torque por motor
        T_min = params.T_min
        T_max = params.T_max

        # Escalas para normalização
        self.Fx_scale = max(abs(self.Fx_ref), 100.0)
        self.Mz_scale = max(abs(self.Mz_ref), 100.0)
        self.Ploss_scale = params.Ploss_scale
        self.T_scale = max(abs(T_max), abs(T_min), 1.0)
        

        super().__init__(
            n_var=4,
            n_obj=3,
            n_ieq_constr=0,
            xl=np.full(4, T_min),
            xu=np.full(4, T_max)
        )

    def _evaluate(self, x, out, *args, **kwargs):

        T = WeelTork(
            Fl=x[0],
            Fr=x[1],
            Rl=x[2],
            Rr=x[3],
        )

        Fx, Mz, Ploss = model(T, self.params, self.state)

        # Objetivos originais
        f1 = (Mz - self.Mz_ref)**2
        f2 = Ploss
        f3 = (self.Fx_ref - Fx)**2

        # Normalização
        f1_norm = f1 / self.Mz_scale**2
        f2_norm = f2 / self.Ploss_scale
        f3_norm = f3 / self.Fx_scale**2

        out["F"] = np.array([
            f1_norm,
            f2_norm,
            f3_norm
        ])

        out["F"] = np.column_stack([
            f1_norm,
            f2_norm,
            f3_norm
        ])

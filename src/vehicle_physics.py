import numpy as np

from src.problem_model import model

from src.classes import WeelTork, Vehicle_state, CarParams

# Função que implementa a dinâmica do veículo com quatro motores nas rodas.
def vehicle_dynamics(T: WeelTork, state: Vehicle_state, params: CarParams, dt: float) -> Vehicle_state:
    """Utiliza o estado atual e o torque aplicado para calcular o estado do carrinho no proximo instante de tempo."""

    # Estado atual
    X = state.X
    Y = state.Y 
    psi = state.psi 
    vx = state.vx 
    omega = state.omega

    # Forças e momento gerados pelos motores
    Fx, Mz, Ploss = model(T, params, state)

    # Parâmetros dinâmicos
    m = params.mass
    Iz = params.yaw_inertia

    # Acelerações
    ax = Fx / m # Longitudinal
    alpha = Mz / Iz # Angular (guinada)

    # Integração de Euler semi-implícita
    vx_next = vx + ax * dt # Longitudinal
    omega_next = omega + alpha * dt # Angular (guinada)

    # Integração trapezoidal para maior precisão na posição e orientação
    psi_next = psi + 0.5 * (omega + omega_next)*dt # Orientação (guinada) - Método trapezoidal para maior precisão
    vx_med = 0.5 * (vx + vx_next) # Velocidade longitudinal média para integração trapezoidal
    psi_med = 0.5 * (psi + psi_next) # Orientação média para integração trapezoidal
    X_next = X + vx_med * np.cos(psi_med) * dt # Posição longitudinal no plano XY
    Y_next = Y + vx_med * np.sin(psi_med) * dt # Posição lateral no plano XY

    return Vehicle_state(X_next,Y_next,psi_next,vx_next,omega_next)


def _split_worst_case_pair(T_target: float, T_min: float, T_max: float):
    """
    Divide T_target entre duas rodas de forma propositalmente desigual,
    respeitando [T_min, T_max] em ambas as rodas: T_a + T_b == T_target
    (quando T_target estiver dentro de [2*T_min, 2*T_max]).
    """
    T_low_bound = max(T_min, T_target - T_max)
    T_high_bound = min(T_max, T_target - T_min)

    if T_low_bound > T_high_bound:
        # Fora do intervalo viável exato para soma exata: satura o máximo possível
        T_a = np.clip(T_target, T_min, T_max)
        T_b = np.clip(T_target - T_a, T_min, T_max)
        return float(T_a), float(T_b)

    # Escolhe o extremo que gera maior magnitude/desigualdade entre as duas rodas
    candidates = [T_low_bound, T_high_bound]
    T_a = max(candidates, key=lambda x: abs(x - 0.5 * T_target))
    T_b = T_target - T_a
    return float(np.clip(T_a, T_min, T_max)), float(np.clip(T_b, T_min, T_max))


def force_moment_to_torque_unoptimized(
    Fx,
    Mz,
    params: CarParams,
) -> WeelTork:
    """
    Distribuição propositalmente ineficiente de torque que preserva Fx e Mz
    (quando viável dentro de [T_min, T_max]), concentrando ao máximo o torque
    entre rodas em vez de distribuir uniformemente.
    """
    r = params.wheel_radius
    i = params.gear_ratio
    d = params.track_width
    T_min = params.T_min
    T_max = params.T_max

    # Torque total nas rodas para gerar Fx
    T_sum = Fx * r / i

    # Diferença total (Esquerda - Direita) nas rodas para gerar Mz
    T_diff_lr = 2.0 * r * Mz / (d * i)

    T_left_total = 0.5 * (T_sum + T_diff_lr)
    T_right_total = 0.5 * (T_sum - T_diff_lr)

    # Concentra ao máximo cada lado em uma roda (ex.: Fl e Fr), deixando o par
    # traseiro com a parcela complementar (ou zero quando possível)
    T_fl, T_rl = _split_worst_case_pair(T_left_total, T_min, T_max)
    T_fr, T_rr = _split_worst_case_pair(T_right_total, T_min, T_max)

    return WeelTork(
        Fl=T_fl,
        Fr=T_fr,
        Rl=T_rl,
        Rr=T_rr,
    )


def force_moment_to_torque(Fx, Mz, params: CarParams) -> WeelTork:

    r = params.wheel_radius
    i = params.gear_ratio
    d = params.track_width

    # Soma dos torques das rodas
    T_sum = Fx * r / i

    # Diferença entre os torques esquerdo e direito
    T_diff = 2 * r * Mz / (d * i)

    # Torque total de cada lado
    T_left = (T_sum + T_diff) / 2
    T_right = (T_sum - T_diff) / 2

    # Distribuição entre os eixos dianteiro e traseiro
    T_fl = T_left / 2
    T_rl = T_left / 2

    T_fr = T_right / 2
    T_rr = T_right / 2

    # Saturação dos motores
    T_min = params.T_min
    T_max = params.T_max

    return WeelTork(
        Fl=np.clip(T_fl, T_min, T_max),
        Fr=np.clip(T_fr, T_min, T_max),
        Rl=np.clip(T_rl, T_min, T_max),
        Rr=np.clip(T_rr, T_min, T_max)
    )

def generate_torque_reference(
    caminho,
    estado_inicial: Vehicle_state,
    params: CarParams,
    cell_width: float,
    dt: float = 0.01,
    v_ref: float = 0.3,
    Kp_psi: float = 1.0,
    Kd_psi: float = 2.0,
    Kp_v: float = 20.0,
    melhor_torque: bool = False
) -> tuple[list[WeelTork], list[Vehicle_state]]:
    """Gera as referencias de torque necessária para ir de um ponto a outro."""

    torques_referencia = []
    estados_calculados = []

    if caminho is None or len(caminho) == 0:
        raise ValueError("O caminho está vazio!")

    # Converter caminho (linha, coluna) em coordenadas (X, Y)
    waypoints = np.array([
        (
            (col + 0.5) * cell_width,
            (row + 0.5) * cell_width
        )
        for row, col in caminho
    ])

    state = estado_inicial

    waypoint_idx = 1

    # Simulação ao longo do caminho
    for k in range(10000):

        estados_calculados.append(state)

        # Verificar chegada ao destino
        distancia_final = np.linalg.norm(
            np.array([state.X, state.Y]) - waypoints[-1]
        )

        if distancia_final < cell_width / 3:
            break

        # Selecionar próximo waypoint
        while waypoint_idx < len(waypoints) - 1:

            target = waypoints[waypoint_idx]

            distancia = np.linalg.norm(
                target - np.array([state.X, state.Y])
            )

            if distancia < cell_width / 2:
            # if distancia < 0.04:
                waypoint_idx += 1
            else:
                break

        target = waypoints[waypoint_idx]

        # Orientação desejada
        psi_ref = np.arctan2(
            target[1] - state.Y,
            target[0] - state.X
        )

        # Erro angular normalizado
        e_psi = np.arctan2(
            np.sin(psi_ref - state.psi),
            np.cos(psi_ref - state.psi)
        )

        # Controle de orientação
        Mz_ref = Kp_psi * e_psi - Kd_psi * state.omega

        # Controle de velocidade
        Fx_ref = Kp_v * (v_ref - state.vx)

        # Limites de força e momento
        Fx_ref = np.clip(Fx_ref, 0.0, 30.0)
        Mz_ref = np.clip(Mz_ref, -2.0, 2.0)

        if melhor_torque:
            # Converter referências em torques
            T_ref = force_moment_to_torque(
                Fx_ref,
                Mz_ref,
                params
            )
        else:
            # Converter referências em torques
            T_ref = force_moment_to_torque_unoptimized(
                Fx_ref,
                Mz_ref,
                params
            )

        torques_referencia.append(T_ref)

        # Atualizar estado do veículo
        next_state = vehicle_dynamics(
            T_ref,
            state,
            params,
            dt
        )

        # Compatibilidade com retorno em array NumPy
        if isinstance(next_state, np.ndarray):
            state = Vehicle_state(*next_state)
        else:
            state = next_state

    return torques_referencia, estados_calculados
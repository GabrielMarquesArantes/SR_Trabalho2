import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, Button, TextBox, RadioButtons
import math

# --- Limites das juntas (configuráveis pelo usuário) ---
th1_max_deg = 130
th2_max_deg = 146.6

# Converter para radianos
th1_max_rad = math.radians(th1_max_deg)
th2_max_rad = math.radians(th2_max_deg)

# --- Parâmetros do Robô Denso ---
mm = 1  # Unidade base
l1 = 200 * mm
l2 = 200 * mm
L = [l1, l2]
d3_limits = [-200 * mm, 200 * mm] # Limite para o eixo Z

# --- Variáveis Globais ---
th = [0.0, 0.5 * math.pi] # theta1, theta2
d3 = 0.0
is_updating = False # Flag para evitar loops infinitos entre widgets
ik_solution_choice = 'Elbow Down' # Solução padrão da IK

# --- Funções de Cinemática ---

def FK_SCARA(th, d3, L):
    """Calcula a Cinemática Direta (FK): (th1, th2, d3) -> (x, y, z)"""
    L1, L2 = L
    Th1, Th2 = th
    x = L1 * math.cos(Th1) + L2 * math.cos(Th1 + Th2)
    y = L1 * math.sin(Th1) + L2 * math.sin(Th1 + Th2)
    z = d3
    return np.array([x, y, z])

def IK_SCARA(x, y, z, L):
    """Calcula a Cinemática Inversa (IK): (x, y, z) -> Duas soluções para (th1, th2, d3)"""
    L1, L2 = L
    d3 = z
    
    # *** CORREÇÃO CRÍTICA: Usar x**2 ao invés de x*2 ***
    r_squared = x**2 + y**2
    cos_th2 = (r_squared - L1**2 - L2**2) / (2 * L1 * L2)

    # Verifica se a posição é alcançável
    if abs(cos_th2) > 1:
        print("Erro: Posição fora de alcance.")
        return None, None # Retorna duas soluções nulas

    # --- Calcula as duas soluções para th2 (Elbow Up / Down) ---
    th2_sol1 = math.acos(cos_th2)  # Elbow Down
    th2_sol2 = -math.acos(cos_th2) # Elbow Up

    # --- Calcula th1 para cada solução de th2 ---
    # Solução 1 (Elbow Down)
    alpha1 = math.atan2(y, x)
    beta1 = math.atan2(L2 * math.sin(th2_sol1), L1 + L2 * math.cos(th2_sol1))
    th1_sol1 = alpha1 - beta1
    
    # Solução 2 (Elbow Up)
    alpha2 = math.atan2(y, x)
    beta2 = math.atan2(L2 * math.sin(th2_sol2), L1 + L2 * math.cos(th2_sol2))
    th1_sol2 = alpha2 - beta2

    # Normaliza os ângulos para o intervalo [-pi, pi]
    sol1 = [(th1_sol1 + math.pi) % (2 * math.pi) - math.pi, (th2_sol1 + math.pi) % (2 * math.pi) - math.pi]
    sol2 = [(th1_sol2 + math.pi) % (2 * math.pi) - math.pi, (th2_sol2 + math.pi) % (2 * math.pi) - math.pi]

    return (sol1, d3), (sol2, d3)

def check_joint_limits(th_solution):
    """Verifica se uma solução de ângulos está dentro dos limites."""
    th1, th2 = th_solution
    if abs(th1) > th1_max_rad or abs(th2) > th2_max_rad:
        return False
    return True

# --- Funções da Interface Gráfica (GUI) ---

def plot_arm_3d(th_plot, d3_plot, L_plot):
    """Limpa e redesenha o braço robótico no plot 3D."""
    L1, L2 = L_plot
    Th1, Th2 = th_plot
    x0, y0, z0 = 0.0, 0.0, 0.0
    x1 = L1 * math.cos(Th1)
    y1 = L1 * math.sin(Th1)
    z1 = 0.0
    x2 = x1 + L2 * math.cos(Th1 + Th2)
    y2 = y1 + L2 * math.sin(Th1 + Th2)
    z2 = d3_plot
    
    ax.cla() # Limpa o eixo para redesenhar
    ax.set_title(f'Simulador Robô SCARA DENSO')
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_xlim([-450, 450])
    ax.set_ylim([-450, 450])
    ax.set_zlim(d3_limits)
    
    # Desenha o braço
    ax.plot([x0, x1], [y0, y1], [z0, z1], color='blue', lw=5, marker='o', markersize=10)
    ax.plot([x1, x2], [y1, y2], [z1, z2], color='red', lw=5, marker='o', markersize=10)
    
    fig.canvas.draw_idle()

def update_from_sliders(slider_val):
    """Função chamada quando qualquer slider de junta é movido."""
    global th, d3, is_updating
    if is_updating:
        return

    # Atualiza as variáveis globais com os valores dos sliders
    th[0] = slider_th1.val
    th[1] = slider_th2.val
    d3 = slider_d3.val
    
    plot_arm_3d(th, d3, L)
    
    # Atualiza as caixas de texto da IK com a posição FK correspondente
    is_updating = True
    current_pos = FK_SCARA(th, d3, L)
    ik_x_box.set_val(f'{current_pos[0]:.2f}')
    ik_y_box.set_val(f'{current_pos[1]:.2f}')
    ik_z_box.set_val(f'{current_pos[2]:.2f}')
    is_updating = False

def calculate_ik_clicked(event):
    """Função chamada quando o botão 'Calcular IK' é pressionado."""
    global th, d3, is_updating
    if is_updating:
        return
        
    try:
        x = float(ik_x_box.text)
        y = float(ik_y_box.text)
        z = float(ik_z_box.text)
        
        sol1, sol2 = IK_SCARA(x, y, z, L)

        if sol1 is None:
            ik_status_text.set_text("Status: Fora de alcance!")
            return

        # Verifica a validade das soluções com base nos limites das juntas
        sol1_valid = check_joint_limits(sol1[0])
        sol2_valid = check_joint_limits(sol2[0])

        target_th, target_d3 = (None, None)

        if ik_solution_choice == 'Elbow Down':
            if sol1_valid:
                target_th, target_d3 = sol1
                ik_status_text.set_text("Status: Solução 'Down' válida.")
            elif sol2_valid:
                target_th, target_d3 = sol2
                ik_status_text.set_text("Status: 'Down' inválida, usando 'Up'.")
            else:
                ik_status_text.set_text("Status: Nenhuma solução válida encontrada.")
        
        elif ik_solution_choice == 'Elbow Up':
            if sol2_valid:
                target_th, target_d3 = sol2
                ik_status_text.set_text("Status: Solução 'Up' válida.")
            elif sol1_valid:
                target_th, target_d3 = sol1
                ik_status_text.set_text("Status: 'Up' inválida, usando 'Down'.")
            else:
                ik_status_text.set_text("Status: Nenhuma solução válida encontrada.")

        # Se uma solução válida foi encontrada, atualiza o robô
        if target_th is not None:
            th, d3 = target_th, target_d3
            is_updating = True
            slider_th1.set_val(th[0])
            slider_th2.set_val(th[1])
            slider_d3.set_val(d3)
            is_updating = False
            plot_arm_3d(th, d3, L)

    except ValueError:
        ik_status_text.set_text("Status: Entrada inválida (X,Y,Z).")
        pass

def choose_ik_solution(label):
    """Atualiza a escolha da solução da IK."""
    global ik_solution_choice
    ik_solution_choice = label
    print(f"Solução IK selecionada: {ik_solution_choice}")


# --- Configuração da Janela e Widgets ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
plt.subplots_adjust(left=0.1, bottom=0.4)

# --- Controles de Cinemática Direta (FK) ---
ax.text2D(0.05, 0.95, "Cinemática Direta (Mover Sliders)", transform=ax.transAxes, fontsize=12)
slider_ax_th1 = plt.axes([0.15, 0.28, 0.7, 0.03])
slider_ax_th2 = plt.axes([0.15, 0.24, 0.7, 0.03])
slider_ax_d3 = plt.axes([0.15, 0.20, 0.7, 0.03])

slider_th1 = Slider(slider_ax_th1, r'$\theta_1$ (rad)', -th1_max_rad, th1_max_rad, valinit=th[0])
slider_th2 = Slider(slider_ax_th2, r'$\theta_2$ (rad)', -th2_max_rad, th2_max_rad, valinit=th[1])
slider_d3 = Slider(slider_ax_d3, '$d_3$ (mm)', d3_limits[0], d3_limits[1], valinit=d3)

slider_th1.on_changed(update_from_sliders)
slider_th2.on_changed(update_from_sliders)
slider_d3.on_changed(update_from_sliders)

# --- Controles de Cinemática Inversa (IK) ---
ax.text2D(0.05, 0.25, "Cinemática Inversa (Digitar Posição)", transform=ax.transAxes, fontsize=12)
ik_x_box_ax = plt.axes([0.15, 0.1, 0.1, 0.04])
ik_y_box_ax = plt.axes([0.30, 0.1, 0.1, 0.04])
ik_z_box_ax = plt.axes([0.45, 0.1, 0.1, 0.04])

ik_x_box = TextBox(ik_x_box_ax, 'X (mm)', initial=f'{FK_SCARA(th, d3, L)[0]:.2f}')
ik_y_box = TextBox(ik_y_box_ax, 'Y (mm)', initial=f'{FK_SCARA(th, d3, L)[1]:.2f}')
ik_z_box = TextBox(ik_z_box_ax, 'Z (mm)', initial=f'{d3:.2f}')

# Botão para calcular IK
calc_ik_ax = plt.axes([0.75, 0.1, 0.15, 0.04])
calc_ik_button = Button(calc_ik_ax, 'Calcular IK')
calc_ik_button.on_clicked(calculate_ik_clicked)

# Radio Buttons para escolher a solução
ik_choice_ax = plt.axes([0.60, 0.08, 0.12, 0.08])
ik_choice_radio = RadioButtons(ik_choice_ax, ('Elbow Down', 'Elbow Up'), active=0)
ik_choice_radio.on_clicked(choose_ik_solution)

# Texto de status para a IK
ik_status_text = ax.text2D(0.05, 0.05, "Status: Pronto", transform=ax.transAxes, fontsize=10, color='red')

# Plot inicial
plot_arm_3d(th, d3, L)
plt.show()
import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

# ============================================================
# 1. PROPRIEDADES E CONFIGURACAO
# ============================================================

E = 8018.0                 # MPa = N/mm²
b = 8.2                    # mm
h = 2.3                    # mm
A_single = b * h           # mm²
L_span = 1000              # mm

N_STICKS = {
    "bottom": 2,
    "top": 2,
    "diagonal": 2,
    "vertical": 2
}

GEOMETRY = "Howe"

# Configurações iniciais
if GEOMETRY == "Warren":
    n_panels = 8
    H = 100
elif GEOMETRY == "Pratt":
    n_panels = 8
    H = 100
elif GEOMETRY == "Howe":
    n_panels = 8
    H = 100
else:
    raise ValueError("Geometria desconhecida.")

m = 20.0
g = 9.81
P_total = m * g         # N
P = P_total / 2.0       # carregamento dividido em duas treliças

k_euler = 1.0
stick_length = 120      # mm

# ============================================================
# 2. GERACAO DA GEOMETRIA
# ============================================================

def generate_truss(geometry, L_span, H, n):

    if n % 2 != 0:
        raise ValueError("Use um número par de painéis.")

    nodes = []
    elements = []

    # Nós inferiores
    for i in range(n + 1):
        x = i * L_span / n
        nodes.append([x, 0.0])

    # --------------------------------------------------------
    # WARREN
    # --------------------------------------------------------

    if geometry == "Warren":

        # Nós superiores nos pontos médios dos painéis
        for i in range(n):
            x = (i + 0.5) * L_span / n
            nodes.append([x, H])

        # Banzo inferior
        for i in range(n):
            elements.append((i, i + 1, "bottom"))

        # Banzo superior
        for i in range(n - 1):
            elements.append((
                n + 1 + i,
                n + 2 + i,
                "top"
            ))

        # Diagonais
        for i in range(n):
            top = n + 1 + i

            elements.append((i, top, "diagonal"))
            elements.append((i + 1, top, "diagonal"))

    # --------------------------------------------------------
    # PRATT
    # --------------------------------------------------------

    elif geometry == "Pratt":

        # Nós superiores: x = 1 a n-1
        for i in range(1, n):
            x = i * L_span / n
            nodes.append([x, H])

        # Índice do nó superior correspondente
        def top(i):
            return n + i

        # Banzo inferior
        for i in range(n):
            elements.append((i, i + 1, "bottom"))

        # Banzo superior
        for i in range(1, n - 1):
            elements.append((top(i), top(i + 1), "top"))

        # Montantes verticais
        for i in range(1, n):
            elements.append((
                i,
                top(i),
                "vertical"
            ))

        # Diagonal da extremidade esquerda
        elements.append((0, top(1), "diagonal"))

        # Diagonais internas: lado esquerdo
        for i in range(1, n // 2):
            elements.append((
                top(i),
                i + 1,
                "diagonal"
            ))

        # Diagonais internas: lado direito
        for i in range(n // 2 + 1, n):
            elements.append((
                top(i),
                i - 1,
                "diagonal"
            ))

        # Diagonal da extremidade direita
        elements.append((
            top(n - 1),
            n,
            "diagonal"
        ))

    # --------------------------------------------------------
    # HOWE
    # --------------------------------------------------------

    elif geometry == "Howe":

        # Nós superiores: x = 1 a n-1
        for i in range(1, n):
            x = i * L_span / n
            nodes.append([x, H])

        # Índice do nó superior correspondente
        def top(i):
            return n + i

        # Banzo inferior
        for i in range(n):
            elements.append((i, i + 1, "bottom"))

        # Banzo superior
        for i in range(1, n - 1):
            elements.append((top(i), top(i + 1), "top"))

        # Montantes verticais
        for i in range(1, n):
            elements.append((
                i,
                top(i),
                "vertical"
            ))

        # Diagonal da extremidade esquerda
        elements.append((0, top(1), "diagonal"))

        # Diagonais internas: lado esquerdo
        for i in range(1, n // 2):
            elements.append((
                i,
                top(i + 1),
                "diagonal"
            ))

        # Diagonais internas: lado direito
        for i in range(n // 2 + 1, n):
            elements.append((
                top(i - 1),
                i,
                "diagonal"
            ))

        # Diagonal da extremidade direita
        elements.append((
            top(n - 1),
            n,
            "diagonal"
        ))

    else:
        raise ValueError("Geometria desconhecida.")

    return np.array(nodes), elements

# ============================================================
# 3. MATRIZ DE RIGIDEZ DO ELEMENTO
# ============================================================

def element_stiffness(x1, y1, x2, y2, E, A):

    dx = x2 - x1
    dy = y2 - y1

    L = np.sqrt(dx**2 + dy**2)

    c = dx / L
    s = dy / L

    k = (E * A / L) * np.array([
        [ c*c,  c*s, -c*c, -c*s],
        [ c*s,  s*s, -c*s, -s*s],
        [-c*c, -c*s,  c*c,  c*s],
        [-c*s, -s*s,  c*s,  s*s]
    ])

    return k, L, c, s


# ============================================================
# 4. MONTAGEM DA MATRIZ GLOBAL
# ============================================================

def assemble_K(nodes, elements):

    ndof = 2 * len(nodes)
    K = np.zeros((ndof, ndof))

    for n1, n2, group in elements:

        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]

        Ae = A_single * N_STICKS[group]

        ke, L, c, s = element_stiffness(
            x1, y1, x2, y2, E, Ae
        )

        dofs = [
            2*n1, 2*n1 + 1,
            2*n2, 2*n2 + 1
        ]

        K[np.ix_(dofs, dofs)] += ke

    return K

# ============================================================
# 5. GERACAO DO MODELO
# ============================================================

nodes, elements = generate_truss(
    GEOMETRY, L_span, H, n_panels
)

n_nodes = len(nodes)
ndof = 2 * n_nodes

# ============================================================
# 6. CARREGAMENTO
# ============================================================

F = np.zeros(ndof)

center_node = n_panels // 2

F[2 * center_node + 1] = -P

# ============================================================
# 7. CONDICOES DE CONTORNO
# ============================================================

# Pino à esquerda
# Rolete à direita

fixed_dofs = [
    0,
    1,
    2 * n_panels + 1
]

all_dofs = np.arange(ndof)

free_dofs = np.setdiff1d(
    all_dofs, fixed_dofs
)

# ============================================================
# 8. SOLUCAO
# ============================================================

K = assemble_K(nodes, elements)

Kff = K[np.ix_(free_dofs, free_dofs)]
Ff = F[free_dofs]

if np.linalg.matrix_rank(Kff) < len(free_dofs):
    raise ValueError("Estrutura instável ou singular.")

U = np.zeros(ndof)

U[free_dofs] = np.linalg.solve(Kff, Ff)

# Reações
R = K @ U - F

# ============================================================
# 9. RECUPERACAO DOS ESFORCOS
# ============================================================

results = []

for idx, (n1, n2, group) in enumerate(elements):

    x1, y1 = nodes[n1]
    x2, y2 = nodes[n2]

    Ae = A_single * N_STICKS[group]

    ke, L, c, s = element_stiffness(
        x1, y1, x2, y2, E, Ae
    )

    dofs = [
        2*n1, 2*n1 + 1,
        2*n2, 2*n2 + 1
    ]

    ue = U[dofs]

    delta = np.dot(
        [-c, -s, c, s], ue
    )

    strain = delta / L

    N = E * Ae * strain

    stress = N / Ae

    t = N_STICKS[group] * h

    I_weak = b * t**3 / 12
    I_strong = t * b**3 / 12

    pcr_weak = (
        math.pi**2 * E * I_weak
        / ((k_euler * L)**2)
    )
    pcr_strong = (
        math.pi**2 * E * I_strong
        / ((k_euler * L)**2)
    )

    compression = max(0.0, -N)
    util_weak = compression / pcr_weak if pcr_weak > 0 else 0.0
    util_strong = compression / pcr_strong if pcr_strong > 0 else 0.0

    results.append({
        "element": idx + 1,
        "nodes": (n1, n2),
        "group": group,
        "length": L,
        "force": N,
        "stress": stress,
        "pcr_weak": pcr_weak,
        "pcr_strong": pcr_strong,
        "util_weak": util_weak,
        "util_strong": util_strong,
        "compression": compression,
    })

def analyze_truss(geometry, n_panels):
    uy = U[1::2]
    max_disp_node = int(np.argmax(np.abs(uy)))

    max_compression = min(results, key=lambda r: r["force"])
    compression_members = [r for r in results if r["force"] < 0]
    euler_critical = max(
        compression_members,
        key=lambda r: r["util_weak"],
        default=None
    )

    diagonal_lengths = [
        r["length"] for r in results if r["group"] == "diagonal"
    ]

    return {
        "geometry": GEOMETRY,
        "n_panels": n_panels,
        "nodes": nodes,
        "elements": elements,
        "U": U,
        "reactions": R,
        "results": results,
        "max_disp": abs(uy[max_disp_node]),
        "max_disp_node": max_disp_node,
        "max_compression": max_compression,
        "euler_critical": euler_critical,
        "max_diagonal": max(diagonal_lengths) if diagonal_lengths else float("nan"),
        "min_diagonal": min(diagonal_lengths) if diagonal_lengths else float("nan"),
    }

# ============================================================
# 10. APRESENTACAO DOS RESULTADOS
# ============================================================

print("\n========== MODELO ESTRUTURAL ==========")

print("Geometria:", GEOMETRY)
print("Vão:", L_span, "mm")
print("Altura:", H, "mm")
print("Painéis:", n_panels)
print("Nós:", n_nodes)
print("Elementos:", len(elements))

print("\n========== REACOES ==========")

print("Esquerda:")
print("Rx =", R[0], "N")
print("Ry =", R[1], "N")

right = 2 * n_panels

print("\nDireita:")
print("Rx =", R[right], "N")
print("Ry =", R[right + 1], "N")

print("\n========== DESLOCAMENTOS ==========")

for i in range(n_nodes):
    print(
        f"No {i}: "
        f"Ux = {U[2*i]:.5f} mm | "
        f"Uy = {U[2*i+1]:.5f} mm"
    )

print("\n========== ESFORCOS ==========")

comprimido = []
tracionado = []

for r in results:

    N = r["force"]

    kind = (
        "Tracao" if N > 0
        else "Compressao"
    )

    if kind == "Compressao":
        comprimido.append(r)
    else:
        tracionado.append(r)

    print(
        f"{r['element']:2d} | "
        f"{r['group']:8s} | "
        f"{r['nodes']} | "
        f"N = {N:.2f} N | "
        f"s = {r['stress']:.2f} MPa | "
        f"U = {r['util_weak']:.2f} | "
        f"{kind}"
    )

# Elemento mais solicitado
critical = min(
    results,
    key=lambda r: r["force"]
)

print("\n========== ELEMENTO CRITICO ==========")

print("Elemento:", critical["element"])
print("Grupo:", critical["group"])
print("Força:", critical["force"], "N")
print("Tensão:", critical["stress"], "MPa")

# Maior deslocamento
uy = U[1::2]

idx = np.argmax(np.abs(uy))

print("\n========== DESLOCAMENTO MAXIMO ==========")

print("Nó:", idx)
print("Uy:", uy[idx], "mm")

# Comprimento máximo das diagonais
diag_lengths = [
    r["length"] for r in results
    if r["group"] == "diagonal"
]

print("\n========== DIAGONAIS ==========")

print("Comprimento máximo:", max(diag_lengths))
print("Comprimento médio dos palitos:", 120.8)

print("\n========== FLAMBAGEM ==========")
fs_weak = 1.0 / critical["util_weak"] if critical["util_weak"] > 0 else float("inf")
fs_strong = 1.0 / critical["util_strong"] if critical["util_strong"] > 0 else float("inf")

print(
    f"Elemento {critical['element']:>2d} ({critical['group']}), "
    f"L = {critical['length']:.2f} mm, |N| = {critical['compression']:.2f} N"
)
print(
    f"Pcr fraco = {critical['pcr_weak']:.2f} N | "
    f"FS fraco = {fs_weak:.3f}"
)
print(
    f"Pcr forte = {critical['pcr_strong']:.2f} N | "
    f"FS forte = {fs_strong:.3f}"
)

# ============================================================
# 11. SALVAR RESULTADOS (CSV + IMAGEM)
# ============================================================

pasta = Path("resultados") / f"{GEOMETRY}_{n_panels}paineis"
pasta.mkdir(parents=True, exist_ok=True)

# --- CSV 1: esforços por elemento ---
linhas = []
for r in results:
    n1, n2 = r["nodes"]
    linhas.append({
        "elemento": r["element"],
        "no_i": n1,
        "no_j": n2,
        "grupo": r["group"],
        "comprimento_mm": r["length"],
        "forca_N": r["force"],
        "tensao_MPa": r["stress"],
        "tipo": "Tracao" if r["force"] > 0 else "Compressao",
        "Pcr_fraco_N": r["pcr_weak"],
        "Pcr_forte_N": r["pcr_strong"],
        "util_fraco": r["util_weak"],
        "util_forte": r["util_strong"],
    })

pd.DataFrame(linhas).to_csv(
    pasta / "esforcos.csv", index=False, sep=";", decimal=",", float_format="%.3f", encoding="utf-8-sig"
)

# --- CSV 2: deslocamentos nodais ---
pd.DataFrame({
    "no": np.arange(n_nodes),
    "x_mm": nodes[:, 0],
    "y_mm": nodes[:, 1],
    "Ux_mm": U[0::2],
    "Uy_mm": U[1::2],
}).to_csv(
    pasta / "deslocamentos.csv", index=False, sep=";", decimal=",", float_format="%.3f", encoding="utf-8-sig"
)

# --- Resumo (elemento crítico, reações, deslocamento máximo) ---
resumo = {
    "geometria": GEOMETRY,
    "vao_mm": L_span,
    "altura_mm": H,
    "paineis": n_panels,
    "carga_total_N": P_total,
    "reacao_esquerda_Rx_N": float(R[0]),
    "reacao_esquerda_Ry_N": float(R[1]),
    "reacao_direita_Rx_N": float(R[2 * n_panels]),
    "reacao_direita_Ry_N": float(R[2 * n_panels + 1]),
    "elemento_critico": critical["element"],
    "grupo_critico": critical["group"],
    "forca_critica_N": float(critical["force"]),
    "tensao_cisalhamento_MPa": float(critical["stress"]),
    "FS_flambagem_fraco": fs_weak,
    "FS_flambagem_forte": fs_strong,
    "no_deslocamento_max": int(idx),
    "Uy_max_mm": float(uy[idx]),
}
with open(pasta / "resumo.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, indent=2, ensure_ascii=False)

# --- Gráfico ---
fig, ax = plt.subplots(figsize=(10, 3))

ax.scatter(nodes[:, 0], nodes[:, 1], color="k", zorder=3)

for r in comprimido:
    x1, y1 = nodes[r["nodes"][0]]
    x2, y2 = nodes[r["nodes"][1]]
    ax.plot([x1, x2], [y1, y2], color="r")

for r in tracionado:
    x1, y1 = nodes[r["nodes"][0]]
    x2, y2 = nodes[r["nodes"][1]]
    ax.plot([x1, x2], [y1, y2], color="b")

# Legenda (uma entrada por cor)
ax.plot([], [], color="r", label="Compressão")
ax.plot([], [], color="b", label="Tração")
ax.legend()

ax.set_title(f"Treliça {GEOMETRY} - {n_panels} painéis")
ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.axis("equal")
ax.grid(True)

fig.savefig(pasta / "trelica.png", dpi=300, bbox_inches="tight")  # antes do show!
plt.show()

print(f"\nResultados salvos em: {pasta.resolve()}")
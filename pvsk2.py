# pvsk2.py
# Por Lucas Pereira de Souza
# Programinha para Cálculo do Espectro de Potência da Matéria hoje (a=1) em função de k
# Com o modelo Lambda CDM e comparando com os dados experimentais 2DF.

# Começamos importando os módulos que precisaremos e setando alguns parâmetros
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("dark")
sns.set_context("talk")

# Definição das funções que usaremos:
def H(a, Ho, Omegam, Omegar): # Define H(a)
    return Ho*np.sqrt(1 - Omegam + Omegam/(a**3) + Omegar/(a**4))

def edosys(a, x, k, Ho, Omegam, Omegar): # Define o sistema de EDOs pra integrarmos
    deltam, deltar, thetam, thetar = x
    ddeltam = -thetam/(H(a,Ho, Omegam, Omegar)*a*a)
    ddeltar = -4.0*thetar/(3.0*H(a,Ho, Omegam, Omegar)*a*a)
    dthetam = -thetam/a - (3.0*Ho*Ho/(2.0*H(a,Ho, Omegam, Omegar)))*(Omegam*(a**-3)*deltam + Omegar*(a**-4)*deltar)
    dthetar = (k*k*deltar)/(4.0*H(a,Ho, Omegam, Omegar)*a*a) - (3.0*Ho*Ho/(2.0*H(a,Ho, Omegam, Omegar)))*(Omegam*(a**-3)*deltam + Omegar*(a**-4)*deltar)
    sistema = [ddeltam, ddeltar, dthetam, dthetar]
    return sistema

# Definição dos Parâmetros 
Omegar = 8e-5 # Omega da radiação
h = 0.7
Ho = 100.0*h/3e5 # Constante de Hubble

# Vamos testar dois valores de Omega_mo
Omegam1 = 0.21
Omegam2 = 0.3

# Define os vetores que vamos precisar
k = np.linspace(0.01, 0.1, 100) #define k no intervalo de interesse. Fora desse
# intervalo ocorreu overfitting. Foi bom comparar o código com o de Fernando
# pra entender isso \o/
kh = [i/h for i in k] # define k/h
logkh = [np.log10(i/h) for i in k] #log de k/h
x0 = [[np.sqrt(i),np.sqrt(i),0,0] for i in k] # condições iniciais
p1 = [] # Vetor pra p com Omega1
p2 = [] # Vetor pra p com Omega2

# Pega os dados experimentais
dados = open('LSS2df.dat', 'r') # Abre o arquivo
lines = dados.readlines() # Lê e salva as linhas
dados.close() # Fecha o arquivo pra poupar memória
data = [item.split("\n") for item in lines] # Separa do final da linha
data = [row[0] for row in data] # Pega só a primeira coluna, pois a segunda e só uma string de espaço vazio
data = [item.split("\t") for item in data] # Separa os elementos da coluna nos espaços vazios
data = np.asarray(data, dtype=np.float64, order='C') # Transforma em matriz de pontos flutuantes
khexp = [row[0] for row in data] # Pega a primeira coluna pro k/h 
logkhexp = [np.log10(j) for j in khexp] # Tira o log de k/h
Pexp = [row[1] for row in data] # Pega a segunda coluna pro P
logPexp = [np.log10(j) for j in Pexp] # Tira o log de Pexp
errp = [row[2] for row in data] # Pega a terceira coluna pro erro em P

# Integra o sistema de EDOs
for i in range(len(k)):
    # Para Omegam1
    sol1 = solve_ivp(edosys, (1e-8,1.0), x0[i], args=[k[i], Ho, Omegam1, Omegar], method="LSODA", dense_output=True) # integra
    delta1 = (Omegam1*sol1.sol(1.0)[0] + Omegar*sol1.sol(1.0)[1])/(Omegam1 + Omegar) # calcula o delta
    p1.append(delta1*delta1/(0.7**3))

    # Para Omegam2
    sol2 = solve_ivp(edosys, (1e-8,1.0), x0[i], args=[k[i], Ho, Omegam2, Omegar], method="LSODA", dense_output=True) # integra
    delta2 = (Omegam2*sol2.sol(1.0)[0] + Omegar*sol2.sol(1.0)[1])/(Omegam2 + Omegar) # calcula o delta
    p2.append(delta2*delta2/(0.7**3))

# Para normalizar os dados, faremos:
#Pdado(k/n=0.14)/Pteórico(k=0.1) x Pteórico

# Omegam1
sol1 = solve_ivp(edosys, (1e-8,1.0), x0[i], args=[0.1, Ho, Omegam1, Omegar], method="LSODA", dense_output=True) # integra
deltan1 = (Omegam1*sol1.sol(1.0)[0] + Omegar*sol1.sol(1.0)[1])/(Omegam1 + Omegar) # calcula o delta
norma1 = Pexp[33]/(deltan1*deltan1/(0.7**3))
pn1 = [norma1*j for j in p1] # Calcula P normalizado
logp1 = [np.log10(j) for j in pn1] # Tira o log de P normalizado

# Omegam2
sol2 = solve_ivp(edosys, (1e-8,1.0), x0[i], args=[0.1, Ho, Omegam2, Omegar], method="LSODA", dense_output=True) # integra
deltan2 = (Omegam2*sol2.sol(1.0)[0] + Omegar*sol2.sol(1.0)[1])/(Omegam2 + Omegar) # calcula o delta
norma2 = Pexp[33]/(deltan2*deltan2/(0.7**3))
pn2 = [norma2*j for j in p2] # Calcula P normalizado
logp2 = [np.log10(j) for j in pn2] # Tira o log de P normalizado

# Plota os gráficos
fig, (ax, ax2) = plt.subplots(2)

fig.suptitle('Espectro de Potência da Matéria hoje $(a = 1)$ - Dados 2dF vs Curva Teórica')
ax.plot(kh, pn1, 'r', label='Curva Teórica $\\Omega_{m0} = 0.21$') # plota o gráfico Omegam1
ax.plot(kh, pn2, 'g', label='Curva Teórica $\\Omega_{m0} = 0.3$') # plota o gráfico Omegam2
ax.errorbar(khexp, Pexp, yerr=errp, c='b', label='Dados Experimentais', fmt='o', marker='.', markersize=10)
ax.legend(loc='upper right')
ax.set(xlabel='k/h', ylabel='$P/h^3$')

ax2.plot(logkh, logp1, 'r', label='Curva Teórica $\\Omega_{m0} = 0.21$') # plota o gráfico
ax2.plot(logkh, logp2, 'g', label='Curva Teórica $\\Omega_{m0} = 0.3$') # plota o gráfico
ax2.errorbar(logkhexp, logPexp, c='b', label='Dados Experimentais', fmt='o', marker='.', markersize=10)
ax2.legend(loc='upper right')
ax2.set(xlabel='$\\log_{10}(k/h)$', ylabel='$\\log_{10}(P/h^3)$')
plt.show()


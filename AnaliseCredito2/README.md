# SAAC-BR: Sistema de Análise de Crédito - Brasil

**Autor:** Luiz Tiago Wilcke, Estudante de Estatística #Unisociesc 


---

## 📋 Descrição do Projeto

O **SAAC-BR** é um sistema completo e robusto para análise quantitativa de risco de crédito, desenvolvido especificamente para o mercado brasileiro. O projeto integra técnicas avançadas de Estatística, Equações Diferenciais Estocásticas (SDE) e Machine Learning para modelar Probability of Default (PD), Loss Given Default (LGD) e Exposure at Default (EAD).

O sistema conta com mais de **50 módulos Python**, organizados em uma arquitetura modular que abrange desde a engenharia de dados até a visualização profissional de resultados.

---

## 🧮 Modelagem Matemática e Estatística

O sistema implementa rigorosamente modelos matemáticos de ponta.

### 1. Modelo de Vasicek (Taxas de Juros)
Utilizado para simular a taxa livre de risco e spread de crédito.
![Vasicek Equation](https://latex.codecogs.com/gif.latex?dr_t%20%3D%20%5Ckappa%28%5Ctheta%20-%20r_t%29dt%20%2B%20%5Csigma%20dW_t)

Onde:
*   `κ`: Velocidade de reversão à média
*   `θ`: Nível de longo prazo
*   `σ`: Volatilidade
*   `dW_t`: Incremento de Wiener

### 2. Modelo de Crédito Estrutural (Merton)
Baseado na teoria de opções para prever default.
![Merton Value](https://latex.codecogs.com/gif.latex?V_t%20%3D%20S_t%20N%28d_1%29%20-%20K%20e%5E%7B-rT%7D%20N%28d_2%29)

Distância para o Default (DD):

![Distance to Default](https://latex.codecogs.com/gif.latex?DD%20%3D%20%5Cfrac%7B%5Cln%28V_0%2FK%29%20%2B%20%28%5Cmu%20-%200.5%5Csigma%5E2%29T%7D%7B%5Csigma%5Csqrt%7BT%7D%7D)

### 3. Capital Regulatório (Basileia II/III)
Cálculo do capital baseado no modelo de fator único de risco (ASRF).
![Capital Regulatory](https://latex.codecogs.com/gif.latex?K%20%3D%20LGD%20%5Ccdot%20%5Cleft%5B%20N%5Cleft%28%20%5Cfrac%7BN%5E%7B-1%7D%28PD%29%20%2B%20%5Csqrt%7B%5Crho%7DN%5E%7B-1%7D%280.999%29%7D%7B%5Csqrt%7B1-%5Crho%7D%7D%20%5Cright%29%20-%20PD%20%5Cright%5D)

### 4. Value at Risk (VaR) e Expected Shortfall (CVaR)
Métricas de risco de cauda calculadas via simulação de Monte Carlo com 10.000 cenários.

![VaR](https://latex.codecogs.com/gif.latex?VaR_%7B%5Calpha%7D%28L%29%20%3D%20%5Cinf%20%5C%7B%20l%20%5Cin%20%5Cmathbb%7BR%7D%20%3A%20P%28L%20%3E%20l%29%20%5Cle%201-%5Calpha%20%5C%7D)

![CVaR](https://latex.codecogs.com/gif.latex?CVaR_%7B%5Calpha%7D%28L%29%20%3D%20E%5BL%20%7C%20L%20%5Cge%20VaR_%7B%5Calpha%7D%28L%29%5D)

---

## 📂 Estrutura do Projeto

O projeto é dividido em pacotes especializados:

```mermaid
graph TD
    A[SAAC-BR] --> B[dados]
    A --> C[estatistica]
    A --> D[modelos]
    A --> E[sde]
    A --> F[visualizacao]
    A --> G[graficos]
    A --> H[main.py]
    
    B --> B1[Geração de Dados]
    B --> B2[Engenharia de Features]
    B --> B3[Séries Macro]
    
    C --> C1[Testes de Hipótese]
    C --> C2[Correlações]
    
    D --> D1[Modelo PD]
    D --> D2[Modelo LGD]
    D --> D3[Modelo EAD]
    
    E --> E1[Vasicek]
    E --> E2[CIR]
    E --> E3[Merton Jump]
    E --> E4[Monte Carlo]
    
    F --> F1[15 Gráficos Profissionais]
```

### Principais Diretórios
*   **dados/**: 16 módulos para ETL, limpeza, WOE/IV e simulação de carteiras brasileiras.
*   **estatistica/**: 12 módulos para testes estatísticos (KS, Chi², Shapiro), distribuições e análise exploratória.
*   **modelos/**: Implementação de Regressão Logística, GLM Gamma e Beta Regression.
*   **sde/**: Equações Diferenciais Estocásticas (Vasicek, CIR, Heston, Merton).
*   **visualizacao/**: Motor gráfico capaz de gerar 15 visualizações de alta qualidade.

---

## 🚀 Como Executar

### Pré-requisitos
*   Python 3.8+
*   Bibliotecas: `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`, `scikit-learn`

### Passos
1.  Clone o repositório.
2.  Instale as dependências (se houver `requirements.txt`).
3.  Execute o pipeline principal:

```bash
python main.py
```

O sistema irá:
1.  Gerar uma carteira sintética com 10.000 clientes.
2.  Estimular séries macroeconômicas (Selic, Inflação, PIB).
3.  Treinar e validar os modelos de crédito.
4.  Executar simulações de Monte Carlo para risco.
5.  Salvar 15 gráficos na pasta `graficos/`.
6.  Gerar relatório em `resultados/`.

---

## 📊 Visualizações Geradas

O sistema gera automaticamente os seguintes gráficos:
1.  Distribuição de PD (KDE)
2.  Curva ROC e AUC
3.  Curva KS (Kolmogorov-Smirnov)
4.  Distribuição de Perdas (Monte Carlo)
5.  Série Temporal de Inadimplência
6.  Decomposição STL (Sazonalidade e Tendência)
7.  Volatilidade GARCH
8.  Trajetórias Estocásticas (Vasicek)
9.  Heatmap de Correlações
10. Curva de Lorenz e índice de Gini
11. VaR e CVaR (Risco de Cauda)
12. Alocação de Capital por Rating
13. Stress Testing (4 cenários)
14. Autocorrelação (ACF/PACF)
15. Cópulas (Dependência Estatística)

---

## 📈 Resultados Exemplo

Ao executar a simulação padrão, obtemos métricas como:
*   **Carteira**: ~25.000 operações
*   **VaR (99.9%)**: R$ 185,5 Milhões
*   **Perda Esperada**: R$ 94 Milhões
*   **Capital Base (Basileia)**: ~11.8%

---

**© 2026 Luiz Tiago Wilcke. Todos os direitos reservados.**

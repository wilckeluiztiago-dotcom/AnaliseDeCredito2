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
$$ dr_t = \kappa(\theta - r_t)dt + \sigma dW_t $$
Onde:
*   $\kappa$: Velocidade de reversão à média
*   $\theta$: Nível de longo prazo
*   $\sigma$: Volatilidade
*   $dW_t$: Incremento de Wiener

### 2. Modelo de Crédito Estrutural (Merton)
Baseado na teoria de opções para prever default.
$$ V_t = S_t N(d_1) - K e^{-rT} N(d_2) $$
Distância para o Default (DD):
$$ DD = \frac{\ln(V_0/K) + (\mu - 0.5\sigma^2)T}{\sigma\sqrt{T}} $$

### 3. Capital Regulatório (Basileia II/III)
Cálculo do capital baseado no modelo de fator único de risco (ASRF).
$$ K = LGD \cdot \left[ N\left( \frac{N^{-1}(PD) + \sqrt{\rho}N^{-1}(0.999)}{\sqrt{1-\rho}} \right) - PD \right] $$

### 4. Value at Risk (VaR) e Expected Shortfall (CVaR)
Métricas de risco de cauda calculadas via simulação de Monte Carlo com 10.000 cenários.
$$ VaR_{\alpha}(L) = \inf \{ l \in \mathbb{R} : P(L > l) \le 1-\alpha \} $$
$$ CVaR_{\alpha}(L) = E[L | L \ge VaR_{\alpha}(L)] $$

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

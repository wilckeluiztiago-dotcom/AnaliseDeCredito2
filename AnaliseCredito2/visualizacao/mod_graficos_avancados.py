# -*- coding: utf-8 -*-
"""
Módulo: mod_graficos_avancados.py
Descrição: Geração de 15 gráficos profissionais para análise de crédito.
           Inclui ROC, KS, Monte Carlo, séries temporais e risco.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve, auc
from typing import Dict, List, Tuple, Optional
import os
import logging

logger = logging.getLogger(__name__)

# Configuração global de estilo
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['font.family'] = 'DejaVu Sans'

# =============================================================================
# CLASSE GERADORA DE GRÁFICOS
# =============================================================================
class GeradorGraficos:
    """Gera os 15 gráficos do sistema SAAC-BR."""
    
    def __init__(self, diretorio_saida: str = 'graficos'):
        self.diretorio = diretorio_saida
        os.makedirs(diretorio_saida, exist_ok=True)
        self.graficos_gerados: List[str] = []
    
    def _salvar(self, nome: str, fig=None):
        """Salva o gráfico."""
        if fig is None:
            fig = plt.gcf()
        caminho = os.path.join(self.diretorio, f"{nome}.png")
        fig.savefig(caminho, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.graficos_gerados.append(caminho)
        logger.info(f"Gráfico salvo: {caminho}")
    
    # =========================================================================
    # GRÁFICO 1: DISTRIBUIÇÃO DE PD
    # =========================================================================
    def grafico_distribuicao_pd(self, pds: np.ndarray):
        """Histograma com KDE da distribuição de PD."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.hist(pds * 100, bins=50, density=True, alpha=0.7, 
                color='steelblue', edgecolor='white', label='Histograma')
        
        # KDE
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(pds * 100)
        x = np.linspace(0, pds.max() * 100, 200)
        ax.plot(x, kde(x), 'r-', lw=2, label='KDE')
        
        ax.axvline(np.mean(pds) * 100, color='darkred', linestyle='--', 
                  lw=2, label=f'Média: {np.mean(pds)*100:.2f}%')
        
        ax.set_xlabel('Probabilidade de Default (%)')
        ax.set_ylabel('Densidade')
        ax.set_title('Distribuição da Probabilidade de Default (PD)\nSistema SAAC-BR | Autor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('01_distribuicao_pd', fig)
    
    # =========================================================================
    # GRÁFICO 2: CURVA ROC
    # =========================================================================
    def grafico_curva_roc(self, y_true: np.ndarray, y_prob: np.ndarray):
        """Curva ROC com AUC."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        gini = 2 * roc_auc - 1
        
        ax.plot(fpr, tpr, 'b-', lw=2, label=f'ROC (AUC = {roc_auc:.4f})')
        ax.fill_between(fpr, tpr, alpha=0.2)
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.50)')
        
        ax.set_xlabel('Taxa de Falsos Positivos (1 - Especificidade)')
        ax.set_ylabel('Taxa de Verdadeiros Positivos (Sensibilidade)')
        ax.set_title(f'Curva ROC - Modelo PD\nAUC = {roc_auc:.4f} | Gini = {gini:.4f}\nAutor: Luiz Tiago Wilcke')
        ax.legend(loc='lower right')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        
        self._salvar('02_curva_roc', fig)
    
    # =========================================================================
    # GRÁFICO 3: CURVA KS
    # =========================================================================
    def grafico_curva_ks(self, y_true: np.ndarray, y_prob: np.ndarray):
        """Curva KS (Kolmogorov-Smirnov)."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        df = pd.DataFrame({'true': y_true, 'prob': y_prob})
        df = df.sort_values('prob')
        
        total_bons = (df['true'] == 0).sum()
        total_maus = (df['true'] == 1).sum()
        
        df['pct_pop'] = np.arange(1, len(df) + 1) / len(df)
        df['cum_bons'] = (df['true'] == 0).cumsum() / total_bons
        df['cum_maus'] = (df['true'] == 1).cumsum() / total_maus
        df['ks'] = np.abs(df['cum_bons'] - df['cum_maus'])
        
        ks_max = df['ks'].max()
        ks_idx = df['ks'].idxmax()
        
        ax.plot(df['pct_pop']*100, df['cum_bons']*100, 'b-', lw=2, label='Acumulado Bons')
        ax.plot(df['pct_pop']*100, df['cum_maus']*100, 'r-', lw=2, label='Acumulado Maus')
        ax.axvline(df.loc[ks_idx, 'pct_pop']*100, color='green', linestyle='--', 
                  lw=2, label=f'KS Máximo: {ks_max:.4f}')
        
        ax.set_xlabel('Percentual da População (%)')
        ax.set_ylabel('Percentual Acumulado (%)')
        ax.set_title(f'Curva KS - Kolmogorov-Smirnov\nKS = {ks_max:.4f}\nAutor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('03_curva_ks', fig)
    
    # =========================================================================
    # GRÁFICO 4: DISTRIBUIÇÃO DE PERDAS (MONTE CARLO)
    # =========================================================================
    def grafico_distribuicao_perdas(self, perdas: np.ndarray, var_99: float = None):
        """Histograma de perdas simuladas via Monte Carlo."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if var_99 is None:
            var_99 = np.percentile(perdas, 99)
        var_999 = np.percentile(perdas, 99.9)
        el = np.mean(perdas)
        
        ax.hist(perdas / 1e6, bins=100, density=True, alpha=0.7, 
               color='steelblue', edgecolor='none')
        
        ax.axvline(el / 1e6, color='green', linestyle='-', lw=2, 
                  label=f'EL (Média): R$ {el/1e6:.2f}M')
        ax.axvline(var_99 / 1e6, color='orange', linestyle='--', lw=2,
                  label=f'VaR 99%: R$ {var_99/1e6:.2f}M')
        ax.axvline(var_999 / 1e6, color='red', linestyle='--', lw=2,
                  label=f'VaR 99.9%: R$ {var_999/1e6:.2f}M')
        
        ax.set_xlabel('Perda (R$ Milhões)')
        ax.set_ylabel('Densidade')
        ax.set_title('Distribuição de Perdas - Simulação Monte Carlo\n10.000 Cenários | Autor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('04_distribuicao_perdas', fig)
    
    # =========================================================================
    # GRÁFICO 5: SÉRIE TEMPORAL DE INADIMPLÊNCIA
    # =========================================================================
    def grafico_serie_inadimplencia(self, datas: pd.DatetimeIndex, valores: np.ndarray):
        """Série temporal de inadimplência."""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(datas, valores * 100, 'b-', lw=2, marker='o', markersize=4)
        ax.fill_between(datas, 0, valores * 100, alpha=0.2)
        
        ax.axhline(np.mean(valores) * 100, color='red', linestyle='--',
                  label=f'Média: {np.mean(valores)*100:.2f}%')
        
        ax.set_xlabel('Data')
        ax.set_ylabel('Taxa de Inadimplência (%)')
        ax.set_title('Série Temporal de Inadimplência - Brasil\nAutor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.xticks(rotation=45)
        
        self._salvar('05_serie_inadimplencia', fig)
    
    # =========================================================================
    # GRÁFICO 6: DECOMPOSIÇÃO STL
    # =========================================================================
    def grafico_decomposicao_stl(self, serie: pd.Series):
        """Decomposição STL em tendência, sazonalidade e resíduo."""
        from statsmodels.tsa.seasonal import STL
        
        stl = STL(serie, period=12)
        resultado = stl.fit()
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
        
        axes[0].plot(serie.index, serie.values, 'b-', lw=1)
        axes[0].set_title('Série Original')
        axes[0].set_ylabel('Valor')
        
        axes[1].plot(serie.index, resultado.trend, 'g-', lw=2)
        axes[1].set_title('Tendência')
        axes[1].set_ylabel('Tendência')
        
        axes[2].plot(serie.index, resultado.seasonal, 'orange', lw=1)
        axes[2].set_title('Sazonalidade')
        axes[2].set_ylabel('Sazonal')
        
        axes[3].plot(serie.index, resultado.resid, 'r-', lw=1)
        axes[3].axhline(0, color='black', linestyle='-', lw=0.5)
        axes[3].set_title('Resíduo')
        axes[3].set_ylabel('Resíduo')
        axes[3].set_xlabel('Data')
        
        fig.suptitle('Decomposição STL - Inadimplência\nAutor: Luiz Tiago Wilcke', fontsize=16)
        plt.tight_layout()
        
        self._salvar('06_decomposicao_stl', fig)
    
    # =========================================================================
    # GRÁFICO 7: VOLATILIDADE GARCH
    # =========================================================================
    def grafico_volatilidade_garch(self, datas: pd.DatetimeIndex, vol: np.ndarray):
        """Série de volatilidade condicional GARCH."""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(datas, vol * 100, 'purple', lw=1.5)
        ax.fill_between(datas, 0, vol * 100, alpha=0.2, color='purple')
        
        ax.axhline(np.mean(vol) * 100, color='red', linestyle='--',
                  label=f'Vol Média: {np.mean(vol)*100:.2f}%')
        
        ax.set_xlabel('Data')
        ax.set_ylabel('Volatilidade Condicional (%)')
        ax.set_title('Volatilidade GARCH(1,1) - Retornos\nAutor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('07_volatilidade_garch', fig)
    
    # =========================================================================
    # GRÁFICO 8: TRAJETÓRIAS VASICEK
    # =========================================================================
    def grafico_trajetorias_vasicek(self, tempos: np.ndarray, trajetorias: np.ndarray,
                                    theta: float):
        """Trajetórias simuladas do modelo Vasicek."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        n_traj = min(50, trajetorias.shape[0])
        for i in range(n_traj):
            ax.plot(tempos, trajetorias[i, :] * 100, alpha=0.3, lw=0.5)
        
        media_traj = np.mean(trajetorias, axis=0) * 100
        ax.plot(tempos, media_traj, 'r-', lw=2, label='Média das Trajetórias')
        ax.axhline(theta * 100, color='green', linestyle='--', lw=2,
                  label=f'Média Longo Prazo (θ): {theta*100:.2f}%')
        
        ax.set_xlabel('Tempo (Anos)')
        ax.set_ylabel('Taxa de Juros (%)')
        ax.set_title('Simulação Monte Carlo - Modelo Vasicek\n50 Trajetórias | Autor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('08_trajetorias_vasicek', fig)
    
    # =========================================================================
    # GRÁFICO 9: HEATMAP DE CORRELAÇÃO
    # =========================================================================
    def grafico_heatmap_correlacao(self, matriz_corr: pd.DataFrame):
        """Heatmap de matriz de correlação."""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(matriz_corr.values, cmap='RdBu_r', vmin=-1, vmax=1)
        
        ax.set_xticks(range(len(matriz_corr.columns)))
        ax.set_yticks(range(len(matriz_corr.index)))
        ax.set_xticklabels(matriz_corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(matriz_corr.index)
        
        # Adicionar valores
        for i in range(len(matriz_corr)):
            for j in range(len(matriz_corr)):
                val = matriz_corr.iloc[i, j]
                color = 'white' if abs(val) > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                       color=color, fontsize=10)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlação')
        
        ax.set_title('Matriz de Correlação - Variáveis de Crédito\nAutor: Luiz Tiago Wilcke')
        plt.tight_layout()
        
        self._salvar('09_heatmap_correlacao', fig)
    
    # =========================================================================
    # GRÁFICO 10: CURVA DE LORENZ
    # =========================================================================
    def grafico_curva_lorenz(self, y_true: np.ndarray, y_prob: np.ndarray):
        """Curva de Lorenz para concentração."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        df = pd.DataFrame({'true': y_true, 'prob': y_prob})
        df = df.sort_values('prob', ascending=False)
        
        n = len(df)
        pct_pop = np.arange(1, n + 1) / n
        pct_cap = df['true'].cumsum() / df['true'].sum()
        
        gini = (2 * np.trapz(pct_cap, pct_pop) - 1)
        
        ax.plot(pct_pop * 100, pct_cap * 100, 'b-', lw=2, label='Modelo')
        ax.plot([0, 100], [0, 100], 'k--', lw=1, label='Igualdade Perfeita')
        ax.fill_between(pct_pop * 100, pct_pop * 100, pct_cap * 100, alpha=0.2)
        
        ax.set_xlabel('Percentual da População (%)')
        ax.set_ylabel('Percentual de Defaults Capturados (%)')
        ax.set_title(f'Curva de Lorenz - Concentração de Risco\nÍndice Gini: {gini:.4f}\nAutor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('10_curva_lorenz', fig)
    
    # =========================================================================
    # GRÁFICO 11: VaR E CVaR
    # =========================================================================
    def grafico_var_cvar(self, perdas: np.ndarray):
        """Distribuição com VaR e CVaR marcados."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        var_95 = np.percentile(perdas, 95)
        var_99 = np.percentile(perdas, 99)
        cvar_99 = np.mean(perdas[perdas >= var_99])
        
        ax.hist(perdas / 1e6, bins=100, density=True, alpha=0.7, 
               color='steelblue', edgecolor='none')
        
        ax.axvline(var_95 / 1e6, color='yellow', linestyle='-', lw=2,
                  label=f'VaR 95%: R$ {var_95/1e6:.2f}M')
        ax.axvline(var_99 / 1e6, color='orange', linestyle='-', lw=2,
                  label=f'VaR 99%: R$ {var_99/1e6:.2f}M')
        ax.axvline(cvar_99 / 1e6, color='red', linestyle='--', lw=2,
                  label=f'CVaR 99%: R$ {cvar_99/1e6:.2f}M')
        
        ax.set_xlabel('Perda (R$ Milhões)')
        ax.set_ylabel('Densidade')
        ax.set_title('Value at Risk (VaR) e Expected Shortfall (CVaR)\nAutor: Luiz Tiago Wilcke')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self._salvar('11_var_cvar', fig)
    
    # =========================================================================
    # GRÁFICO 12: CAPITAL POR RATING
    # =========================================================================
    def grafico_capital_rating(self, ratings: List[str], capitais: List[float]):
        """Capital regulatório por classe de rating."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        cores = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(ratings)))
        bars = ax.bar(ratings, [c * 100 for c in capitais], color=cores, edgecolor='black')
        
        for bar, cap in zip(bars, capitais):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                   f'{cap*100:.1f}%', ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Rating de Crédito')
        ax.set_ylabel('Capital Regulatório (% EAD)')
        ax.set_title('Requerimento de Capital por Rating - Basileia III\nAutor: Luiz Tiago Wilcke')
        ax.grid(True, alpha=0.3, axis='y')
        
        self._salvar('12_capital_rating', fig)
    
    # =========================================================================
    # GRÁFICO 13: STRESS TESTING
    # =========================================================================
    def grafico_stress_testing(self, cenarios: List[str], perdas: List[float], el: float):
        """Resultados de stress testing."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        cores = ['green', 'gold', 'orange', 'red']
        bars = ax.barh(cenarios, [p / 1e6 for p in perdas], color=cores, edgecolor='black')
        
        ax.axvline(el / 1e6, color='blue', linestyle='--', lw=2,
                  label=f'Perda Esperada: R$ {el/1e6:.2f}M')
        
        for bar, perda in zip(bars, perdas):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                   f'R$ {perda/1e6:.2f}M', ha='left', va='center', fontsize=11)
        
        ax.set_xlabel('Perda Total (R$ Milhões)')
        ax.set_title('Stress Testing - Cenários Macroeconômicos\nAutor: Luiz Tiago Wilcke')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, axis='x')
        
        self._salvar('13_stress_testing', fig)
    
    # =========================================================================
    # GRÁFICO 14: ACF/PACF
    # =========================================================================
    def grafico_acf_pacf(self, serie: np.ndarray, lags: int = 24):
        """Gráficos ACF e PACF."""
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        plot_acf(serie, lags=lags, ax=ax1, alpha=0.05)
        ax1.set_title('Função de Autocorrelação (ACF)')
        ax1.set_xlabel('Lag')
        
        plot_pacf(serie, lags=lags, ax=ax2, alpha=0.05)
        ax2.set_title('Função de Autocorrelação Parcial (PACF)')
        ax2.set_xlabel('Lag')
        
        fig.suptitle('ACF e PACF - Série de Inadimplência\nAutor: Luiz Tiago Wilcke', fontsize=14)
        plt.tight_layout()
        
        self._salvar('14_acf_pacf', fig)
    
    # =========================================================================
    # GRÁFICO 15: COMPARAÇÃO CÓPULAS
    # =========================================================================
    def grafico_copulas(self, u1_gauss: np.ndarray, u2_gauss: np.ndarray,
                       u1_t: np.ndarray, u2_t: np.ndarray):
        """Comparação de cópula Gaussiana vs t-Student."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1.scatter(u1_gauss, u2_gauss, alpha=0.2, s=5, c='blue')
        ax1.set_xlabel('U₁')
        ax1.set_ylabel('U₂')
        ax1.set_title('Cópula Gaussiana')
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])
        
        ax2.scatter(u1_t, u2_t, alpha=0.2, s=5, c='red')
        ax2.set_xlabel('U₁')
        ax2.set_ylabel('U₂')
        ax2.set_title('Cópula t-Student (ν=4)')
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1])
        
        fig.suptitle('Comparação de Cópulas - Dependência de Cauda\nAutor: Luiz Tiago Wilcke', fontsize=14)
        plt.tight_layout()
        
        self._salvar('15_copulas', fig)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Gera todos os 15 gráficos com dados simulados."""
    np.random.seed(42)
    
    gerador = GeradorGraficos('graficos')
    
    print("="*60)
    print("GERANDO 15 GRÁFICOS DO SISTEMA SAAC-BR")
    print("="*60)
    
    # 1. Distribuição PD
    pds = np.random.beta(2, 50, 10000)
    gerador.grafico_distribuicao_pd(pds)
    
    # 2. ROC
    y_true = np.random.binomial(1, 0.05, 5000)
    y_prob = np.clip(y_true * 0.6 + np.random.beta(2, 10, 5000) * 0.4, 0, 1)
    gerador.grafico_curva_roc(y_true, y_prob)
    
    # 3. KS
    gerador.grafico_curva_ks(y_true, y_prob)
    
    # 4. Distribuição Perdas
    perdas = np.random.lognormal(15, 1, 10000)
    gerador.grafico_distribuicao_perdas(perdas)
    
    # 5. Série Inadimplência
    datas = pd.date_range('2020-01-01', periods=60, freq='MS')
    inad = 0.05 + 0.02 * np.sin(np.linspace(0, 4*np.pi, 60)) + np.random.randn(60) * 0.005
    gerador.grafico_serie_inadimplencia(datas, inad)
    
    # 6. STL
    serie_stl = pd.Series(inad, index=datas)
    gerador.grafico_decomposicao_stl(serie_stl)
    
    # 7. GARCH
    vol = 0.02 + np.abs(np.random.randn(60)) * 0.01
    gerador.grafico_volatilidade_garch(datas, vol)
    
    # 8. Vasicek
    tempos = np.linspace(0, 2, 252)
    trajetorias = 0.10 + 0.02 * np.cumsum(np.random.randn(100, 252), axis=1) / np.sqrt(252)
    gerador.grafico_trajetorias_vasicek(tempos, trajetorias, theta=0.10)
    
    # 9. Correlação
    corr = pd.DataFrame(np.random.uniform(-0.5, 0.8, (6, 6)),
                       columns=['Score', 'Renda', 'Prazo', 'Valor', 'Idade', 'Tempo'],
                       index=['Score', 'Renda', 'Prazo', 'Valor', 'Idade', 'Tempo'])
    np.fill_diagonal(corr.values, 1)
    corr = (corr + corr.T) / 2
    gerador.grafico_heatmap_correlacao(corr)
    
    # 10. Lorenz
    gerador.grafico_curva_lorenz(y_true, y_prob)
    
    # 11. VaR/CVaR
    gerador.grafico_var_cvar(perdas)
    
    # 12. Capital Rating
    ratings = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC']
    capitais = [0.01, 0.02, 0.04, 0.06, 0.10, 0.15, 0.25]
    gerador.grafico_capital_rating(ratings, capitais)
    
    # 13. Stress
    cenarios = ['Base', 'Leve', 'Moderado', 'Severo']
    perdas_stress = [5e7, 8e7, 15e7, 35e7]
    gerador.grafico_stress_testing(cenarios, perdas_stress, el=5e7)
    
    # 14. ACF/PACF
    gerador.grafico_acf_pacf(inad)
    
    # 15. Cópulas
    from scipy.stats import norm, t
    rho = 0.6
    z1 = np.random.randn(1000)
    z2 = rho * z1 + np.sqrt(1-rho**2) * np.random.randn(1000)
    u1_gauss = norm.cdf(z1)
    u2_gauss = norm.cdf(z2)
    
    chi = np.random.chisquare(4, 1000)
    t1 = z1 / np.sqrt(chi/4)
    t2 = z2 / np.sqrt(chi/4)
    u1_t = t.cdf(t1, 4)
    u2_t = t.cdf(t2, 4)
    gerador.grafico_copulas(u1_gauss, u2_gauss, u1_t, u2_t)
    
    print(f"\n✓ {len(gerador.graficos_gerados)} gráficos gerados em '{gerador.diretorio}/'")

if __name__ == "__main__":
    main()

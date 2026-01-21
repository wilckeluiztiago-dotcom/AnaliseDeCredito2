# -*- coding: utf-8 -*-
"""
Módulo: mod_distribuicoes.py
Descrição: Ajuste e análise de distribuições de probabilidade para crédito.
           Inclui Normal, Log-Normal, Beta, Gamma, Pareto e misturas.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# AJUSTADOR DE DISTRIBUIÇÕES
# =============================================================================
class AjustadorDistribuicao:
    """
    Ajusta distribuições de probabilidade aos dados e avalia goodness-of-fit.
    
    Distribuições suportadas:
    - Normal: dados simétricos
    - Log-Normal: dados positivos assimétricos (renda, valores)
    - Beta: dados limitados [0,1] (LGD, taxas)
    - Gamma: dados positivos (tempos, valores)
    - Exponencial: tempos de espera
    - Pareto: caudas pesadas (valores extremos)
    - Weibull: tempo até falha (sobrevivência)
    """
    
    DISTRIBUICOES = {
        'normal': scipy_stats.norm,
        'lognormal': scipy_stats.lognorm,
        'beta': scipy_stats.beta,
        'gamma': scipy_stats.gamma,
        'exponencial': scipy_stats.expon,
        'pareto': scipy_stats.pareto,
        'weibull': scipy_stats.weibull_min,
        't_student': scipy_stats.t,
        'uniforme': scipy_stats.uniform
    }
    
    def __init__(self):
        self.resultados_ajuste: Dict[str, Dict] = {}
        self.melhor_ajuste: Optional[str] = None
    
    def ajustar(self, dados: np.ndarray, distribuicao: str) -> Dict:
        """
        Ajusta uma distribuição específica aos dados.
        
        Returns:
            Dict com parâmetros estimados e métricas de ajuste
        """
        dados_limpos = dados[~np.isnan(dados)]
        
        if len(dados_limpos) < 10:
            return {'erro': 'Dados insuficientes'}
        
        dist = self.DISTRIBUICOES.get(distribuicao)
        if dist is None:
            return {'erro': f'Distribuição {distribuicao} não suportada'}
        
        try:
            # Ajustar parâmetros via MLE
            params = dist.fit(dados_limpos)
            
            # Teste Kolmogorov-Smirnov
            ks_stat, ks_pvalue = scipy_stats.kstest(dados_limpos, distribuicao, args=params)
            
            # Log-verossimilhança
            log_lik = np.sum(dist.logpdf(dados_limpos, *params))
            
            # AIC e BIC
            n = len(dados_limpos)
            k = len(params)
            aic = 2 * k - 2 * log_lik
            bic = k * np.log(n) - 2 * log_lik
            
            resultado = {
                'distribuicao': distribuicao,
                'parametros': params,
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pvalue,
                'log_likelihood': log_lik,
                'aic': aic,
                'bic': bic,
                'n': n
            }
            
            self.resultados_ajuste[distribuicao] = resultado
            return resultado
            
        except Exception as e:
            return {'erro': str(e)}
    
    def ajustar_todas(self, dados: np.ndarray, 
                     distribuicoes: List[str] = None) -> pd.DataFrame:
        """Ajusta várias distribuições e compara."""
        if distribuicoes is None:
            distribuicoes = ['normal', 'lognormal', 'gamma', 'exponencial']
        
        resultados = []
        for dist in distribuicoes:
            res = self.ajustar(dados, dist)
            if 'erro' not in res:
                resultados.append(res)
        
        if resultados:
            df = pd.DataFrame(resultados)
            df = df.sort_values('aic')
            self.melhor_ajuste = df.iloc[0]['distribuicao']
            return df
        
        return pd.DataFrame()
    
    def obter_melhor(self) -> Dict:
        """Retorna resultados do melhor ajuste."""
        if self.melhor_ajuste:
            return self.resultados_ajuste.get(self.melhor_ajuste, {})
        return {}

# =============================================================================
# GERADOR DE DISTRIBUIÇÕES PARA CRÉDITO
# =============================================================================
class DistribuicoesCredito:
    """Distribuições específicas para modelagem de crédito."""
    
    @staticmethod
    def gerar_pd_beta(n: int, alfa: float = 2, beta_param: float = 50) -> np.ndarray:
        """
        Gera probabilidades de default usando distribuição Beta.
        Beta(α, β) tem média α/(α+β).
        Para PD típica ~3-5%, usar α=2, β=50 → média ≈ 0.038
        """
        return np.random.beta(alfa, beta_param, n)
    
    @staticmethod
    def gerar_lgd_beta_inflacionada(n: int, prob_zero: float = 0.1,
                                    prob_um: float = 0.05,
                                    alfa: float = 2, beta_param: float = 3) -> np.ndarray:
        """
        Gera LGD usando distribuição Beta Inflacionada (ZOIB).
        
        LGD pode ser:
        - 0 (recuperação total) com probabilidade prob_zero
        - 1 (perda total) com probabilidade prob_um
        - Beta(α, β) nos demais casos
        """
        u = np.random.random(n)
        lgd = np.zeros(n)
        
        # Massa em 0
        mask_zero = u < prob_zero
        lgd[mask_zero] = 0
        
        # Massa em 1
        mask_um = (u >= prob_zero) & (u < prob_zero + prob_um)
        lgd[mask_um] = 1
        
        # Parte contínua Beta
        mask_beta = u >= (prob_zero + prob_um)
        n_beta = mask_beta.sum()
        lgd[mask_beta] = np.random.beta(alfa, beta_param, n_beta)
        
        return lgd
    
    @staticmethod
    def gerar_ead_gamma(n: int, media: float = 50000, cv: float = 0.8) -> np.ndarray:
        """
        Gera Exposure at Default usando distribuição Gamma.
        
        Gamma(k, θ) tem:
        - Média = k × θ
        - Variância = k × θ²
        - CV = 1/√k
        """
        k = 1 / (cv ** 2)  # shape
        theta = media / k   # scale
        return np.random.gamma(k, theta, n)
    
    @staticmethod
    def gerar_perda_pareto(n: int, alfa: float = 2.5, xm: float = 1000) -> np.ndarray:
        """
        Gera perdas severas usando distribuição de Pareto.
        Adequada para modelar caudas pesadas (EVT).
        
        X ~ Pareto(α, xm): P(X > x) = (xm/x)^α para x ≥ xm
        """
        return (np.random.pareto(alfa, n) + 1) * xm

# =============================================================================
# MISTURAS DE DISTRIBUIÇÕES
# =============================================================================
class MisturaDistribuicoes:
    """Modela misturas de distribuições (ex: bimodalidade em LGD)."""
    
    def __init__(self, n_componentes: int = 2):
        self.n_componentes = n_componentes
        self.pesos: List[float] = []
        self.parametros: List[Dict] = []
    
    def gerar_mistura_normais(self, n: int, 
                              medias: List[float], 
                              desvios: List[float],
                              pesos: List[float]) -> np.ndarray:
        """Gera amostras de uma mistura de normais."""
        assert len(medias) == len(desvios) == len(pesos)
        
        pesos = np.array(pesos) / sum(pesos)  # Normalizar
        componentes = np.random.choice(len(medias), size=n, p=pesos)
        
        amostras = np.array([
            np.random.normal(medias[c], desvios[c]) for c in componentes
        ])
        
        return amostras
    
    def gerar_mistura_lgd(self, n: int) -> np.ndarray:
        """
        Gera LGD bimodal típica:
        - Componente 1 (30%): recuperação alta (LGD baixa ~ Beta(2, 8))
        - Componente 2 (70%): recuperação baixa (LGD alta ~ Beta(3, 2))
        """
        componentes = np.random.choice([0, 1], size=n, p=[0.3, 0.7])
        lgd = np.zeros(n)
        
        # Componente 1: LGD baixa
        mask1 = componentes == 0
        lgd[mask1] = np.random.beta(2, 8, mask1.sum())
        
        # Componente 2: LGD alta
        mask2 = componentes == 1
        lgd[mask2] = np.random.beta(3, 2, mask2.sum())
        
        return lgd

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de distribuições."""
    np.random.seed(42)
    
    # Gerar dados de exemplo
    dados_renda = np.random.lognormal(mean=8.5, sigma=0.7, size=1000)
    
    # Ajustar distribuições
    ajustador = AjustadorDistribuicao()
    resultados = ajustador.ajustar_todas(dados_renda)
    
    print("="*60)
    print("AJUSTE DE DISTRIBUIÇÕES - RENDA")
    print("="*60)
    print(resultados[['distribuicao', 'ks_pvalue', 'aic', 'bic']].to_string())
    print(f"\nMelhor ajuste: {ajustador.melhor_ajuste}")
    
    # Gerar distribuições de crédito
    dist_credito = DistribuicoesCredito()
    
    print("\n--- DISTRIBUIÇÕES DE CRÉDITO ---")
    pd_samples = dist_credito.gerar_pd_beta(1000)
    print(f"PD: média={pd_samples.mean():.4f}, std={pd_samples.std():.4f}")
    
    lgd_samples = dist_credito.gerar_lgd_beta_inflacionada(1000)
    print(f"LGD: média={lgd_samples.mean():.4f}, std={lgd_samples.std():.4f}")
    print(f"     zeros={np.mean(lgd_samples==0):.2%}, uns={np.mean(lgd_samples==1):.2%}")
    
    ead_samples = dist_credito.gerar_ead_gamma(1000, media=50000)
    print(f"EAD: média={ead_samples.mean():.0f}, std={ead_samples.std():.0f}")

if __name__ == "__main__":
    main()

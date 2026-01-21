# -*- coding: utf-8 -*-
"""
Módulo: mod_vasicek.py
Descrição: Modelo de Vasicek para taxas de juros e spreads de crédito.
           SDE com reversão à média (mean-reverting).
           
           dr = κ(θ - r)dt + σdW
           
           Onde:
           - r: Taxa de juros/spread atual
           - κ: Velocidade de reversão à média
           - θ: Taxa de longo prazo (média)
           - σ: Volatilidade
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO DE VASICEK
# =============================================================================
class ModeloVasicek:
    """
    Implementa o modelo de Vasicek (1977) para taxas de juros.
    
    SDE: dr = κ(θ - r)dt + σdW
    
    Propriedades:
    - Mean-reversion: taxa reverte para θ ao longo do tempo
    - Gaussiano: r(t) tem distribuição normal
    - Pode assumir valores negativos (limitação)
    - Solução analítica disponível
    
    Aplicações em crédito:
    - Modelagem de spread de crédito
    - Evolução de taxas de inadimplência
    - Capital regulatório (factor models)
    """
    
    def __init__(self, r0: float, kappa: float, theta: float, sigma: float,
                 semente: int = 42):
        """
        Args:
            r0: Taxa inicial
            kappa: Velocidade de reversão à média
            theta: Taxa de longo prazo (média)
            sigma: Volatilidade
        """
        self.r0 = r0
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.semente = semente
        np.random.seed(semente)
        
        self.trajetorias: np.ndarray = np.array([])
        self.tempos: np.ndarray = np.array([])
    
    def simular_euler(self, T: float, n_passos: int,
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula via esquema de Euler-Maruyama.
        
        r(t+dt) = r(t) + κ(θ - r(t))dt + σ√dt Z
        """
        dt = T / n_passos
        self.tempos = np.linspace(0, T, n_passos + 1)
        
        r = np.zeros((n_trajetorias, n_passos + 1))
        r[:, 0] = self.r0
        
        for i in range(n_passos):
            dW = np.sqrt(dt) * np.random.randn(n_trajetorias)
            r[:, i+1] = r[:, i] + self.kappa * (self.theta - r[:, i]) * dt + self.sigma * dW
        
        self.trajetorias = r
        return self.tempos, r
    
    def simular_exato(self, T: float, n_passos: int,
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula via solução analítica (exata).
        
        r(t+dt) | r(t) ~ N(μ_cond, σ_cond²)
        
        Onde:
        μ_cond = θ + (r(t) - θ)e^(-κdt)
        σ_cond² = (σ²/2κ)(1 - e^(-2κdt))
        """
        dt = T / n_passos
        self.tempos = np.linspace(0, T, n_passos + 1)
        
        r = np.zeros((n_trajetorias, n_passos + 1))
        r[:, 0] = self.r0
        
        exp_k = np.exp(-self.kappa * dt)
        var_cond = (self.sigma**2 / (2 * self.kappa)) * (1 - np.exp(-2 * self.kappa * dt))
        std_cond = np.sqrt(var_cond)
        
        for i in range(n_passos):
            mu_cond = self.theta + (r[:, i] - self.theta) * exp_k
            r[:, i+1] = mu_cond + std_cond * np.random.randn(n_trajetorias)
        
        self.trajetorias = r
        return self.tempos, r
    
    def media_condicional(self, r: float, t: float) -> float:
        """
        E[r(t) | r(0) = r] = θ + (r - θ)e^(-κt)
        """
        return self.theta + (r - self.theta) * np.exp(-self.kappa * t)
    
    def variancia_condicional(self, t: float) -> float:
        """
        Var[r(t) | r(0)] = (σ²/2κ)(1 - e^(-2κt))
        """
        return (self.sigma**2 / (2 * self.kappa)) * (1 - np.exp(-2 * self.kappa * t))
    
    def distribuicao_estacionaria(self) -> Dict[str, float]:
        """
        Distribuição estacionária (t → ∞).
        
        r_∞ ~ N(θ, σ²/2κ)
        """
        var_inf = self.sigma**2 / (2 * self.kappa)
        return {
            'media': self.theta,
            'variancia': var_inf,
            'desvio_padrao': np.sqrt(var_inf)
        }
    
    def preco_zcb(self, r: float, T: float) -> float:
        """
        Preço de Zero-Coupon Bond no modelo Vasicek.
        
        P(t, T) = A(t,T) × exp(-B(t,T) × r(t))
        
        B(t,T) = (1 - e^(-κ(T-t))) / κ
        A(t,T) = exp[(B-T+t)(κ²θ - σ²/2)/κ² - σ²B²/4κ]
        """
        tau = T
        B = (1 - np.exp(-self.kappa * tau)) / self.kappa
        A = np.exp(
            (B - tau) * (self.kappa**2 * self.theta - self.sigma**2 / 2) / self.kappa**2
            - self.sigma**2 * B**2 / (4 * self.kappa)
        )
        return A * np.exp(-B * r)
    
    def calcular_estatisticas(self) -> Dict[str, float]:
        """Estatísticas das trajetórias simuladas."""
        if len(self.trajetorias) == 0:
            return {}
        
        r_T = self.trajetorias[:, -1]
        T = self.tempos[-1]
        
        media_teorica = self.media_condicional(self.r0, T)
        var_teorica = self.variancia_condicional(T)
        
        return {
            'media_teorica': media_teorica,
            'variancia_teorica': var_teorica,
            'media_empirica': np.mean(r_T),
            'variancia_empirica': np.var(r_T),
            'min': np.min(r_T),
            'max': np.max(r_T),
            'prob_negativo': np.mean(r_T < 0)
        }

# =============================================================================
# VASICEK PARA CRÉDITO (PD ESTOCÁSTICA)
# =============================================================================
class VasicekCredito:
    """
    Aplicação do Vasicek para modelagem de PD estocástica.
    
    Modelo de Fator Único de Crédito (Basel II):
    A_i = √ρ × Z + √(1-ρ) × ε_i
    
    Onde Z é o fator sistêmico (Vasicek) e ε_i é idiossincrático.
    """
    
    def __init__(self, pd_ttc: float, rho: float, semente: int = 42):
        """
        Args:
            pd_ttc: PD Through-the-Cycle (média de longo prazo)
            rho: Correlação de ativos (fator sistêmico)
        """
        self.pd_ttc = pd_ttc
        self.rho = rho
        np.random.seed(semente)
    
    def calcular_pd_condicional(self, Z: float) -> float:
        """
        PD condicional ao fator sistêmico Z.
        
        PD(Z) = Φ((Φ^-1(PD_TTC) - √ρ × Z) / √(1 - ρ))
        """
        numerador = norm.ppf(self.pd_ttc) - np.sqrt(self.rho) * Z
        denominador = np.sqrt(1 - self.rho)
        return norm.cdf(numerador / denominador)
    
    def simular_pd_pit(self, n_periodos: int, 
                       vasicek_params: Dict = None) -> np.ndarray:
        """
        Simula série temporal de PD Point-in-Time.
        
        O fator Z segue processo Vasicek e PD é função de Z.
        """
        if vasicek_params is None:
            vasicek_params = {'kappa': 0.5, 'theta': 0, 'sigma': 0.3}
        
        # Simular fator sistêmico via Vasicek
        vasicek_Z = ModeloVasicek(
            r0=0, 
            kappa=vasicek_params['kappa'],
            theta=vasicek_params['theta'],
            sigma=vasicek_params['sigma']
        )
        tempos, Z = vasicek_Z.simular_exato(T=n_periodos, n_passos=n_periodos)
        
        # Calcular PD PIT
        pd_pit = np.array([self.calcular_pd_condicional(z) for z in Z[0, :]])
        
        return pd_pit
    
    def capital_regulatorio(self, lgd: float = 0.45, 
                           nivel_confianca: float = 0.999) -> float:
        """
        Cálculo de capital regulatório (Basileia II ASRF).
        
        K = LGD × [Φ((Φ^-1(PD) + √ρ × Φ^-1(α)) / √(1-ρ)) - PD]
        """
        inv_pd = norm.ppf(self.pd_ttc)
        inv_alpha = norm.ppf(nivel_confianca)
        
        pd_stress = norm.cdf(
            (inv_pd + np.sqrt(self.rho) * inv_alpha) / np.sqrt(1 - self.rho)
        )
        
        K = lgd * (pd_stress - self.pd_ttc)
        return K

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo de Vasicek."""
    
    print("="*60)
    print("MODELO DE VASICEK")
    print("="*60)
    
    # Parâmetros típicos para taxa de juros Brasil
    vasicek = ModeloVasicek(
        r0=0.1225,      # SELIC atual 12.25%
        kappa=0.5,      # Velocidade de reversão
        theta=0.10,     # Taxa de longo prazo 10%
        sigma=0.02,     # Volatilidade 2%
        semente=42
    )
    
    # Simular
    tempos, r = vasicek.simular_exato(T=2.0, n_passos=504, n_trajetorias=10000)
    
    stats = vasicek.calcular_estatisticas()
    print(f"\nParâmetros: r0={vasicek.r0}, κ={vasicek.kappa}, θ={vasicek.theta}, σ={vasicek.sigma}")
    print(f"E[r(T)] teórica: {stats['media_teorica']*100:.2f}%")
    print(f"E[r(T)] empírica: {stats['media_empirica']*100:.2f}%")
    print(f"Prob(r < 0): {stats['prob_negativo']*100:.2f}%")
    
    print("\n--- DISTRIBUIÇÃO ESTACIONÁRIA ---")
    est = vasicek.distribuicao_estacionaria()
    print(f"Média: {est['media']*100:.2f}%")
    print(f"Desvio: {est['desvio_padrao']*100:.2f}%")
    
    # Aplicação para crédito
    print("\n--- VASICEK PARA CRÉDITO ---")
    credito = VasicekCredito(pd_ttc=0.05, rho=0.15)
    
    print(f"PD TTC: {credito.pd_ttc*100:.2f}%")
    print(f"PD Stress (Z=-2): {credito.calcular_pd_condicional(-2)*100:.2f}%")
    print(f"PD Favorável (Z=+2): {credito.calcular_pd_condicional(+2)*100:.2f}%")
    print(f"Capital Regulatório (99.9%): {credito.capital_regulatorio()*100:.2f}%")

if __name__ == "__main__":
    main()

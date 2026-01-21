# -*- coding: utf-8 -*-
"""
Módulo: mod_merton_jump.py
Descrição: Modelo de Merton Jump Diffusion para ativos com saltos.
           Combina GBM com processo de saltos de Poisson.
           
           dS/S = (μ - λk)dt + σdW + dJ
           
           Onde J é processo de salto composto de Poisson.
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
from scipy.stats import norm, poisson
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO MERTON JUMP DIFFUSION
# =============================================================================
class MertonJumpDiffusion:
    """
    Modelo de Merton (1976) com saltos de Poisson.
    
    SDE: dS/S = (μ - λk)dt + σdW + (J - 1)dN
    
    Onde:
    - μ: Drift (antes de compensação)
    - σ: Volatilidade da difusão
    - λ: Intensidade de saltos (média de saltos por ano)
    - J: Fator multiplicativo do salto (log-normal)
    - N: Processo de Poisson
    - k = E[J-1]: Média dos saltos (para compensar)
    
    Aplicações em crédito:
    - Modelagem de defaults como eventos de salto
    - Valor de ativos com choques súbitos
    - Modelo estrutural de Merton para PD
    """
    
    def __init__(self, S0: float, mu: float, sigma: float,
                 lambd: float, mu_j: float, sigma_j: float,
                 semente: int = 42):
        """
        Args:
            S0: Valor inicial do ativo
            mu: Drift (taxa de retorno)
            sigma: Volatilidade da componente difusão
            lambd: Intensidade de saltos (λ - média de saltos/ano)
            mu_j: Média do log-salto (μ_J)
            sigma_j: Desvio do log-salto (σ_J)
        """
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.lambd = lambd
        self.mu_j = mu_j
        self.sigma_j = sigma_j
        self.semente = semente
        np.random.seed(semente)
        
        # Compensador: E[exp(μ_j + σ_j²/2) - 1]
        self.k = np.exp(mu_j + 0.5 * sigma_j**2) - 1
        
        # Drift ajustado
        self.mu_ajustado = mu - lambd * self.k
    
    def simular(self, T: float, n_passos: int,
               n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula trajetórias do modelo Merton.
        
        S(t+dt) = S(t) × exp((μ_adj - σ²/2)dt + σ√dt Z) × Π(J_i)
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        S = np.zeros((n_trajetorias, n_passos + 1))
        S[:, 0] = self.S0
        
        for i in range(n_passos):
            # Componente difusão (log-retorno)
            Z = np.random.randn(n_trajetorias)
            log_ret_difusao = (self.mu_ajustado - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * Z
            
            # Componente salto
            n_saltos = np.random.poisson(self.lambd * dt, n_trajetorias)
            log_ret_salto = np.zeros(n_trajetorias)
            
            for j in range(n_trajetorias):
                if n_saltos[j] > 0:
                    # Soma de log-saltos normais
                    saltos = np.random.normal(self.mu_j, self.sigma_j, n_saltos[j])
                    log_ret_salto[j] = np.sum(saltos)
            
            # Atualizar preço
            S[:, i+1] = S[:, i] * np.exp(log_ret_difusao + log_ret_salto)
        
        return tempos, S
    
    def volatilidade_total(self) -> float:
        """
        Volatilidade total implícita (aprox.).
        
        σ_total² ≈ σ² + λ(μ_j² + σ_j²)
        """
        var_salto = self.lambd * (self.mu_j**2 + self.sigma_j**2)
        return np.sqrt(self.sigma**2 + var_salto)
    
    def probabilidade_salto(self, n: int, dt: float) -> float:
        """P(N(dt) = n) onde N é Poisson(λdt)."""
        return poisson.pmf(n, self.lambd * dt)
    
    def preco_call_merton(self, K: float, T: float, r: float, max_n: int = 50) -> float:
        """
        Preço de call europeia via fórmula de Merton (série infinita).
        
        C = Σ (e^(-λ'T) (λ'T)^n / n!) × BS(S, K, r_n, σ_n, T)
        
        λ' = λ(1 + k)
        """
        lambd_prime = self.lambd * (1 + self.k)
        
        preco = 0
        for n in range(max_n):
            # Parâmetros ajustados para n saltos
            sigma_n = np.sqrt(self.sigma**2 + n * self.sigma_j**2 / T)
            r_n = r - self.lambd * self.k + n * (self.mu_j + 0.5 * self.sigma_j**2) / T
            
            # Probabilidade Poisson
            prob_n = np.exp(-lambd_prime * T) * (lambd_prime * T)**n / np.math.factorial(n)
            
            # BS para n saltos
            d1 = (np.log(self.S0 / K) + (r_n + 0.5 * sigma_n**2) * T) / (sigma_n * np.sqrt(T))
            d2 = d1 - sigma_n * np.sqrt(T)
            
            bs_call = self.S0 * norm.cdf(d1) - K * np.exp(-r_n * T) * norm.cdf(d2)
            
            preco += prob_n * bs_call
        
        return preco

# =============================================================================
# MODELO DE MERTON ESTRUTURAL PARA CRÉDITO
# =============================================================================
class MertonEstrutural:
    """
    Modelo estrutural de Merton para risco de crédito.
    
    O valor dos ativos A(t) segue GBM e default ocorre se A(T) < D (dívida).
    
    Equidade = Call(A, D, σ_A, T)
    PD = P(A(T) < D) = N(-d2)
    
    d2 = (ln(A/D) + (r - σ²/2)T) / (σ√T)
    """
    
    def __init__(self, A0: float, D: float, sigma_A: float, r: float, T: float):
        """
        Args:
            A0: Valor atual dos ativos
            D: Valor de face da dívida (strike)
            sigma_A: Volatilidade dos ativos
            r: Taxa livre de risco
            T: Horizon de tempo (maturidade)
        """
        self.A0 = A0
        self.D = D
        self.sigma_A = sigma_A
        self.r = r
        self.T = T
    
    def d1(self) -> float:
        return (np.log(self.A0 / self.D) + (self.r + 0.5 * self.sigma_A**2) * self.T) / (self.sigma_A * np.sqrt(self.T))
    
    def d2(self) -> float:
        return self.d1() - self.sigma_A * np.sqrt(self.T)
    
    def probabilidade_default(self) -> float:
        """PD = N(-d2) (medida neutra ao risco)."""
        return norm.cdf(-self.d2())
    
    def distancia_default(self) -> float:
        """Distance to Default = d2 (medida de distância ao default)."""
        return self.d2()
    
    def valor_equity(self) -> float:
        """Valor do equity = Call sobre os ativos."""
        return self.A0 * norm.cdf(self.d1()) - self.D * np.exp(-self.r * self.T) * norm.cdf(self.d2())
    
    def valor_divida(self) -> float:
        """Valor de mercado da dívida."""
        return self.A0 - self.valor_equity()
    
    def spread_credito(self) -> float:
        """Spread de crédito implícito."""
        valor = self.valor_divida()
        yield_promised = -np.log(valor / self.D) / self.T
        return yield_promised - self.r

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo de Merton Jump Diffusion."""
    
    print("="*60)
    print("MODELO MERTON JUMP DIFFUSION")
    print("="*60)
    
    # Jump Diffusion
    merton = MertonJumpDiffusion(
        S0=100,
        mu=0.10,         # 10% retorno
        sigma=0.20,      # 20% vol difusão
        lambd=0.5,       # 0.5 saltos/ano
        mu_j=-0.10,      # Saltos negativos em média (-10%)
        sigma_j=0.15,    # Vol do salto
        semente=42
    )
    
    # Simular
    tempos, S = merton.simular(T=1.0, n_passos=252, n_trajetorias=10000)
    
    print(f"Vol total aprox: {merton.volatilidade_total()*100:.2f}%")
    print(f"Compensador k: {merton.k:.4f}")
    print(f"\nS(T) média: {np.mean(S[:,-1]):.2f}")
    print(f"S(T) mediana: {np.median(S[:,-1]):.2f}")
    print(f"S(T) desvio: {np.std(S[:,-1]):.2f}")
    
    # Modelo Estrutural
    print("\n" + "="*60)
    print("MODELO MERTON ESTRUTURAL (CRÉDITO)")
    print("="*60)
    
    estrutural = MertonEstrutural(
        A0=100,      # Ativos = 100
        D=70,        # Dívida = 70 (leverage 70%)
        sigma_A=0.25,# Vol ativos 25%
        r=0.05,      # Taxa 5%
        T=1.0        # 1 ano
    )
    
    print(f"PD (1 ano): {estrutural.probabilidade_default()*100:.2f}%")
    print(f"Distance to Default: {estrutural.distancia_default():.2f}")
    print(f"Valor Equity: {estrutural.valor_equity():.2f}")
    print(f"Spread Crédito: {estrutural.spread_credito()*10000:.0f} bps")

if __name__ == "__main__":
    main()

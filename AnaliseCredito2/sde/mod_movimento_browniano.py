# -*- coding: utf-8 -*-
"""
Módulo: mod_movimento_browniano.py
Descrição: Movimento Browniano Geométrico (GBM) e variantes.
           Modelo fundamental para preços de ativos e taxas.
           
           SDE: dS = μ S dt + σ S dW
           
           Solução Analítica (Itô):
           S(t) = S(0) × exp((μ - σ²/2)t + σW(t))
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MOVIMENTO BROWNIANO GEOMÉTRICO
# =============================================================================
class MovimentoBrownianoGeometrico:
    """
    Implementa o Movimento Browniano Geométrico (GBM).
    
    SDE: dS = μ S dt + σ S dW
    
    Onde:
    - S: Preço/Valor do ativo
    - μ: Drift (taxa de crescimento)
    - σ: Volatilidade
    - W: Processo de Wiener
    
    Propriedades:
    - S(t) > 0 para todo t (adequado para preços)
    - log(S) segue movimento Browniano aritmético
    - E[S(t)] = S(0) × exp(μt)
    - Var[S(t)] = S(0)² × exp(2μt)(exp(σ²t) - 1)
    """
    
    def __init__(self, S0: float, mu: float, sigma: float, semente: int = 42):
        """
        Args:
            S0: Valor inicial
            mu: Drift (taxa de crescimento anual)
            sigma: Volatilidade (anual)
            semente: Semente aleatória
        """
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.semente = semente
        np.random.seed(semente)
        
        self.trajetorias: np.ndarray = np.array([])
        self.tempos: np.ndarray = np.array([])
    
    def simular_euler(self, T: float, n_passos: int, 
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula via esquema de Euler-Maruyama.
        
        S(t+dt) = S(t) + μ S(t) dt + σ S(t) dW
        
        Método de ordem 0.5 (convergência fraca ordem 1).
        """
        dt = T / n_passos
        self.tempos = np.linspace(0, T, n_passos + 1)
        
        S = np.zeros((n_trajetorias, n_passos + 1))
        S[:, 0] = self.S0
        
        for i in range(n_passos):
            dW = np.sqrt(dt) * np.random.randn(n_trajetorias)
            S[:, i+1] = S[:, i] * (1 + self.mu * dt + self.sigma * dW)
        
        self.trajetorias = S
        return self.tempos, S
    
    def simular_exato(self, T: float, n_passos: int,
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula via solução analítica (exata).
        
        S(t) = S(0) × exp((μ - σ²/2)t + σW(t))
        
        Mais preciso que Euler, especialmente para poucos passos.
        """
        dt = T / n_passos
        self.tempos = np.linspace(0, T, n_passos + 1)
        
        # Gerar W(t) acumulando incrementos
        dW = np.sqrt(dt) * np.random.randn(n_trajetorias, n_passos)
        W = np.zeros((n_trajetorias, n_passos + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)
        
        # Solução exata
        drift_ajustado = self.mu - 0.5 * self.sigma**2
        S = self.S0 * np.exp(drift_ajustado * self.tempos + self.sigma * W)
        
        self.trajetorias = S
        return self.tempos, S
    
    def calcular_estatisticas(self, t: float = None) -> Dict[str, float]:
        """Calcula estatísticas teóricas e empíricas."""
        if t is None:
            t = self.tempos[-1]
        
        # Teóricas
        media_teorica = self.S0 * np.exp(self.mu * t)
        var_teorica = self.S0**2 * np.exp(2 * self.mu * t) * (np.exp(self.sigma**2 * t) - 1)
        
        # Empíricas (valores finais)
        S_T = self.trajetorias[:, -1]
        
        return {
            'media_teorica': media_teorica,
            'variancia_teorica': var_teorica,
            'media_empirica': np.mean(S_T),
            'variancia_empirica': np.var(S_T),
            'erro_media_pct': abs(np.mean(S_T) - media_teorica) / media_teorica * 100,
            'min': np.min(S_T),
            'max': np.max(S_T),
            'mediana': np.median(S_T)
        }
    
    def calcular_retornos_log(self) -> np.ndarray:
        """Calcula log-retornos das trajetórias."""
        return np.diff(np.log(self.trajetorias), axis=1)
    
    def valor_em_risco(self, confianca: float = 0.99) -> float:
        """Calcula VaR das trajetórias simuladas."""
        S_T = self.trajetorias[:, -1]
        retorno = S_T / self.S0 - 1
        return np.percentile(retorno, (1 - confianca) * 100)

# =============================================================================
# MOVIMENTO BROWNIANO ARITMÉTICO
# =============================================================================
class MovimentoBrownianoAritmetico:
    """
    Movimento Browniano Aritmético.
    
    SDE: dX = μ dt + σ dW
    
    Solução: X(t) = X(0) + μt + σW(t)
    
    Pode assumir valores negativos. Usado para modelar spreads, 
    log-preços e outras variáveis que podem ser negativas.
    """
    
    def __init__(self, X0: float, mu: float, sigma: float, semente: int = 42):
        self.X0 = X0
        self.mu = mu
        self.sigma = sigma
        np.random.seed(semente)
    
    def simular(self, T: float, n_passos: int, 
               n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Simula via solução exata."""
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        dW = np.sqrt(dt) * np.random.randn(n_trajetorias, n_passos)
        W = np.zeros((n_trajetorias, n_passos + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)
        
        X = self.X0 + self.mu * tempos + self.sigma * W
        
        return tempos, X

# =============================================================================
# GBM COM SALTOS (JUMP DIFFUSION SIMPLES)
# =============================================================================
class GBMComSaltos:
    """
    GBM com saltos de Poisson (simplificado).
    
    dS/S = μ dt + σ dW + J dN
    
    Onde N é processo de Poisson e J é tamanho do salto.
    """
    
    def __init__(self, S0: float, mu: float, sigma: float,
                 lambda_poisson: float, mu_salto: float, sigma_salto: float,
                 semente: int = 42):
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.lambda_ = lambda_poisson  # Intensidade de saltos
        self.mu_j = mu_salto          # Média do log-salto
        self.sigma_j = sigma_salto     # Desvio do log-salto
        np.random.seed(semente)
    
    def simular(self, T: float, n_passos: int,
               n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Simula GBM com saltos."""
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        S = np.zeros((n_trajetorias, n_passos + 1))
        S[:, 0] = self.S0
        
        for i in range(n_passos):
            # Componente difusão
            dW = np.sqrt(dt) * np.random.randn(n_trajetorias)
            
            # Componente salto (Poisson)
            n_saltos = np.random.poisson(self.lambda_ * dt, n_trajetorias)
            
            # Tamanho dos saltos (log-normal)
            saltos = np.zeros(n_trajetorias)
            for j in range(n_trajetorias):
                if n_saltos[j] > 0:
                    J = np.random.lognormal(self.mu_j, self.sigma_j, n_saltos[j])
                    saltos[j] = np.prod(J) - 1  # Multiplicativo
            
            S[:, i+1] = S[:, i] * np.exp(
                (self.mu - 0.5 * self.sigma**2) * dt + 
                self.sigma * dW
            ) * (1 + saltos)
        
        return tempos, S

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de Movimento Browniano."""
    
    print("="*60)
    print("MOVIMENTO BROWNIANO GEOMÉTRICO")
    print("="*60)
    
    # GBM padrão
    gbm = MovimentoBrownianoGeometrico(S0=100, mu=0.10, sigma=0.20, semente=42)
    tempos, S = gbm.simular_exato(T=1.0, n_passos=252, n_trajetorias=10000)
    
    stats = gbm.calcular_estatisticas()
    print(f"S0 = 100, μ = 10%, σ = 20%, T = 1 ano")
    print(f"E[S(T)] teórico: {stats['media_teorica']:.2f}")
    print(f"E[S(T)] empírico: {stats['media_empirica']:.2f}")
    print(f"Erro: {stats['erro_media_pct']:.2f}%")
    print(f"VaR 99%: {gbm.valor_em_risco(0.99)*100:.2f}%")
    
    # GBM com saltos
    print("\n--- GBM COM SALTOS ---")
    gbm_jump = GBMComSaltos(S0=100, mu=0.10, sigma=0.20,
                           lambda_poisson=0.5, mu_salto=-0.05, sigma_salto=0.10)
    t_j, S_j = gbm_jump.simular(T=1.0, n_passos=252, n_trajetorias=1000)
    
    print(f"Média S(T) sem saltos: {stats['media_empirica']:.2f}")
    print(f"Média S(T) com saltos: {np.mean(S_j[:, -1]):.2f}")

if __name__ == "__main__":
    main()

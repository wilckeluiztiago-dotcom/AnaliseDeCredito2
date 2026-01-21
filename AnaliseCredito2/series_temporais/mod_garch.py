# -*- coding: utf-8 -*-
"""
Módulo: mod_garch.py
Descrição: Implementação Customizada de GARCH(1,1) via Máxima Verossimilhança.
           σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1}
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ModeloGARCH:
    """
    Implementação manual de GARCH(1,1) com distribuição Normal.
    Robustness fallback quando a lib 'arch' não está disponível.
    """
    
    def __init__(self, retornos: pd.Series):
        """
        Args:
            retornos: Série de retornos (média zero assumida ou subtraída internamente)
        """
        # Garantir array numpy e remover NaNs
        self.retornos = retornos.dropna().values
        # Centralizar na média para garantir resíduos
        self.mu = np.mean(self.retornos)
        self.residuos = self.retornos - self.mu
        
        self.params = None # [omega, alpha, beta]
        self.sigma2 = None
        
    def _log_likelihood(self, params, residuos):
        """Função de Log-Verossimilhança (Negativa) para minimização."""
        omega, alpha, beta = params
        
        # Restrições de estabilidade
        if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta) >= 1: # Instável ou Invalido
            return 1e10
            
        n = len(residuos)
        sigma2 = np.zeros(n)
        
        # Inicialização da variância (longo prazo)
        sigma2[0] = omega / (1 - alpha - beta)
        
        # Loop GARCH
        for t in range(1, n):
            sigma2[t] = omega + alpha * (residuos[t-1]**2) + beta * sigma2[t-1]
            
        # Log-Likelihood Gaussiana
        # L = -0.5 * sum( log(2pi) + log(sigma2_t) + epsilon_t^2/sigma2_t )
        log_lik = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + (residuos**2) / sigma2)
        
        return -log_lik # Retorna negativo para minimizar
    
    def ajustar(self):
        """Estima os parâmetros (ω, α, β)."""
        logger.info("Ajustando modelo GARCH(1,1)...")
        
        # Chute inicial
        # alpha + beta < 1 (persistencia < 1)
        # alpha baixo, beta alto é comum em finanças (0.05, 0.90)
        desvio_global = np.var(self.residuos)
        omega_init = desvio_global * 0.05
        alpha_init = 0.05
        beta_init = 0.90
        
        initial_params = [omega_init, alpha_init, beta_init]
        bounds = ((1e-6, None), (0.0, 1.0), (0.0, 1.0))
        
        res = minimize(
            self._log_likelihood, 
            initial_params, 
            args=(self.residuos,),
            bounds=bounds,
            method='L-BFGS-B'
        )
        
        self.params = res.x
        omega, alpha, beta = self.params
        
        # Recalcular variâncias finais
        n = len(self.residuos)
        self.sigma2 = np.zeros(n)
        self.sigma2[0] = omega / (1 - alpha - beta)
        for t in range(1, n):
            self.sigma2[t] = omega + alpha * (self.residuos[t-1]**2) + beta * self.sigma2[t-1]
            
        logger.info(f"Ajuste Concluído. ω={omega:.6f}, α={alpha:.4f}, β={beta:.4f}")
        logger.info(f"Persistência: {alpha+beta:.4f}")
        
    def obter_volatilidade_condicional(self) -> np.ndarray:
        """Retorna a série de volatilidade (σ_t)."""
        if self.sigma2 is None:
            raise ValueError("Modelo não ajustado.")
        return np.sqrt(self.sigma2)
    
    def prever_volatilidade(self, horizontes: int = 10) -> np.ndarray:
        """
        Previsão de volatilidade σ²_{t+k}.
        E[σ²_{t+k}] = V_L + (α+β)^(k-1) * (σ²_{t+1} - V_L)
        """
        if self.sigma2 is None:
            raise ValueError("Modelo não ajustado.")
            
        omega, alpha, beta = self.params
        var_longo_prazo = omega / (1 - alpha - beta)
        persist = alpha + beta
        
        # Ultima variância estimada
        ultima_var = self.sigma2[-1]
        # Próximo passo (t+1)
        # σ²_{t+1} = ω + α ε²_t + β σ²_t
        prox_var = omega + alpha * (self.residuos[-1]**2) + beta * ultima_var
        
        previsoes = []
        previsoes.append(prox_var)
        
        # Passos subsequentes convergem para Long Run Variance
        current = prox_var
        for k in range(1, horizontes):
            # E[σ²_{t+k}] = ω + (α+β)E[σ²_{t+k-1}]
            # Simplificando: converge exponencialmente para a média
            next_v = omega + persist * current
            previsoes.append(next_v)
            current = next_v
            
        return np.sqrt(np.array(previsoes))

    def plotar_volatilidade(self):
        """Plota os retornos e a volatilidade estimada."""
        if self.sigma2 is None:
            return
            
        vol = self.obter_volatilidade_condicional()
        
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        ax[0].plot(self.retornos, color='blue', lw=1, alpha=0.6)
        ax[0].set_title('Retornos e Volatilidade (±2σ)')
        # Bandas de Bollinger GARCH
        ax[0].plot(2*vol, color='red', lw=1)
        ax[0].plot(-2*vol, color='red', lw=1)
        
        ax[1].plot(vol, color='orange', lw=1.5)
        ax[1].set_title(f'Volatilidade Condicional (σ) - GARCH(1,1) | α+β={sum(self.params[1:]):.3f}')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Teste com dados simulados
    np.random.seed(42)
    n = 1000
    w = 0.00001
    a = 0.1
    b = 0.85
    
    e = np.random.randn(n)
    r = np.zeros(n)
    sig2 = np.zeros(n)
    sig2[0] = w / (1 - a - b)
    
    for t in range(1, n):
        sig2[t] = w + a * (r[t-1]**2) + b * sig2[t-1]
        r[t] = np.sqrt(sig2[t]) * e[t]
        
    garch = ModeloGARCH(pd.Series(r))
    garch.ajustar()
    
    # Validar se recuperou parametros proximos
    print("\nParâmetros Reais: w=1e-5, a=0.10, b=0.85")
    print("Previsão (5 dias):", garch.prever_volatilidade(5))

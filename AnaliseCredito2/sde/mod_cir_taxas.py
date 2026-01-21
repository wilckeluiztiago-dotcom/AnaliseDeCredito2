# -*- coding: utf-8 -*-
"""
Módulo: mod_cir_taxas.py
Descrição: Modelo de Cox-Ingersoll-Ross (CIR) para taxas de juros.
           Garante taxas não-negativas (melhoria sobre Vasicek).
           
           dr = κ(θ - r)dt + σ√r dW
           
           Condição de Feller: 2κθ ≥ σ² (garante r > 0)
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
from scipy.stats import ncx2
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO CIR
# =============================================================================
class ModeloCIR:
    """
    Modelo de Cox-Ingersoll-Ross (1985).
    
    SDE: dr = κ(θ - r)dt + σ√r dW
    
    Vantagens sobre Vasicek:
    - Taxas sempre não-negativas (se condição de Feller atendida)
    - Volatilidade proporcional à √r (mais realista)
    
    Condição de Feller: 2κθ ≥ σ²
    Se não atendida, r pode tocar zero (mas não cruza).
    """
    
    def __init__(self, r0: float, kappa: float, theta: float, sigma: float,
                 semente: int = 42):
        self.r0 = r0
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.semente = semente
        np.random.seed(semente)
        
        # Verificar condição de Feller
        self.condicao_feller = 2 * kappa * theta / (sigma ** 2)
        if self.condicao_feller < 1:
            logger.warning(f"Condição de Feller não atendida: {self.condicao_feller:.2f} < 1. "
                          "Taxa pode tocar zero.")
    
    def simular_euler(self, T: float, n_passos: int,
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula via Euler com reflexão (truncamento em 0).
        
        Para evitar valores negativos, usamos max(r, 0) na volatilidade.
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        r = np.zeros((n_trajetorias, n_passos + 1))
        r[:, 0] = self.r0
        
        for i in range(n_passos):
            r_atual = np.maximum(r[:, i], 0)  # Reflexão
            dW = np.sqrt(dt) * np.random.randn(n_trajetorias)
            
            drift = self.kappa * (self.theta - r_atual) * dt
            difusao = self.sigma * np.sqrt(r_atual) * dW
            
            r[:, i+1] = np.maximum(r_atual + drift + difusao, 0)
        
        return tempos, r
    
    def simular_milstein(self, T: float, n_passos: int,
                        n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Esquema de Milstein (melhor precisão que Euler).
        
        Adiciona termo de correção: (1/4)σ² × (dW² - dt)
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        r = np.zeros((n_trajetorias, n_passos + 1))
        r[:, 0] = self.r0
        
        for i in range(n_passos):
            r_atual = np.maximum(r[:, i], 1e-10)
            dW = np.sqrt(dt) * np.random.randn(n_trajetorias)
            
            drift = self.kappa * (self.theta - r_atual) * dt
            difusao = self.sigma * np.sqrt(r_atual) * dW
            milstein = 0.25 * self.sigma**2 * (dW**2 - dt)
            
            r[:, i+1] = np.maximum(r_atual + drift + difusao + milstein, 0)
        
        return tempos, r
    
    def simular_exato(self, T: float, n_passos: int,
                     n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulação exata via distribuição não-central chi-quadrado.
        
        r(t+dt) | r(t) ~ (σ²(1-e^(-κdt))/(4κ)) × χ²_d(λ)
        
        Onde d = 4κθ/σ² e λ = 4κe^(-κdt)r(t) / (σ²(1-e^(-κdt)))
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        r = np.zeros((n_trajetorias, n_passos + 1))
        r[:, 0] = self.r0
        
        c = self.sigma**2 * (1 - np.exp(-self.kappa * dt)) / (4 * self.kappa)
        d = 4 * self.kappa * self.theta / self.sigma**2  # Graus de liberdade
        
        for i in range(n_passos):
            # Parâmetro de não-centralidade
            lambd = 4 * self.kappa * np.exp(-self.kappa * dt) * r[:, i] / (
                self.sigma**2 * (1 - np.exp(-self.kappa * dt))
            )
            lambd = np.maximum(lambd, 0)
            
            # Amostra da chi-quadrado não-central
            r[:, i+1] = c * np.random.noncentral_chisquare(d, lambd)
        
        return tempos, r
    
    def media_condicional(self, r: float, t: float) -> float:
        """E[r(t) | r(0) = r] = θ + (r - θ)e^(-κt)"""
        return self.theta + (r - self.theta) * np.exp(-self.kappa * t)
    
    def variancia_condicional(self, r: float, t: float) -> float:
        """Var[r(t) | r(0) = r]"""
        exp_kt = np.exp(-self.kappa * t)
        term1 = r * (self.sigma**2 / self.kappa) * (exp_kt - np.exp(-2 * self.kappa * t))
        term2 = self.theta * (self.sigma**2 / (2 * self.kappa)) * (1 - exp_kt)**2
        return term1 + term2
    
    def preco_zcb(self, r: float, T: float) -> float:
        """
        Preço de Zero-Coupon Bond no modelo CIR.
        """
        gamma = np.sqrt(self.kappa**2 + 2 * self.sigma**2)
        
        B = 2 * (np.exp(gamma * T) - 1) / (
            (gamma + self.kappa) * (np.exp(gamma * T) - 1) + 2 * gamma
        )
        
        A = (
            2 * gamma * np.exp((self.kappa + gamma) * T / 2) /
            ((gamma + self.kappa) * (np.exp(gamma * T) - 1) + 2 * gamma)
        ) ** (2 * self.kappa * self.theta / self.sigma**2)
        
        return A * np.exp(-B * r)

# =============================================================================
# CIR++ (EXTENSÃO HULL-WHITE)
# =============================================================================
class ModeloCIRPlusPlus:
    """
    CIR++ para calibração à estrutura a termo observada.
    
    r(t) = x(t) + φ(t)
    
    Onde x(t) segue CIR e φ(t) é shift determinístico.
    """
    
    def __init__(self, cir_base: ModeloCIR, curva_zero: callable = None):
        self.cir = cir_base
        self.curva_zero = curva_zero or (lambda t: 0.10)  # Default 10%
        self.phi = {}
    
    def calibrar_phi(self, tempos: np.ndarray) -> np.ndarray:
        """Calcula shift φ(t) para match com curva observada."""
        # Implementação simplificada
        phi = np.array([self.curva_zero(t) - self.cir.theta for t in tempos])
        return phi

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo CIR."""
    
    print("="*60)
    print("MODELO COX-INGERSOLL-ROSS (CIR)")
    print("="*60)
    
    # Parâmetros
    cir = ModeloCIR(
        r0=0.10,       # 10%
        kappa=0.5,     # Velocidade reversão
        theta=0.08,    # Longo prazo 8%
        sigma=0.10,    # Volatilidade
        semente=42
    )
    
    print(f"Condição de Feller: {cir.condicao_feller:.2f} {'✓' if cir.condicao_feller >= 1 else '✗'}")
    
    # Simular
    tempos, r_euler = cir.simular_euler(T=2.0, n_passos=504, n_trajetorias=10000)
    _, r_exato = cir.simular_exato(T=2.0, n_passos=504, n_trajetorias=10000)
    
    print(f"\nSimulação T=2 anos, 10000 trajetórias:")
    print(f"  Euler: média={np.mean(r_euler[:,-1])*100:.2f}%, min={np.min(r_euler):.6f}")
    print(f"  Exato: média={np.mean(r_exato[:,-1])*100:.2f}%, min={np.min(r_exato):.6f}")
    
    # Preço de Bond
    print(f"\nPreço ZCB (r=10%, T=1): {cir.preco_zcb(0.10, 1.0):.4f}")
    print(f"Preço ZCB (r=10%, T=5): {cir.preco_zcb(0.10, 5.0):.4f}")

if __name__ == "__main__":
    main()

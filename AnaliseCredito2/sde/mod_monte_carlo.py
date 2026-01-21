# -*- coding: utf-8 -*-
"""
Módulo: mod_monte_carlo.py
Descrição: Motor de simulação Monte Carlo para análise de risco de crédito.
           Inclui VaR, Expected Shortfall e simulação de perdas de carteira.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, List, Tuple, Optional
import logging
from concurrent.futures import ProcessPoolExecutor
import time

logger = logging.getLogger(__name__)

# =============================================================================
# MOTOR MONTE CARLO
# =============================================================================
class MotorMonteCarlo:
    """
    Motor principal de simulação Monte Carlo.
    
    Aplicações:
    - VaR e CVaR de carteira
    - Distribuição de perdas
    - Simulação de defaults correlacionados
    """
    
    def __init__(self, n_simulacoes: int = 10000, semente: int = 42):
        self.n_simulacoes = n_simulacoes
        self.semente = semente
        np.random.seed(semente)
        
        self.resultados: Dict = {}
    
    def simular_carteira_vasicek(self, pds: np.ndarray, lgds: np.ndarray,
                                 eads: np.ndarray, rho: float) -> np.ndarray:
        """
        Simula perdas de carteira usando modelo de fator único (Vasicek).
        
        Cada operação tem:
        A_i = √ρ × Z + √(1-ρ) × ε_i
        Default_i = 1 se A_i < Φ^(-1)(PD_i)
        Perda_i = LGD_i × EAD_i × Default_i
        """
        n_operacoes = len(pds)
        
        # Thresholds de default
        thresholds = norm.ppf(pds)
        
        perdas_simuladas = np.zeros(self.n_simulacoes)
        
        for sim in range(self.n_simulacoes):
            # Fator sistemático
            Z = np.random.randn()
            
            # Fatores idiossincráticos
            epsilon = np.random.randn(n_operacoes)
            
            # Valor do ativo latente
            A = np.sqrt(rho) * Z + np.sqrt(1 - rho) * epsilon
            
            # Defaults
            defaults = (A < thresholds).astype(float)
            
            # Perda total
            perdas_simuladas[sim] = np.sum(lgds * eads * defaults)
        
        return perdas_simuladas
    
    def calcular_var(self, perdas: np.ndarray, nivel: float = 0.99) -> float:
        """
        Value at Risk.
        VaR_α = Percentil (1-α) × 100% das perdas
        """
        return np.percentile(perdas, nivel * 100)
    
    def calcular_cvar(self, perdas: np.ndarray, nivel: float = 0.99) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).
        CVaR = E[L | L > VaR]
        """
        var = self.calcular_var(perdas, nivel)
        return np.mean(perdas[perdas >= var])
    
    def analisar_distribuicao(self, perdas: np.ndarray) -> Dict:
        """Análise completa da distribuição de perdas."""
        return {
            'media': np.mean(perdas),
            'desvio': np.std(perdas),
            'mediana': np.median(perdas),
            'min': np.min(perdas),
            'max': np.max(perdas),
            'var_95': self.calcular_var(perdas, 0.95),
            'var_99': self.calcular_var(perdas, 0.99),
            'var_999': self.calcular_var(perdas, 0.999),
            'cvar_99': self.calcular_cvar(perdas, 0.99),
            'skewness': self._skewness(perdas),
            'kurtosis': self._kurtosis(perdas)
        }
    
    def _skewness(self, x: np.ndarray) -> float:
        n = len(x)
        m = np.mean(x)
        s = np.std(x)
        return np.sum((x - m)**3) / (n * s**3) if s > 0 else 0
    
    def _kurtosis(self, x: np.ndarray) -> float:
        n = len(x)
        m = np.mean(x)
        s = np.std(x)
        return np.sum((x - m)**4) / (n * s**4) - 3 if s > 0 else 0

# =============================================================================
# SIMULADOR DE DEFAULTS CORRELACIONADOS
# =============================================================================
class SimuladorDefaultsCorrelacionados:
    """
    Simula defaults com estrutura de correlação via cópulas ou fatores.
    """
    
    def __init__(self, n_simulacoes: int = 10000, semente: int = 42):
        self.n_simulacoes = n_simulacoes
        np.random.seed(semente)
    
    def simular_gaussiana(self, pds: np.ndarray, 
                          matriz_corr: np.ndarray) -> np.ndarray:
        """
        Simula defaults com cópula Gaussiana.
        
        1. Gerar Z multivariado ~ N(0, Σ)
        2. U_i = Φ(Z_i)
        3. Default_i = 1 se U_i < PD_i
        """
        n = len(pds)
        
        # Decomposição de Cholesky
        L = np.linalg.cholesky(matriz_corr)
        
        defaults_matriz = np.zeros((self.n_simulacoes, n))
        
        for sim in range(self.n_simulacoes):
            Z_ind = np.random.randn(n)
            Z_corr = L @ Z_ind
            U = norm.cdf(Z_corr)
            defaults_matriz[sim, :] = (U < pds).astype(int)
        
        return defaults_matriz
    
    def simular_t_student(self, pds: np.ndarray, matriz_corr: np.ndarray,
                          df: int = 4) -> np.ndarray:
        """
        Simula defaults com cópula t-Student.
        Captura dependência de cauda (tail dependence).
        """
        n = len(pds)
        L = np.linalg.cholesky(matriz_corr)
        
        defaults_matriz = np.zeros((self.n_simulacoes, n))
        
        for sim in range(self.n_simulacoes):
            # Gerar t multivariado
            Z_ind = np.random.randn(n)
            Z_corr = L @ Z_ind
            chi2 = np.random.chisquare(df)
            T = Z_corr / np.sqrt(chi2 / df)
            
            # CDF t
            from scipy.stats import t as t_dist
            U = t_dist.cdf(T, df)
            
            defaults_matriz[sim, :] = (U < pds).astype(int)
        
        return defaults_matriz

# =============================================================================
# ANÁLISE DE STRESS MONTE CARLO
# =============================================================================
class StressTestMonteCarlo:
    """Stress testing via Monte Carlo com cenários macro."""
    
    def __init__(self, motor: MotorMonteCarlo):
        self.motor = motor
    
    def aplicar_stress_pd(self, pds_base: np.ndarray, 
                         fator_stress: float) -> np.ndarray:
        """
        Aplica stress nas PDs.
        PD_stress = min(1, PD_base × fator)
        """
        return np.minimum(pds_base * fator_stress, 0.99)
    
    def executar_cenarios(self, pds: np.ndarray, lgds: np.ndarray,
                         eads: np.ndarray, rho: float,
                         fatores_stress: List[float]) -> pd.DataFrame:
        """Executa MC para múltiplos cenários de stress."""
        resultados = []
        
        for fator in fatores_stress:
            pds_stress = self.aplicar_stress_pd(pds, fator)
            perdas = self.motor.simular_carteira_vasicek(pds_stress, lgds, eads, rho)
            stats = self.motor.analisar_distribuicao(perdas)
            stats['fator_stress'] = fator
            resultados.append(stats)
        
        return pd.DataFrame(resultados)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo Monte Carlo."""
    np.random.seed(42)
    
    print("="*60)
    print("SIMULAÇÃO MONTE CARLO - CARTEIRA DE CRÉDITO")
    print("="*60)
    
    # Carteira simulada
    n_operacoes = 1000
    pds = np.random.beta(2, 50, n_operacoes)  # PD média ~4%
    lgds = np.random.beta(3, 3, n_operacoes)  # LGD média ~50%
    eads = np.random.lognormal(10, 1, n_operacoes)  # EAD
    rho = 0.15  # Correlação de ativos
    
    print(f"Carteira: {n_operacoes} operações")
    print(f"PD média: {np.mean(pds)*100:.2f}%")
    print(f"LGD média: {np.mean(lgds)*100:.2f}%")
    print(f"EAD total: R$ {np.sum(eads):,.0f}")
    print(f"Correlação: {rho}")
    
    # Motor MC
    motor = MotorMonteCarlo(n_simulacoes=10000, semente=42)
    
    inicio = time.time()
    perdas = motor.simular_carteira_vasicek(pds, lgds, eads, rho)
    tempo = time.time() - inicio
    
    print(f"\nSimulação: {motor.n_simulacoes:,} cenários em {tempo:.2f}s")
    
    # Análise
    stats = motor.analisar_distribuicao(perdas)
    print(f"\n--- DISTRIBUIÇÃO DE PERDAS ---")
    print(f"Média (EL): R$ {stats['media']:,.0f}")
    print(f"Desvio: R$ {stats['desvio']:,.0f}")
    print(f"VaR 95%: R$ {stats['var_95']:,.0f}")
    print(f"VaR 99%: R$ {stats['var_99']:,.0f}")
    print(f"VaR 99.9%: R$ {stats['var_999']:,.0f}")
    print(f"CVaR 99%: R$ {stats['cvar_99']:,.0f}")
    
    # Capital
    el = stats['media']
    ul = stats['var_999'] - el
    print(f"\n--- CAPITAL ---")
    print(f"Perda Esperada (EL): R$ {el:,.0f}")
    print(f"Perda Inesperada (UL): R$ {ul:,.0f}")
    print(f"Capital 99.9%: {ul/np.sum(eads)*100:.2f}% da EAD")

if __name__ == "__main__":
    main()

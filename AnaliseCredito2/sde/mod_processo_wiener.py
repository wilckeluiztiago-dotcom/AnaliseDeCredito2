# -*- coding: utf-8 -*-
"""
Módulo: mod_processo_wiener.py
Descrição: Implementação do Processo de Wiener (Movimento Browniano Padrão).
           Base para todas as SDEs em finanças e modelagem de crédito.
           
           Propriedades do Processo de Wiener W(t):
           1. W(0) = 0
           2. Incrementos independentes
           3. W(t) - W(s) ~ N(0, t-s) para t > s
           4. Trajetórias contínuas (a.s.)
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# PROCESSO DE WIENER
# =============================================================================
class ProcessoWiener:
    """
    Implementa o Processo de Wiener padrão W(t).
    
    O processo de Wiener é a base de toda modelagem estocástica em finanças.
    Também conhecido como Movimento Browniano Padrão.
    """
    
    def __init__(self, semente: int = 42):
        """
        Args:
            semente: Semente para reprodutibilidade
        """
        self.semente = semente
        np.random.seed(semente)
        self.trajetorias: np.ndarray = np.array([])
        self.tempos: np.ndarray = np.array([])
    
    def simular(self, T: float, n_passos: int, n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula trajetórias do processo de Wiener.
        
        Args:
            T: Tempo final
            n_passos: Número de passos de tempo
            n_trajetorias: Número de trajetórias a simular
            
        Returns:
            Tuple[tempos, trajetorias]
            
        Método: W(t_{i+1}) = W(t_i) + √(dt) × Z
        Onde Z ~ N(0,1)
        """
        dt = T / n_passos
        self.tempos = np.linspace(0, T, n_passos + 1)
        
        # Incrementos: dW ~ N(0, dt)
        dW = np.sqrt(dt) * np.random.randn(n_trajetorias, n_passos)
        
        # W(0) = 0, acumular incrementos
        W = np.zeros((n_trajetorias, n_passos + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)
        
        self.trajetorias = W
        logger.info(f"Wiener: {n_trajetorias} trajetórias, {n_passos} passos, T={T}")
        
        return self.tempos, W
    
    def simular_incrementos(self, dt: float, n: int) -> np.ndarray:
        """
        Retorna apenas os incrementos dW.
        
        dW ~ N(0, dt) independentes
        """
        return np.sqrt(dt) * np.random.randn(n)
    
    def variacao_quadratica(self) -> np.ndarray:
        """
        Calcula a variação quadrática [W,W](t).
        
        Propriedade fundamental: [W,W](T) = T
        Ou seja, Σ(dW)² → T quando dt → 0
        """
        if len(self.trajetorias) == 0:
            return np.array([])
        
        dt = self.tempos[1] - self.tempos[0]
        dW = np.diff(self.trajetorias, axis=1)
        
        # [W,W](t) = Σ (dW)²
        var_quad = np.cumsum(dW**2, axis=1)
        
        return var_quad
    
    def verificar_propriedades(self) -> dict:
        """Verifica propriedades estatísticas das trajetórias."""
        if len(self.trajetorias) == 0:
            return {}
        
        T = self.tempos[-1]
        W_T = self.trajetorias[:, -1]  # Valores em t=T
        
        return {
            'n_trajetorias': self.trajetorias.shape[0],
            'T': T,
            'media_W_T': np.mean(W_T),         # Deve ser ≈ 0
            'variancia_W_T': np.var(W_T),       # Deve ser ≈ T
            'esperado_var_T': T,
            'erro_variancia': abs(np.var(W_T) - T) / T * 100
        }

# =============================================================================
# PONTE BROWNIANA
# =============================================================================
class PonteBrowniana:
    """
    Processo de Wiener condicionado: W(T) = valor_final.
    
    Útil para simulação de trajetórias que devem terminar em um valor específico.
    """
    
    def __init__(self, semente: int = 42):
        self.semente = semente
        np.random.seed(semente)
    
    def simular(self, T: float, n_passos: int, valor_final: float = 0,
               n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula ponte Browniana.
        
        B(t) = W(t) - (t/T) × W(T) + (t/T) × valor_final
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        # Simular Wiener padrão primeiro
        dW = np.sqrt(dt) * np.random.randn(n_trajetorias, n_passos)
        W = np.zeros((n_trajetorias, n_passos + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)
        
        # Transformar em ponte
        W_T = W[:, -1:]  # W(T)
        t_ratio = tempos / T  # t/T
        
        B = W - np.outer(W_T.flatten(), t_ratio) + valor_final * t_ratio
        
        return tempos, B

# =============================================================================
# WIENER MULTIDIMENSIONAL CORRELACIONADO
# =============================================================================
class WienerMultidimensional:
    """
    Processo de Wiener multidimensional com estrutura de correlação.
    
    Fundamental para modelos com múltiplos fatores de risco correlacionados.
    """
    
    def __init__(self, matriz_correlacao: np.ndarray, semente: int = 42):
        """
        Args:
            matriz_correlacao: Matriz de correlação d×d
        """
        self.correlacao = matriz_correlacao
        self.d = matriz_correlacao.shape[0]
        self.semente = semente
        np.random.seed(semente)
        
        # Decomposição de Cholesky para gerar correlacionados
        self.cholesky = np.linalg.cholesky(matriz_correlacao)
    
    def simular(self, T: float, n_passos: int, n_trajetorias: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simula Wiener multidimensional correlacionado.
        
        dW = L × dZ, onde L é fator de Cholesky e Z são independentes
        """
        dt = T / n_passos
        tempos = np.linspace(0, T, n_passos + 1)
        
        # W tem shape (n_trajetorias, d, n_passos+1)
        W = np.zeros((n_trajetorias, self.d, n_passos + 1))
        
        for i in range(n_passos):
            # Z independentes
            Z = np.random.randn(n_trajetorias, self.d) * np.sqrt(dt)
            # dW correlacionado
            dW = Z @ self.cholesky.T
            W[:, :, i+1] = W[:, :, i] + dW
        
        return tempos, W

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de processo de Wiener."""
    
    # Wiener padrão
    wiener = ProcessoWiener(semente=42)
    tempos, trajetorias = wiener.simular(T=1.0, n_passos=252, n_trajetorias=1000)
    
    print("="*60)
    print("PROCESSO DE WIENER")
    print("="*60)
    props = wiener.verificar_propriedades()
    print(f"N trajetórias: {props['n_trajetorias']}")
    print(f"T = {props['T']}")
    print(f"E[W(T)] = {props['media_W_T']:.4f} (esperado: 0)")
    print(f"Var[W(T)] = {props['variancia_W_T']:.4f} (esperado: {props['esperado_var_T']})")
    print(f"Erro variância: {props['erro_variancia']:.2f}%")
    
    # Wiener multidimensional
    print("\n--- WIENER CORRELACIONADO ---")
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    wiener_multi = WienerMultidimensional(corr, semente=42)
    t, W_multi = wiener_multi.simular(T=1.0, n_passos=252, n_trajetorias=1000)
    
    # Verificar correlação empírica
    W1_T = W_multi[:, 0, -1]
    W2_T = W_multi[:, 1, -1]
    corr_emp = np.corrcoef(W1_T, W2_T)[0, 1]
    print(f"Correlação teórica: 0.50")
    print(f"Correlação empírica: {corr_emp:.4f}")

if __name__ == "__main__":
    main()

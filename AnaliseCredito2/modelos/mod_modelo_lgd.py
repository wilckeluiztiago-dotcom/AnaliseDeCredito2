# -*- coding: utf-8 -*-
"""
Módulo: mod_modelo_lgd.py
Descrição: Modelo de Loss Given Default (LGD) usando regressão Beta inflacionada.
           LGD = 1 - Taxa de Recuperação, limitada em [0, 1].
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import statsmodels.api as sm
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO LGD BETA INFLACIONADA
# =============================================================================
class ModeloLGD:
    """
    Modelo de Loss Given Default via regressão Beta Inflacionada (ZOIB).
    
    LGD pode assumir:
    - 0 (recuperação total) com probabilidade P₀
    - 1 (perda total) com probabilidade P₁
    - Valor em (0,1) via distribuição Beta
    
    E[LGD] = P₁ + (1 - P₀ - P₁) × μ_Beta
    """
    
    def __init__(self, epsilon: float = 1e-4, semente: int = 42):
        self.epsilon = epsilon
        self.semente = semente
        np.random.seed(semente)
        
        self.modelo_zero: Optional[LogisticRegression] = None
        self.modelo_um: Optional[LogisticRegression] = None
        self.modelo_beta = None
        self.features: list = []
        self.metricas: Dict = {}
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Treina os três componentes do modelo ZOIB.
        """
        logger.info("Treinando modelo LGD (Beta Inflacionada)...")
        self.features = list(X.columns)
        
        # 1. Modelo para LGD = 0
        y_zero = (y <= self.epsilon).astype(int)
        if y_zero.sum() > 10:
            self.modelo_zero = LogisticRegression(max_iter=500, random_state=self.semente)
            self.modelo_zero.fit(X, y_zero)
            logger.info(f"Modelo P(LGD=0): {y_zero.sum()} casos")
        
        # 2. Modelo para LGD = 1
        y_um = (y >= 1 - self.epsilon).astype(int)
        if y_um.sum() > 10:
            self.modelo_um = LogisticRegression(max_iter=500, random_state=self.semente)
            self.modelo_um.fit(X, y_um)
            logger.info(f"Modelo P(LGD=1): {y_um.sum()} casos")
        
        # 3. Modelo Beta para (0, 1)
        mask_cont = (y > self.epsilon) & (y < 1 - self.epsilon)
        if mask_cont.sum() > 10:
            X_beta = X[mask_cont]
            y_beta = y[mask_cont]
            
            # Transformar para (epsilon, 1-epsilon)
            y_beta_adj = y_beta.clip(self.epsilon, 1 - self.epsilon)
            
            try:
                from statsmodels.othermod.betareg import BetaModel
                X_with_const = sm.add_constant(X_beta)
                self.modelo_beta = BetaModel(y_beta_adj, X_with_const)
                self.modelo_beta_result = self.modelo_beta.fit(disp=0)
                logger.info(f"Modelo Beta: {len(y_beta)} casos contínuos")
            except Exception as e:
                logger.warning(f"Erro ao ajustar Beta: {e}. Usando regressão linear.")
                self.modelo_beta = None
        
        self.fitted = True
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Prediz E[LGD]."""
        n = len(X)
        
        # Probabilidades dos componentes
        p0 = np.zeros(n)
        p1 = np.zeros(n)
        
        if self.modelo_zero:
            p0 = self.modelo_zero.predict_proba(X)[:, 1]
        
        if self.modelo_um:
            p1 = self.modelo_um.predict_proba(X)[:, 1]
        
        # Parte Beta
        if self.modelo_beta and hasattr(self, 'modelo_beta_result'):
            X_with_const = sm.add_constant(X)
            mu_beta = self.modelo_beta_result.predict(X_with_const)
        else:
            mu_beta = np.full(n, 0.45)  # Fallback à média
        
        # E[LGD] = P1 × 1 + P0 × 0 + (1 - P0 - P1) × μ_Beta
        lgd_pred = p1 * 1.0 + (1 - p0 - p1) * mu_beta
        
        return np.clip(lgd_pred, 0, 1)
    
    def avaliar(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Avalia o modelo."""
        y_pred = self.predict(X)
        
        return {
            'mse': mean_squared_error(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred)
        }

# =============================================================================
# MODELO LGD SIMPLIFICADO (OLS)
# =============================================================================
class ModeloLGDSimples:
    """LGD via regressão linear simples truncada."""
    
    def __init__(self):
        self.modelo = None
        self.features = []
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        X_with_const = sm.add_constant(X)
        self.modelo = sm.OLS(y, X_with_const).fit()
        self.features = list(X.columns)
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_with_const = sm.add_constant(X)
        pred = self.modelo.predict(X_with_const)
        return np.clip(pred, 0, 1)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo LGD."""
    np.random.seed(42)
    n = 2000
    
    # Dados com LGD bimodal
    X = pd.DataFrame({
        'garantia_woe': np.random.randn(n) * 0.5,
        'setor_woe': np.random.randn(n) * 0.3
    })
    
    # LGD bimodal
    u = np.random.random(n)
    lgd = np.zeros(n)
    lgd[u < 0.15] = 0  # 15% recuperação total
    lgd[(u >= 0.15) & (u < 0.20)] = 1  # 5% perda total
    mask = u >= 0.20
    lgd[mask] = np.random.beta(3, 3, mask.sum())  # 80% em (0,1)
    
    y = pd.Series(lgd)
    print(f"LGD média: {y.mean():.4f}")
    print(f"P(LGD=0): {(y<=0.01).mean():.2%}")
    print(f"P(LGD=1): {(y>=0.99).mean():.2%}")
    
    # Treinar
    modelo = ModeloLGD()
    modelo.fit(X, y)
    
    metricas = modelo.avaliar(X, y)
    print("\n--- MÉTRICAS LGD ---")
    for k, v in metricas.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()

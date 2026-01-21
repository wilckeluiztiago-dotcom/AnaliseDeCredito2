# -*- coding: utf-8 -*-
"""
Módulo: mod_modelo_ead.py
Descrição: Modelo de Exposure at Default (EAD) via GLM Gamma.
           Para modelar Credit Conversion Factor (CCF).
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
from typing import Dict
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO EAD GLM GAMMA
# =============================================================================
class ModeloEAD:
    """
    Modelo de Exposure at Default via GLM com família Gamma.
    
    A distribuição Gamma é adequada para variáveis:
    - Estritamente positivas
    - Com assimetria à direita
    
    Link function: log (default)
    E[Y] = exp(Xβ)
    """
    
    def __init__(self, link: str = 'log'):
        self.link = link
        self.modelo = None
        self.resultado = None
        self.features = []
        self.metricas: Dict = {}
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Ajusta o GLM Gamma."""
        logger.info("Treinando modelo EAD (GLM Gamma)...")
        self.features = list(X.columns)
        
        # Filtrar y > 0 (Gamma requer)
        mask = y > 0
        X_fit = X[mask]
        y_fit = y[mask]
        
        X_with_const = sm.add_constant(X_fit)
        
        if self.link == 'log':
            link_func = sm.families.links.Log()
        else:
            link_func = sm.families.links.Identity()
        
        self.modelo = sm.GLM(
            y_fit, X_with_const,
            family=sm.families.Gamma(link=link_func)
        )
        self.resultado = self.modelo.fit()
        
        logger.info(f"EAD modelo ajustado. Deviance: {self.resultado.deviance:.2f}")
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Prediz EAD."""
        X_with_const = sm.add_constant(X)
        return self.resultado.predict(X_with_const)
    
    def avaliar(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Avalia o modelo."""
        y_pred = self.predict(X)
        
        mask = y > 0
        return {
            'mse': mean_squared_error(y[mask], y_pred[mask]),
            'rmse': np.sqrt(mean_squared_error(y[mask], y_pred[mask])),
            'r2': r2_score(y[mask], y_pred[mask]),
            'deviance': self.resultado.deviance
        }
    
    def resumo(self) -> str:
        """Retorna sumário do modelo."""
        return self.resultado.summary().as_text()

# =============================================================================
# CCF (CREDIT CONVERSION FACTOR)
# =============================================================================
class ModeloCCF:
    """
    Modelo de Credit Conversion Factor.
    CCF = (EAD - Saldo Atual) / (Limite - Saldo Atual)
    
    Para produtos revolver (cheque especial, cartão).
    """
    
    def __init__(self):
        self.modelo = None
    
    def calcular_ccf_observado(self, ead: np.ndarray, 
                               saldo_atual: np.ndarray,
                               limite: np.ndarray) -> np.ndarray:
        """Calcula CCF a partir de dados observados."""
        denominador = limite - saldo_atual
        ccf = np.where(denominador > 0, 
                      (ead - saldo_atual) / denominador, 
                      1.0)
        return np.clip(ccf, 0, 1)
    
    def fit(self, X: pd.DataFrame, ccf: pd.Series):
        """Treina modelo de CCF via regressão Beta."""
        # CCF em (0,1) - usar regressão Beta ou Logit
        X_with_const = sm.add_constant(X)
        ccf_adj = ccf.clip(0.001, 0.999)
        
        # Logit transform
        logit_ccf = np.log(ccf_adj / (1 - ccf_adj))
        self.modelo = sm.OLS(logit_ccf, X_with_const).fit()
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Prediz CCF."""
        X_with_const = sm.add_constant(X)
        logit_pred = self.modelo.predict(X_with_const)
        ccf_pred = 1 / (1 + np.exp(-logit_pred))
        return ccf_pred

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo EAD."""
    np.random.seed(42)
    n = 1000
    
    X = pd.DataFrame({
        'valor_original': np.random.lognormal(10, 1, n),
        'prazo_meses': np.random.gamma(2, 12, n),
        'taxa_woe': np.random.randn(n) * 0.3
    })
    
    # EAD correlacionado
    log_ead = 8 + 0.5*np.log(X['valor_original']) + 0.1*X['taxa_woe'] + np.random.normal(0, 0.5, n)
    y = pd.Series(np.exp(log_ead))
    
    print(f"EAD média: {y.mean():,.0f}")
    
    modelo = ModeloEAD()
    modelo.fit(X, y)
    
    metricas = modelo.avaliar(X, y)
    print("\n--- MÉTRICAS EAD ---")
    for k, v in metricas.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()

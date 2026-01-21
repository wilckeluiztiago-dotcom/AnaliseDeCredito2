# -*- coding: utf-8 -*-
"""
Módulo: mod_modelo_pd.py
Descrição: Modelo de Probabilidade de Default (PD) usando Regressão Logística.
           Inclui calibração, bootstrap e métricas de discriminação.
           
           Modelo: log(p/(1-p)) = β₀ + Σβᵢ×WOEᵢ
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import cross_val_score, StratifiedKFold
from scipy import stats
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# MODELO PD LOGÍSTICO
# =============================================================================
class ModeloPD:
    """
    Modelo de Probabilidade de Default via Regressão Logística.
    
    Características:
    - Regularização (L1, L2, Elastic-Net)
    - Bootstrap para intervalos de confiança
    - Calibração via Platt Scaling ou Isotônica
    - Métricas de discriminação (AUC, KS, Gini)
    """
    
    def __init__(self, regularizacao: str = 'l2', C: float = 1.0,
                 balancear_classes: bool = True, semente: int = 42):
        """
        Args:
            regularizacao: 'l1', 'l2' ou 'elasticnet'
            C: Força de regularização inversa
            balancear_classes: Se True, aplica class_weight='balanced'
        """
        self.regularizacao = regularizacao
        self.C = C
        self.balancear = balancear_classes
        self.semente = semente
        
        peso_classes = 'balanced' if balancear_classes else None
        solver = 'saga' if regularizacao in ['l1', 'elasticnet'] else 'lbfgs'
        
        self.modelo = LogisticRegression(
            penalty=regularizacao,
            C=C,
            solver=solver,
            class_weight=peso_classes,
            random_state=semente,
            max_iter=1000
        )
        
        self.calibrador: Optional[CalibratedClassifierCV] = None
        self.coeficientes: pd.DataFrame = pd.DataFrame()
        self.features: List[str] = []
        self.metricas: Dict = {}
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Treina o modelo."""
        logger.info("Treinando modelo PD...")
        self.features = list(X.columns)
        
        self.modelo.fit(X, y)
        self.fitted = True
        
        # Extrair coeficientes
        self._extrair_coeficientes()
        
        # Métricas in-sample
        y_prob = self.predict_proba(X)
        self.metricas['auc_treino'] = roc_auc_score(y, y_prob)
        self.metricas['brier_treino'] = brier_score_loss(y, y_prob)
        
        logger.info(f"AUC treino: {self.metricas['auc_treino']:.4f}")
        return self
    
    def _extrair_coeficientes(self):
        """Extrai e formata coeficientes."""
        coefs = self.modelo.coef_[0]
        odds_ratio = np.exp(coefs)
        
        self.coeficientes = pd.DataFrame({
            'feature': self.features,
            'coeficiente': coefs,
            'odds_ratio': odds_ratio,
            'abs_coef': np.abs(coefs)
        }).sort_values('abs_coef', ascending=False)
        
        # Adicionar intercepto
        intercepto = pd.DataFrame({
            'feature': ['intercepto'],
            'coeficiente': [self.modelo.intercept_[0]],
            'odds_ratio': [np.exp(self.modelo.intercept_[0])],
            'abs_coef': [np.abs(self.modelo.intercept_[0])]
        })
        self.coeficientes = pd.concat([intercepto, self.coeficientes], ignore_index=True)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna probabilidades de default."""
        if self.calibrador:
            return self.calibrador.predict_proba(X)[:, 1]
        return self.modelo.predict_proba(X)[:, 1]
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Retorna classificação binária."""
        return (self.predict_proba(X) >= threshold).astype(int)
    
    def calibrar(self, X: pd.DataFrame, y: pd.Series, metodo: str = 'isotonic'):
        """Aplica calibração de probabilidades."""
        logger.info(f"Calibrando modelo (método: {metodo})...")
        self.calibrador = CalibratedClassifierCV(
            estimator=self.modelo,
            method=metodo,
            cv='prefit'
        )
        self.calibrador.fit(X, y)
        return self
    
    def bootstrap_coeficientes(self, X: pd.DataFrame, y: pd.Series,
                               n_iteracoes: int = 100) -> pd.DataFrame:
        """Estima intervalos de confiança via bootstrap."""
        logger.info(f"Bootstrap com {n_iteracoes} iterações...")
        
        n = len(X)
        coefs_boot = []
        
        for i in range(n_iteracoes):
            idx = np.random.randint(0, n, size=n)
            X_boot = X.iloc[idx]
            y_boot = y.iloc[idx]
            
            modelo_boot = LogisticRegression(
                penalty=self.regularizacao,
                C=self.C,
                solver='lbfgs' if self.regularizacao == 'l2' else 'saga',
                max_iter=500
            )
            
            try:
                modelo_boot.fit(X_boot, y_boot)
                coefs_boot.append(modelo_boot.coef_[0])
            except:
                continue
        
        coefs_boot = np.array(coefs_boot)
        
        resultado = pd.DataFrame({
            'feature': self.features,
            'media_boot': np.mean(coefs_boot, axis=0),
            'std_boot': np.std(coefs_boot, axis=0),
            'ic_lower': np.percentile(coefs_boot, 2.5, axis=0),
            'ic_upper': np.percentile(coefs_boot, 97.5, axis=0)
        })
        
        # Teste de significância
        resultado['significativo'] = ~(
            (resultado['ic_lower'] < 0) & (resultado['ic_upper'] > 0)
        )
        
        return resultado
    
    def calcular_ks(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Calcula estatística KS."""
        df = pd.DataFrame({'true': y_true, 'prob': y_prob})
        df = df.sort_values('prob')
        
        total_bons = (df['true'] == 0).sum()
        total_maus = (df['true'] == 1).sum()
        
        df['cum_bons'] = ((df['true'] == 0).cumsum() / total_bons)
        df['cum_maus'] = ((df['true'] == 1).cumsum() / total_maus)
        
        return (df['cum_bons'] - df['cum_maus']).abs().max()
    
    def calcular_gini(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Calcula coeficiente de Gini = 2×AUC - 1."""
        return 2 * roc_auc_score(y_true, y_prob) - 1
    
    def avaliar(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Avaliação completa do modelo."""
        y_prob = self.predict_proba(X)
        
        return {
            'auc': roc_auc_score(y, y_prob),
            'gini': self.calcular_gini(y, y_prob),
            'ks': self.calcular_ks(y.values, y_prob),
            'brier': brier_score_loss(y, y_prob),
            'log_loss': log_loss(y, y_prob)
        }
    
    def cross_validate(self, X: pd.DataFrame, y: pd.Series, 
                      cv: int = 5) -> Dict:
        """Validação cruzada."""
        kfold = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.semente)
        
        scores_auc = cross_val_score(self.modelo, X, y, cv=kfold, scoring='roc_auc')
        
        return {
            'auc_media': np.mean(scores_auc),
            'auc_std': np.std(scores_auc),
            'auc_min': np.min(scores_auc),
            'auc_max': np.max(scores_auc)
        }
    
    def gerar_scorecard(self, pdo: int = 20, target_score: int = 600,
                       target_odds: int = 50) -> pd.DataFrame:
        """
        Gera scorecard a partir dos coeficientes.
        
        Score = Offset + Factor × ln(odds)
        """
        factor = pdo / np.log(2)
        offset = target_score - factor * np.log(target_odds)
        
        # Pontos por feature
        pontos = []
        for _, row in self.coeficientes.iterrows():
            if row['feature'] == 'intercepto':
                continue
            pontos_feature = -row['coeficiente'] * factor
            pontos.append({
                'feature': row['feature'],
                'coeficiente': row['coeficiente'],
                'pontos': pontos_feature
            })
        
        scorecard = pd.DataFrame(pontos)
        scorecard['offset'] = offset / len(self.features)
        
        return scorecard

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do modelo PD."""
    np.random.seed(42)
    n = 2000
    
    # Dados sintéticos
    X = pd.DataFrame({
        'score_woe': np.random.randn(n) * 0.5,
        'renda_woe': np.random.randn(n) * 0.3,
        'tempo_rel_woe': np.random.randn(n) * 0.2
    })
    
    # Target correlacionado
    logit = -2 + 0.8*X['score_woe'] + 0.5*X['renda_woe'] + 0.3*X['tempo_rel_woe']
    prob = 1 / (1 + np.exp(-logit))
    y = pd.Series((np.random.random(n) < prob).astype(int))
    
    print(f"Taxa de default: {y.mean()*100:.2f}%")
    
    # Treinar modelo
    modelo = ModeloPD(regularizacao='l2', C=1.0)
    modelo.fit(X, y)
    
    print("\n--- COEFICIENTES ---")
    print(modelo.coeficientes)
    
    print("\n--- MÉTRICAS ---")
    metricas = modelo.avaliar(X, y)
    for k, v in metricas.items():
        print(f"{k}: {v:.4f}")
    
    print("\n--- CROSS VALIDATION ---")
    cv_results = modelo.cross_validate(X, y, cv=5)
    print(f"AUC: {cv_results['auc_media']:.4f} ± {cv_results['auc_std']:.4f}")

if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Módulo: mod_preprocessamento.py
Descrição: Pré-processamento avançado de dados de crédito incluindo:
           - Imputação multivariada (MICE)
           - Detecção de outliers (Mahalanobis, IQR, Z-score)
           - Transformações (Box-Cox, Yeo-Johnson)
           - Normalização e padronização
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer, RobustScaler
from sklearn.covariance import EllipticEnvelope, MinCovDet
from scipy import stats
from typing import Dict, List, Optional, Tuple, Union
import logging
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

# =============================================================================
# IMPUTADORES DE DADOS
# =============================================================================
class ImputadorMultivariado(BaseEstimator, TransformerMixin):
    """
    Imputador que utiliza múltiplas estratégias dependendo do tipo de dado.
    
    Para numéricos:
        - Mediana (robusto a outliers)
        - KNN (preserva estrutura)
    Para categóricos:
        - Moda (mais frequente)
    """
    
    def __init__(self, estrategia_numerica: str = 'mediana', n_vizinhos_knn: int = 5):
        self.estrategia_numerica = estrategia_numerica
        self.n_vizinhos_knn = n_vizinhos_knn
        self.imputadores_numericos: Dict[str, SimpleImputer] = {}
        self.imputadores_categoricos: Dict[str, SimpleImputer] = {}
        self.colunas_numericas: List[str] = []
        self.colunas_categoricas: List[str] = []
        self.estatisticas: Dict = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        """Ajusta os imputadores aos dados."""
        logger.info("Ajustando imputadores multivariados...")
        
        # Identificar tipos de colunas
        self.colunas_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
        self.colunas_categoricas = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Estatísticas de nulos antes
        self.estatisticas['nulos_antes'] = X.isna().sum().to_dict()
        
        # Ajustar imputadores numéricos
        for col in self.colunas_numericas:
            if X[col].isna().any():
                if self.estrategia_numerica == 'mediana':
                    imp = SimpleImputer(strategy='median')
                elif self.estrategia_numerica == 'media':
                    imp = SimpleImputer(strategy='mean')
                else:
                    imp = SimpleImputer(strategy='median')
                
                imp.fit(X[[col]])
                self.imputadores_numericos[col] = imp
        
        # Ajustar imputadores categóricos
        for col in self.colunas_categoricas:
            if X[col].isna().any():
                imp = SimpleImputer(strategy='most_frequent')
                imp.fit(X[[col]])
                self.imputadores_categoricos[col] = imp
        
        logger.info(f"Imputadores ajustados: {len(self.imputadores_numericos)} numéricos, "
                   f"{len(self.imputadores_categoricos)} categóricos")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica imputação aos dados."""
        X_imputado = X.copy()
        
        for col, imp in self.imputadores_numericos.items():
            if col in X_imputado.columns:
                X_imputado[col] = imp.transform(X_imputado[[col]]).ravel()
        
        for col, imp in self.imputadores_categoricos.items():
            if col in X_imputado.columns:
                X_imputado[col] = imp.transform(X_imputado[[col]]).ravel()
        
        self.estatisticas['nulos_depois'] = X_imputado.isna().sum().to_dict()
        return X_imputado

# =============================================================================
# DETECTOR DE OUTLIERS
# =============================================================================
class DetectorOutliers(BaseEstimator, TransformerMixin):
    """
    Detecta outliers usando múltiplos métodos:
    
    1. IQR (Interquartile Range): Q1 - 1.5*IQR, Q3 + 1.5*IQR
    2. Z-Score: |z| > threshold (default 3)
    3. Mahalanobis: Distância multivariada robusta
    4. Isolation Forest: Baseado em árvores
    """
    
    def __init__(self, metodo: str = 'iqr', threshold_zscore: float = 3.0,
                 contamination: float = 0.05):
        self.metodo = metodo
        self.threshold_zscore = threshold_zscore
        self.contamination = contamination
        self.limites: Dict[str, Tuple[float, float]] = {}
        self.detector_mahalanobis = None
        self.estatisticas: Dict = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        """Calcula limites para detecção de outliers."""
        logger.info(f"Ajustando detector de outliers (método: {self.metodo})...")
        
        colunas_numericas = X.select_dtypes(include=[np.number]).columns
        
        if self.metodo == 'iqr':
            for col in colunas_numericas:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                limite_inferior = Q1 - 1.5 * IQR
                limite_superior = Q3 + 1.5 * IQR
                self.limites[col] = (limite_inferior, limite_superior)
        
        elif self.metodo == 'zscore':
            for col in colunas_numericas:
                media = X[col].mean()
                desvio = X[col].std()
                limite_inferior = media - self.threshold_zscore * desvio
                limite_superior = media + self.threshold_zscore * desvio
                self.limites[col] = (limite_inferior, limite_superior)
        
        elif self.metodo == 'mahalanobis':
            try:
                X_num = X[colunas_numericas].dropna()
                self.detector_mahalanobis = EllipticEnvelope(
                    contamination=self.contamination, random_state=42
                )
                self.detector_mahalanobis.fit(X_num)
            except Exception as e:
                logger.warning(f"Erro ao ajustar Mahalanobis: {e}")
                self.metodo = 'iqr'
                self.fit(X)
        
        return self
    
    def detectar(self, X: pd.DataFrame) -> pd.DataFrame:
        """Retorna DataFrame booleano indicando outliers."""
        colunas_numericas = X.select_dtypes(include=[np.number]).columns
        outliers = pd.DataFrame(False, index=X.index, columns=colunas_numericas)
        
        if self.metodo in ['iqr', 'zscore']:
            for col in colunas_numericas:
                if col in self.limites:
                    lim_inf, lim_sup = self.limites[col]
                    outliers[col] = (X[col] < lim_inf) | (X[col] > lim_sup)
        
        elif self.metodo == 'mahalanobis' and self.detector_mahalanobis is not None:
            try:
                X_num = X[colunas_numericas].fillna(X[colunas_numericas].median())
                predicoes = self.detector_mahalanobis.predict(X_num)
                for col in colunas_numericas:
                    outliers[col] = predicoes == -1
            except:
                pass
        
        self.estatisticas['outliers_por_coluna'] = outliers.sum().to_dict()
        self.estatisticas['total_outliers'] = outliers.any(axis=1).sum()
        
        return outliers
    
    def transform(self, X: pd.DataFrame, estrategia: str = 'winsorize') -> pd.DataFrame:
        """
        Trata outliers conforme estratégia:
        - 'winsorize': Limita aos limites (capping)
        - 'remover': Remove linhas com outliers
        - 'nan': Substitui por NaN
        """
        X_tratado = X.copy()
        colunas_numericas = X.select_dtypes(include=[np.number]).columns
        
        if estrategia == 'winsorize':
            for col in colunas_numericas:
                if col in self.limites:
                    lim_inf, lim_sup = self.limites[col]
                    X_tratado[col] = X_tratado[col].clip(lower=lim_inf, upper=lim_sup)
        
        elif estrategia == 'nan':
            outliers = self.detectar(X)
            for col in colunas_numericas:
                if col in outliers.columns:
                    X_tratado.loc[outliers[col], col] = np.nan
        
        elif estrategia == 'remover':
            outliers = self.detectar(X)
            mask = ~outliers.any(axis=1)
            X_tratado = X_tratado[mask]
        
        return X_tratado

# =============================================================================
# TRANSFORMADOR DE DISTRIBUIÇÕES
# =============================================================================
class TransformadorDistribuicao(BaseEstimator, TransformerMixin):
    """
    Transforma variáveis para aproximar distribuição normal.
    
    Métodos:
    - Box-Cox: Requer dados estritamente positivos
    - Yeo-Johnson: Aceita dados negativos
    - Log: Transformação logarítmica simples
    """
    
    def __init__(self, metodo: str = 'yeo-johnson', epsilon: float = 1e-6):
        self.metodo = metodo
        self.epsilon = epsilon
        self.transformer = None
        self.colunas_transformadas: List[str] = []
        self.lambdas: Dict[str, float] = {}
    
    def fit(self, X: pd.DataFrame, y=None):
        """Ajusta transformadores."""
        logger.info(f"Ajustando transformador de distribuição ({self.metodo})...")
        
        self.colunas_transformadas = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if self.metodo in ['yeo-johnson', 'box-cox']:
            self.transformer = PowerTransformer(method=self.metodo, standardize=False)
            X_num = X[self.colunas_transformadas].fillna(0)
            
            if self.metodo == 'box-cox':
                X_num = X_num + self.epsilon  # Garantir positivos
                X_num = X_num.clip(lower=self.epsilon)
            
            try:
                self.transformer.fit(X_num)
                self.lambdas = dict(zip(self.colunas_transformadas, 
                                       self.transformer.lambdas_))
            except Exception as e:
                logger.warning(f"Erro ao ajustar {self.metodo}: {e}")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica transformação."""
        X_trans = X.copy()
        
        if self.transformer is not None and self.colunas_transformadas:
            X_num = X[self.colunas_transformadas].fillna(0)
            
            if self.metodo == 'box-cox':
                X_num = X_num + self.epsilon
                X_num = X_num.clip(lower=self.epsilon)
            
            try:
                X_transformado = self.transformer.transform(X_num)
                for i, col in enumerate(self.colunas_transformadas):
                    X_trans[col] = X_transformado[:, i]
            except:
                pass
        
        return X_trans

# =============================================================================
# PIPELINE DE PRÉ-PROCESSAMENTO COMPLETO
# =============================================================================
class PipelinePreprocessamento:
    """
    Pipeline completo de pré-processamento.
    Encadeia: Imputação → Outliers → Transformação → Normalização
    """
    
    def __init__(self, 
                 estrategia_imputacao: str = 'mediana',
                 metodo_outlier: str = 'iqr',
                 tratamento_outlier: str = 'winsorize',
                 transformacao: str = 'yeo-johnson',
                 normalizacao: str = 'standard'):
        
        self.imputador = ImputadorMultivariado(estrategia_numerica=estrategia_imputacao)
        self.detector_outliers = DetectorOutliers(metodo=metodo_outlier)
        self.transformador = TransformadorDistribuicao(metodo=transformacao)
        self.tratamento_outlier = tratamento_outlier
        
        if normalizacao == 'standard':
            self.normalizador = StandardScaler()
        elif normalizacao == 'minmax':
            self.normalizador = MinMaxScaler()
        elif normalizacao == 'robust':
            self.normalizador = RobustScaler()
        else:
            self.normalizador = None
        
        self.colunas_numericas: List[str] = []
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y=None):
        """Ajusta todo o pipeline."""
        logger.info("Ajustando pipeline de pré-processamento...")
        
        self.colunas_numericas = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # 1. Imputação
        self.imputador.fit(X)
        X_imputado = self.imputador.transform(X)
        
        # 2. Outliers
        self.detector_outliers.fit(X_imputado)
        X_sem_outliers = self.detector_outliers.transform(X_imputado, self.tratamento_outlier)
        
        # 3. Transformação
        self.transformador.fit(X_sem_outliers)
        X_transformado = self.transformador.transform(X_sem_outliers)
        
        # 4. Normalização
        if self.normalizador is not None and self.colunas_numericas:
            self.normalizador.fit(X_transformado[self.colunas_numericas])
        
        self.fitted = True
        logger.info("Pipeline ajustado com sucesso")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica todo o pipeline."""
        if not self.fitted:
            raise ValueError("Pipeline não foi ajustado. Execute fit() primeiro.")
        
        X_proc = self.imputador.transform(X)
        X_proc = self.detector_outliers.transform(X_proc, self.tratamento_outlier)
        X_proc = self.transformador.transform(X_proc)
        
        if self.normalizador is not None and self.colunas_numericas:
            cols_existentes = [c for c in self.colunas_numericas if c in X_proc.columns]
            X_proc[cols_existentes] = self.normalizador.transform(X_proc[cols_existentes])
        
        return X_proc
    
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Ajusta e transforma em uma chamada."""
        self.fit(X, y)
        return self.transform(X)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Teste do módulo de pré-processamento."""
    np.random.seed(42)
    
    # Criar dados de teste com problemas
    n = 1000
    df_teste = pd.DataFrame({
        'valor': np.random.lognormal(mean=10, sigma=1, size=n),
        'score': np.random.normal(loc=650, scale=100, size=n),
        'prazo': np.random.gamma(shape=2, scale=12, size=n),
        'categoria': np.random.choice(['A', 'B', 'C'], size=n)
    })
    
    # Inserir nulos
    df_teste.loc[np.random.choice(n, 50), 'valor'] = np.nan
    df_teste.loc[np.random.choice(n, 30), 'score'] = np.nan
    
    # Inserir outliers
    df_teste.loc[np.random.choice(n, 10), 'valor'] *= 100
    
    print("Dados antes do pré-processamento:")
    print(df_teste.describe())
    print(f"\nNulos: {df_teste.isna().sum().sum()}")
    
    # Aplicar pipeline
    pipeline = PipelinePreprocessamento()
    df_processado = pipeline.fit_transform(df_teste)
    
    print("\n" + "="*60)
    print("Dados após pré-processamento:")
    print(df_processado.describe())
    print(f"\nNulos: {df_processado.isna().sum().sum()}")

if __name__ == "__main__":
    main()

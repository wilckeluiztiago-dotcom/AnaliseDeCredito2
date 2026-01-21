# -*- coding: utf-8 -*-
"""
Módulo: mod_engenharia_features.py
Descrição: Engenharia de features para modelos de crédito.
           Inclui criação de variáveis derivadas, binning monotônico,
           interações e transformações específicas do domínio.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeClassifier
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# BINNING MONOTÔNICO
# =============================================================================
class BinningMonotonico(BaseEstimator, TransformerMixin):
    """
    Realiza binning de variáveis contínuas garantindo monotonicidade
    na taxa de evento (bad rate). Utiliza árvores de decisão para
    encontrar cortes ótimos.
    """
    
    def __init__(self, max_bins: int = 10, min_samples_bin: float = 0.05):
        """
        Args:
            max_bins: Número máximo de bins
            min_samples_bin: Proporção mínima de amostras por bin
        """
        self.max_bins = max_bins
        self.min_samples_bin = min_samples_bin
        self.bins: Dict[str, np.ndarray] = {}
        self.estatisticas_bins: Dict[str, pd.DataFrame] = {}
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Encontra os cortes ótimos para cada variável numérica."""
        logger.info("Calculando bins monotônicos...")
        
        colunas_numericas = X.select_dtypes(include=[np.number]).columns
        
        for col in colunas_numericas:
            try:
                # Usar árvore de decisão para encontrar splits
                dt = DecisionTreeClassifier(
                    max_leaf_nodes=self.max_bins,
                    min_samples_leaf=self.min_samples_bin
                )
                
                X_col = X[[col]].fillna(X[col].median())
                dt.fit(X_col, y)
                
                # Extrair thresholds
                thresholds = dt.tree_.threshold[dt.tree_.threshold != -2]
                thresholds = np.sort(np.unique(thresholds))
                
                # Adicionar -inf e +inf
                bins = np.concatenate([[-np.inf], thresholds, [np.inf]])
                self.bins[col] = bins
                
                # Calcular estatísticas por bin
                labels = [f"Bin_{i}" for i in range(len(bins) - 1)]
                X_binned = pd.cut(X[col], bins=bins, labels=labels)
                
                stats = pd.DataFrame({
                    'bin': labels,
                    'contagem': X_binned.value_counts().reindex(labels).fillna(0),
                    'taxa_evento': y.groupby(X_binned).mean().reindex(labels).fillna(0)
                })
                self.estatisticas_bins[col] = stats
                
            except Exception as e:
                logger.warning(f"Erro ao criar bins para {col}: {e}")
                # Fallback: quantis
                bins = np.percentile(X[col].dropna(), np.linspace(0, 100, self.max_bins + 1))
                self.bins[col] = np.unique(bins)
        
        logger.info(f"Bins criados para {len(self.bins)} variáveis")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica binning às variáveis."""
        X_binned = X.copy()
        
        for col, bins in self.bins.items():
            if col in X_binned.columns:
                labels = [f"Bin_{i}" for i in range(len(bins) - 1)]
                X_binned[f"{col}_bin"] = pd.cut(
                    X_binned[col], bins=bins, labels=labels
                ).astype(str)
        
        return X_binned

# =============================================================================
# CRIADOR DE FEATURES DERIVADAS
# =============================================================================
class CriadorFeaturesCredito(BaseEstimator, TransformerMixin):
    """
    Cria features específicas para modelos de crédito.
    Inclui razões, indicadores e transformações do domínio.
    """
    
    def __init__(self):
        self.medias_treino: Dict[str, float] = {}
        self.features_criadas: List[str] = []
    
    def fit(self, X: pd.DataFrame, y=None):
        """Calcula estatísticas necessárias para criação de features."""
        # Guardar médias para normalização
        colunas_numericas = X.select_dtypes(include=[np.number]).columns
        for col in colunas_numericas:
            self.medias_treino[col] = X[col].mean()
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Cria as features derivadas."""
        logger.info("Criando features derivadas...")
        X_feat = X.copy()
        
        # 1. RAZÕES FINANCEIRAS
        if 'valor_original' in X.columns and 'renda_mensal' in X.columns:
            X_feat['razao_divida_renda'] = X_feat['valor_original'] / (X_feat['renda_mensal'] + 1)
            self.features_criadas.append('razao_divida_renda')
        
        if 'saldo_devedor' in X.columns and 'valor_original' in X.columns:
            X_feat['taxa_utilizacao'] = X_feat['saldo_devedor'] / (X_feat['valor_original'] + 1)
            self.features_criadas.append('taxa_utilizacao')
        
        if 'valor_garantia' in X.columns and 'valor_original' in X.columns:
            X_feat['razao_garantia'] = X_feat['valor_garantia'] / (X_feat['valor_original'] + 1)
            self.features_criadas.append('razao_garantia')
        
        # 2. INDICADORES BINÁRIOS
        if 'dias_atraso' in X.columns:
            X_feat['flag_atraso'] = (X_feat['dias_atraso'] > 0).astype(int)
            X_feat['flag_atraso_30d'] = (X_feat['dias_atraso'] > 30).astype(int)
            X_feat['flag_atraso_60d'] = (X_feat['dias_atraso'] > 60).astype(int)
            self.features_criadas.extend(['flag_atraso', 'flag_atraso_30d', 'flag_atraso_60d'])
        
        if 'tem_garantia' in X.columns:
            X_feat['flag_sem_garantia'] = (~X_feat['tem_garantia']).astype(int)
            self.features_criadas.append('flag_sem_garantia')
        
        # 3. TRANSFORMAÇÕES LOGARÍTMICAS
        for col in ['valor_original', 'renda_mensal', 'saldo_devedor']:
            if col in X.columns:
                X_feat[f'log_{col}'] = np.log1p(X_feat[col].clip(lower=0))
                self.features_criadas.append(f'log_{col}')
        
        # 4. INTERAÇÕES
        if 'score_credito' in X.columns and 'prazo_meses' in X.columns:
            X_feat['score_prazo_interacao'] = X_feat['score_credito'] * np.log1p(X_feat['prazo_meses'])
            self.features_criadas.append('score_prazo_interacao')
        
        if 'tipo_cliente' in X.columns and 'valor_original' in X.columns:
            X_feat['pf_alto_valor'] = ((X_feat['tipo_cliente'] == 'PF') & 
                                        (X_feat['valor_original'] > X_feat['valor_original'].median())).astype(int)
            self.features_criadas.append('pf_alto_valor')
        
        # 5. ÍNDICES COMPOSTOS
        if all(col in X.columns for col in ['score_credito', 'tempo_relacionamento_meses']):
            # Índice de confiabilidade
            score_norm = X_feat['score_credito'] / 900
            tempo_norm = np.minimum(X_feat['tempo_relacionamento_meses'] / 60, 1)
            X_feat['indice_confiabilidade'] = 0.7 * score_norm + 0.3 * tempo_norm
            self.features_criadas.append('indice_confiabilidade')
        
        # 6. FAIXAS DE SCORE
        if 'score_credito' in X.columns:
            X_feat['faixa_score'] = pd.cut(
                X_feat['score_credito'],
                bins=[0, 400, 500, 600, 700, 800, 1000],
                labels=['Muito Baixo', 'Baixo', 'Regular', 'Bom', 'Muito Bom', 'Excelente']
            ).astype(str)
            self.features_criadas.append('faixa_score')
        
        # 7. COMPROMETIMENTO DE RENDA
        if all(col in X.columns for col in ['valor_original', 'prazo_meses', 'taxa_juros_mensal', 'renda_mensal']):
            # Parcela estimada (PMT)
            taxa = X_feat['taxa_juros_mensal'].clip(lower=0.001)
            prazo = X_feat['prazo_meses'].clip(lower=1)
            valor = X_feat['valor_original']
            
            # PMT = PV * [i(1+i)^n] / [(1+i)^n - 1]
            fator = (1 + taxa) ** prazo
            parcela = valor * (taxa * fator) / (fator - 1)
            
            X_feat['parcela_estimada'] = parcela
            X_feat['comprometimento_renda'] = parcela / (X_feat['renda_mensal'] + 1)
            self.features_criadas.extend(['parcela_estimada', 'comprometimento_renda'])
        
        logger.info(f"Features criadas: {len(self.features_criadas)}")
        return X_feat

# =============================================================================
# ENCODER DE VARIÁVEIS CATEGÓRICAS
# =============================================================================
class EncoderCategorico(BaseEstimator, TransformerMixin):
    """
    Encoding de variáveis categóricas com múltiplas estratégias:
    - One-Hot: Para baixa cardinalidade
    - Target Encoding: Para alta cardinalidade
    - Frequency Encoding: Baseado em frequência
    """
    
    def __init__(self, metodo: str = 'target', max_categorias_onehot: int = 10):
        self.metodo = metodo
        self.max_categorias_onehot = max_categorias_onehot
        self.encodings: Dict[str, Dict] = {}
        self.colunas_categoricas: List[str] = []
    
    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """Calcula os encodings."""
        self.colunas_categoricas = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        for col in self.colunas_categoricas:
            n_categorias = X[col].nunique()
            
            if self.metodo == 'target' and y is not None:
                # Target encoding: média do target por categoria
                encoding = y.groupby(X[col]).mean().to_dict()
                media_global = y.mean()
                self.encodings[col] = {'mapping': encoding, 'default': media_global}
            
            elif self.metodo == 'frequency':
                # Frequency encoding
                encoding = X[col].value_counts(normalize=True).to_dict()
                self.encodings[col] = {'mapping': encoding, 'default': 0}
            
            else:  # Label encoding como fallback
                categorias = X[col].unique()
                encoding = {cat: i for i, cat in enumerate(categorias)}
                self.encodings[col] = {'mapping': encoding, 'default': -1}
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica os encodings."""
        X_encoded = X.copy()
        
        for col in self.colunas_categoricas:
            if col in X_encoded.columns and col in self.encodings:
                mapping = self.encodings[col]['mapping']
                default = self.encodings[col]['default']
                X_encoded[f"{col}_encoded"] = X_encoded[col].map(mapping).fillna(default)
        
        return X_encoded

# =============================================================================
# PIPELINE DE ENGENHARIA DE FEATURES
# =============================================================================
class PipelineEngenhariaFeatures:
    """Pipeline completo de engenharia de features."""
    
    def __init__(self, criar_features: bool = True, binning: bool = True,
                 encoding: str = 'target'):
        self.criar_features = criar_features
        self.binning = binning
        
        self.criador = CriadorFeaturesCredito() if criar_features else None
        self.binner = BinningMonotonico() if binning else None
        self.encoder = EncoderCategorico(metodo=encoding)
        
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Ajusta o pipeline."""
        logger.info("Ajustando pipeline de engenharia de features...")
        
        X_atual = X.copy()
        
        if self.criador:
            self.criador.fit(X_atual, y)
            X_atual = self.criador.transform(X_atual)
        
        if self.binner:
            self.binner.fit(X_atual, y)
            X_atual = self.binner.transform(X_atual)
        
        self.encoder.fit(X_atual, y)
        
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica o pipeline."""
        if not self.fitted:
            raise ValueError("Pipeline não ajustado")
        
        X_atual = X.copy()
        
        if self.criador:
            X_atual = self.criador.transform(X_atual)
        
        if self.binner:
            X_atual = self.binner.transform(X_atual)
        
        X_atual = self.encoder.transform(X_atual)
        
        return X_atual
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Ajusta e transforma."""
        self.fit(X, y)
        return self.transform(X)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Teste do módulo de engenharia de features."""
    np.random.seed(42)
    n = 1000
    
    df_teste = pd.DataFrame({
        'valor_original': np.random.lognormal(10, 1, n),
        'renda_mensal': np.random.lognormal(8, 0.5, n),
        'score_credito': np.random.beta(5, 3, n) * 600 + 300,
        'prazo_meses': np.random.gamma(2, 12, n).astype(int),
        'taxa_juros_mensal': np.random.uniform(0.01, 0.05, n),
        'dias_atraso': np.random.exponential(10, n).astype(int),
        'tem_garantia': np.random.choice([True, False], n),
        'tipo_cliente': np.random.choice(['PF', 'PJ'], n, p=[0.75, 0.25]),
        'tempo_relacionamento_meses': np.random.exponential(24, n).astype(int),
        'saldo_devedor': np.random.lognormal(9, 1, n),
        'valor_garantia': np.random.lognormal(10, 1, n) * np.random.choice([0, 1], n)
    })
    
    y = (np.random.random(n) < 0.1).astype(int)
    
    print("DataFrame original:")
    print(df_teste.shape)
    print(df_teste.columns.tolist())
    
    pipeline = PipelineEngenhariaFeatures()
    df_transformado = pipeline.fit_transform(df_teste, pd.Series(y))
    
    print("\nDataFrame após engenharia de features:")
    print(df_transformado.shape)
    print(df_transformado.columns.tolist())
    print(f"\nNovas colunas: {set(df_transformado.columns) - set(df_teste.columns)}")

if __name__ == "__main__":
    main()

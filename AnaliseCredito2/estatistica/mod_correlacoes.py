# -*- coding: utf-8 -*-
"""
Módulo: mod_correlacoes.py
Descrição: Análise de correlações para modelagem de crédito.
           Inclui Pearson, Spearman, Kendall e análise de multicolinearidade.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.cluster import hierarchy
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# CALCULADORA DE CORRELAÇÕES
# =============================================================================
class CalculadoraCorrelacoes:
    """
    Calcula diferentes tipos de correlação.
    
    Métodos:
    - Pearson: correlação linear (dados normais)
    - Spearman: correlação de ranks (não-linear, outliers)
    - Kendall: concordância de pares (amostras pequenas)
    """
    
    def __init__(self):
        self.matriz_pearson: pd.DataFrame = pd.DataFrame()
        self.matriz_spearman: pd.DataFrame = pd.DataFrame()
        self.matriz_kendall: pd.DataFrame = pd.DataFrame()
        self.pvalores: Dict[str, pd.DataFrame] = {}
    
    def calcular_pearson(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calcula correlação de Pearson.
        
        ρ_xy = Cov(X,Y) / (σ_x × σ_y)
        
        Mede associação LINEAR entre variáveis.
        """
        colunas_num = df.select_dtypes(include=[np.number]).columns
        n = len(colunas_num)
        
        corr = np.zeros((n, n))
        pval = np.zeros((n, n))
        
        for i, col1 in enumerate(colunas_num):
            for j, col2 in enumerate(colunas_num):
                dados1 = df[col1].dropna()
                dados2 = df[col2].dropna()
                
                # Alinhar índices
                idx_comum = dados1.index.intersection(dados2.index)
                if len(idx_comum) > 2:
                    r, p = scipy_stats.pearsonr(dados1[idx_comum], dados2[idx_comum])
                    corr[i, j] = r
                    pval[i, j] = p
                else:
                    corr[i, j] = np.nan
                    pval[i, j] = np.nan
        
        self.matriz_pearson = pd.DataFrame(corr, index=colunas_num, columns=colunas_num)
        self.pvalores['pearson'] = pd.DataFrame(pval, index=colunas_num, columns=colunas_num)
        
        return self.matriz_pearson, self.pvalores['pearson']
    
    def calcular_spearman(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calcula correlação de Spearman (ranks).
        
        ρ_s = 1 - (6 × Σd²) / (n(n²-1))
        
        Onde d = diferença entre ranks.
        Robusto a outliers e relações não-lineares monotônicas.
        """
        colunas_num = df.select_dtypes(include=[np.number]).columns
        
        corr, pval = scipy_stats.spearmanr(df[colunas_num].dropna())
        
        if isinstance(corr, float):
            corr = np.array([[1, corr], [corr, 1]])
            pval = np.array([[0, pval], [pval, 0]])
        
        self.matriz_spearman = pd.DataFrame(corr, index=colunas_num, columns=colunas_num)
        self.pvalores['spearman'] = pd.DataFrame(pval, index=colunas_num, columns=colunas_num)
        
        return self.matriz_spearman, self.pvalores['spearman']
    
    def calcular_kendall(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula correlação de Kendall (tau).
        
        τ = (concordantes - discordantes) / (n(n-1)/2)
        
        Mais robusto para amostras pequenas.
        """
        self.matriz_kendall = df.select_dtypes(include=[np.number]).corr(method='kendall')
        return self.matriz_kendall
    
    def calcular_todas(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Calcula todas as correlações."""
        pearson, _ = self.calcular_pearson(df)
        spearman, _ = self.calcular_spearman(df)
        kendall = self.calcular_kendall(df)
        
        return {
            'pearson': pearson,
            'spearman': spearman,
            'kendall': kendall
        }
    
    def identificar_alta_correlacao(self, threshold: float = 0.7,
                                    metodo: str = 'pearson') -> List[Tuple[str, str, float]]:
        """Identifica pares com alta correlação (potencial multicolinearidade)."""
        if metodo == 'pearson':
            matriz = self.matriz_pearson
        elif metodo == 'spearman':
            matriz = self.matriz_spearman
        else:
            matriz = self.matriz_kendall
        
        pares = []
        for i, col1 in enumerate(matriz.columns):
            for j, col2 in enumerate(matriz.columns):
                if i < j:  # Triângulo superior
                    corr = matriz.iloc[i, j]
                    if abs(corr) >= threshold:
                        pares.append((col1, col2, corr))
        
        return sorted(pares, key=lambda x: abs(x[2]), reverse=True)

# =============================================================================
# ANÁLISE DE MULTICOLINEARIDADE
# =============================================================================
class AnaliseMulticolinearidade:
    """Detecta multicolinearidade via VIF e condição number."""
    
    def __init__(self):
        self.vif_valores: pd.DataFrame = pd.DataFrame()
        self.condicao_number: float = 0
    
    def calcular_vif(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula Variance Inflation Factor (VIF).
        
        VIF_j = 1 / (1 - R²_j)
        
        Onde R²_j é o R² de regressão de X_j contra as demais.
        
        Interpretação:
        - VIF = 1: sem colinearidade
        - VIF > 5: moderada
        - VIF > 10: alta (problemática)
        """
        from sklearn.linear_model import LinearRegression
        
        X = df.select_dtypes(include=[np.number]).dropna()
        colunas = X.columns.tolist()
        
        vif_data = []
        for i, col in enumerate(colunas):
            y = X[col]
            X_outros = X.drop(columns=[col])
            
            if len(X_outros.columns) > 0:
                lr = LinearRegression()
                lr.fit(X_outros, y)
                r2 = lr.score(X_outros, y)
                vif = 1 / (1 - r2) if r2 < 1 else np.inf
            else:
                vif = 1.0
            
            vif_data.append({'variavel': col, 'vif': vif})
        
        self.vif_valores = pd.DataFrame(vif_data).sort_values('vif', ascending=False)
        return self.vif_valores
    
    def calcular_condition_number(self, df: pd.DataFrame) -> float:
        """
        Calcula número de condição da matriz.
        
        κ = σ_max / σ_min (razão dos valores singulares)
        
        Interpretação:
        - κ < 30: aceitável
        - κ > 30: problemas potenciais
        - κ > 100: multicolinearidade severa
        """
        X = df.select_dtypes(include=[np.number]).dropna()
        X_norm = (X - X.mean()) / X.std()
        
        try:
            _, s, _ = np.linalg.svd(X_norm)
            self.condicao_number = s.max() / s.min() if s.min() > 0 else np.inf
        except:
            self.condicao_number = np.nan
        
        return self.condicao_number
    
    def sugerir_remocao(self, threshold_vif: float = 10) -> List[str]:
        """Sugere variáveis a remover por alta colinearidade."""
        if self.vif_valores.empty:
            return []
        
        return self.vif_valores[self.vif_valores['vif'] > threshold_vif]['variavel'].tolist()

# =============================================================================
# CORRELAÇÃO COM TARGET
# =============================================================================
class CorrelacaoTarget:
    """Analisa correlação das features com o target."""
    
    def __init__(self):
        self.correlacoes: pd.DataFrame = pd.DataFrame()
    
    def calcular(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        """Calcula correlação de cada feature com o target."""
        if target not in df.columns:
            raise ValueError(f"Target {target} não encontrado")
        
        colunas_num = df.select_dtypes(include=[np.number]).columns.drop(target, errors='ignore')
        
        resultados = []
        for col in colunas_num:
            dados = df[[col, target]].dropna()
            if len(dados) > 10:
                pearson_r, pearson_p = scipy_stats.pearsonr(dados[col], dados[target])
                spearman_r, spearman_p = scipy_stats.spearmanr(dados[col], dados[target])
                
                resultados.append({
                    'variavel': col,
                    'pearson_r': pearson_r,
                    'pearson_p': pearson_p,
                    'spearman_r': spearman_r,
                    'spearman_p': spearman_p,
                    'abs_pearson': abs(pearson_r)
                })
        
        self.correlacoes = pd.DataFrame(resultados).sort_values('abs_pearson', ascending=False)
        return self.correlacoes

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de correlações."""
    np.random.seed(42)
    n = 500
    
    # Criar dados com correlações conhecidas
    x1 = np.random.normal(0, 1, n)
    x2 = x1 * 0.7 + np.random.normal(0, 0.5, n)  # Correlacionado com x1
    x3 = np.random.normal(0, 1, n)  # Independente
    target = (x1 + x2 + np.random.normal(0, 1, n) > 0).astype(int)
    
    df = pd.DataFrame({'x1': x1, 'x2': x2, 'x3': x3, 'target': target})
    
    # Calcular correlações
    calc = CalculadoraCorrelacoes()
    pearson, _ = calc.calcular_pearson(df)
    
    print("="*60)
    print("MATRIZ DE CORRELAÇÃO (PEARSON)")
    print("="*60)
    print(pearson.round(3))
    
    print("\n--- PARES COM ALTA CORRELAÇÃO ---")
    pares = calc.identificar_alta_correlacao(threshold=0.5)
    for p in pares:
        print(f"  {p[0]} <-> {p[1]}: {p[2]:.3f}")
    
    # VIF
    print("\n--- ANÁLISE DE MULTICOLINEARIDADE ---")
    multi = AnaliseMulticolinearidade()
    vif = multi.calcular_vif(df.drop(columns=['target']))
    print(vif)
    print(f"\nCondition Number: {multi.calcular_condition_number(df):.2f}")
    
    # Correlação com target
    print("\n--- CORRELAÇÃO COM TARGET ---")
    corr_target = CorrelacaoTarget()
    print(corr_target.calcular(df, 'target'))

if __name__ == "__main__":
    main()

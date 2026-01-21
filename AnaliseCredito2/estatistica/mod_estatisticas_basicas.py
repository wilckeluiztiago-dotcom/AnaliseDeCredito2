# -*- coding: utf-8 -*-
"""
Módulo: mod_estatisticas_basicas.py
Descrição: Estatísticas descritivas para análise de crédito.
           Cálculo de medidas de posição, dispersão, forma e momentos.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import Dict, List, Optional, Union, Any
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# CALCULADORA DE ESTATÍSTICAS DESCRITIVAS
# =============================================================================
class EstatisticasDescritivas:
    """
    Classe para cálculo de estatísticas descritivas completas.
    
    Medidas calculadas:
    - Posição: média, mediana, moda, quantis
    - Dispersão: variância, desvio padrão, amplitude, IQR, CV
    - Forma: assimetria (skewness), curtose (kurtosis)
    - Momentos: 1º ao 4º momento
    """
    
    def __init__(self):
        self.resultados: Dict[str, Dict] = {}
    
    def calcular_posicao(self, serie: pd.Series) -> Dict[str, float]:
        """Calcula medidas de posição central."""
        return {
            'media': serie.mean(),
            'mediana': serie.median(),
            'moda': serie.mode().iloc[0] if len(serie.mode()) > 0 else np.nan,
            'q1': serie.quantile(0.25),
            'q2': serie.quantile(0.50),
            'q3': serie.quantile(0.75),
            'p5': serie.quantile(0.05),
            'p95': serie.quantile(0.95),
            'p99': serie.quantile(0.99),
            'minimo': serie.min(),
            'maximo': serie.max()
        }
    
    def calcular_dispersao(self, serie: pd.Series) -> Dict[str, float]:
        """Calcula medidas de dispersão."""
        media = serie.mean()
        std = serie.std()
        
        return {
            'variancia': serie.var(),
            'desvio_padrao': std,
            'amplitude': serie.max() - serie.min(),
            'iqr': serie.quantile(0.75) - serie.quantile(0.25),
            'cv': (std / media * 100) if media != 0 else np.nan,  # Coef. Variação %
            'mad': (serie - serie.median()).abs().median(),  # Median Absolute Deviation
            'erro_padrao': std / np.sqrt(len(serie))
        }
    
    def calcular_forma(self, serie: pd.Series) -> Dict[str, float]:
        """
        Calcula medidas de forma da distribuição.
        
        Assimetria (Skewness):
        - γ₁ = 0: distribuição simétrica
        - γ₁ > 0: cauda à direita (assimetria positiva)
        - γ₁ < 0: cauda à esquerda (assimetria negativa)
        
        Curtose (Kurtosis):
        - κ = 3: mesocúrtica (normal)
        - κ > 3: leptocúrtica (caudas pesadas)
        - κ < 3: platicúrtica (caudas leves)
        """
        return {
            'assimetria': scipy_stats.skew(serie.dropna()),
            'curtose': scipy_stats.kurtosis(serie.dropna()),  # Excesso de curtose
            'curtose_fisher': scipy_stats.kurtosis(serie.dropna(), fisher=True),
            'curtose_pearson': scipy_stats.kurtosis(serie.dropna(), fisher=False)
        }
    
    def calcular_momentos(self, serie: pd.Series) -> Dict[str, float]:
        """
        Calcula momentos estatísticos.
        
        k-ésimo momento central: E[(X - μ)^k]
        k-ésimo momento ordinário: E[X^k]
        """
        media = serie.mean()
        n = len(serie.dropna())
        
        momento_1 = 0  # Sempre 0 para momento central
        momento_2 = serie.var()  # Variância
        momento_3 = ((serie - media) ** 3).mean()
        momento_4 = ((serie - media) ** 4).mean()
        
        return {
            'momento_central_1': momento_1,
            'momento_central_2': momento_2,
            'momento_central_3': momento_3,
            'momento_central_4': momento_4,
            'momento_ordinario_1': serie.mean(),
            'momento_ordinario_2': (serie ** 2).mean()
        }
    
    def calcular_todas(self, serie: pd.Series, nome: str = None) -> Dict[str, Any]:
        """Calcula todas as estatísticas para uma série."""
        resultado = {
            'n': len(serie),
            'n_validos': serie.notna().sum(),
            'n_nulos': serie.isna().sum(),
            'pct_nulos': serie.isna().mean() * 100
        }
        
        serie_limpa = serie.dropna()
        
        if len(serie_limpa) > 0:
            resultado.update(self.calcular_posicao(serie_limpa))
            resultado.update(self.calcular_dispersao(serie_limpa))
            resultado.update(self.calcular_forma(serie_limpa))
            resultado.update(self.calcular_momentos(serie_limpa))
        
        if nome:
            self.resultados[nome] = resultado
        
        return resultado
    
    def analisar_dataframe(self, df: pd.DataFrame, 
                          colunas: List[str] = None) -> pd.DataFrame:
        """Analisa todas as colunas numéricas de um DataFrame."""
        if colunas is None:
            colunas = df.select_dtypes(include=[np.number]).columns.tolist()
        
        resultados = {}
        for col in colunas:
            resultados[col] = self.calcular_todas(df[col], nome=col)
        
        return pd.DataFrame(resultados).T
    
    def gerar_relatorio(self, df: pd.DataFrame) -> str:
        """Gera relatório textual das estatísticas."""
        stats_df = self.analisar_dataframe(df)
        
        linhas = []
        linhas.append("="*70)
        linhas.append("RELATÓRIO DE ESTATÍSTICAS DESCRITIVAS")
        linhas.append("="*70)
        
        for col in stats_df.index:
            s = stats_df.loc[col]
            linhas.append(f"\n--- {col} ---")
            linhas.append(f"  N válido: {int(s.get('n_validos', 0))}, "
                         f"Nulos: {s.get('pct_nulos', 0):.1f}%")
            linhas.append(f"  Média: {s.get('media', 0):.4f}, "
                         f"Mediana: {s.get('mediana', 0):.4f}")
            linhas.append(f"  Desvio: {s.get('desvio_padrao', 0):.4f}, "
                         f"CV: {s.get('cv', 0):.2f}%")
            linhas.append(f"  Min: {s.get('minimo', 0):.4f}, "
                         f"Max: {s.get('maximo', 0):.4f}")
            linhas.append(f"  Assimetria: {s.get('assimetria', 0):.4f}, "
                         f"Curtose: {s.get('curtose', 0):.4f}")
        
        return "\n".join(linhas)

# =============================================================================
# ANÁLISE POR SEGMENTOS
# =============================================================================
class AnaliseSegmentada:
    """Análise estatística segmentada por grupos."""
    
    def __init__(self):
        self.estatisticas = EstatisticasDescritivas()
    
    def analisar_por_grupo(self, df: pd.DataFrame, 
                          coluna_grupo: str,
                          colunas_analise: List[str]) -> Dict[str, pd.DataFrame]:
        """Calcula estatísticas por grupo."""
        resultados = {}
        
        for grupo in df[coluna_grupo].unique():
            df_grupo = df[df[coluna_grupo] == grupo]
            stats = self.estatisticas.analisar_dataframe(df_grupo, colunas_analise)
            resultados[str(grupo)] = stats
        
        return resultados
    
    def comparar_grupos(self, df: pd.DataFrame,
                       coluna_grupo: str,
                       coluna_valor: str) -> pd.DataFrame:
        """Compara estatísticas entre grupos."""
        grupos = df.groupby(coluna_grupo)[coluna_valor]
        
        comparacao = pd.DataFrame({
            'n': grupos.count(),
            'media': grupos.mean(),
            'mediana': grupos.median(),
            'desvio': grupos.std(),
            'min': grupos.min(),
            'max': grupos.max(),
            'soma': grupos.sum()
        })
        
        return comparacao

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================
def resumo_rapido(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna resumo rápido do DataFrame."""
    calc = EstatisticasDescritivas()
    return calc.analisar_dataframe(df)

def calcular_percentis(serie: pd.Series, 
                      percentis: List[float] = [1, 5, 10, 25, 50, 75, 90, 95, 99]) -> Dict[str, float]:
    """Calcula percentis específicos."""
    return {f"p{p}": serie.quantile(p/100) for p in percentis}

def detectar_outliers_estatisticos(serie: pd.Series, 
                                   metodo: str = 'iqr') -> pd.Series:
    """Retorna máscara booleana de outliers."""
    if metodo == 'iqr':
        Q1 = serie.quantile(0.25)
        Q3 = serie.quantile(0.75)
        IQR = Q3 - Q1
        limite_inf = Q1 - 1.5 * IQR
        limite_sup = Q3 + 1.5 * IQR
        return (serie < limite_inf) | (serie > limite_sup)
    
    elif metodo == 'zscore':
        z = np.abs((serie - serie.mean()) / serie.std())
        return z > 3
    
    return pd.Series(False, index=serie.index)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de estatísticas básicas."""
    np.random.seed(42)
    n = 1000
    
    df = pd.DataFrame({
        'valor': np.random.lognormal(10, 1, n),
        'score': np.random.beta(5, 3, n) * 600 + 300,
        'prazo': np.random.gamma(2, 12, n),
        'renda': np.random.lognormal(8, 0.5, n)
    })
    
    calc = EstatisticasDescritivas()
    print(calc.gerar_relatorio(df))
    
    print("\n--- PERCENTIS VALOR ---")
    print(calcular_percentis(df['valor']))
    
    print("\n--- DETECÇÃO OUTLIERS ---")
    outliers = detectar_outliers_estatisticos(df['valor'])
    print(f"Outliers detectados: {outliers.sum()} ({outliers.mean()*100:.2f}%)")

if __name__ == "__main__":
    main()

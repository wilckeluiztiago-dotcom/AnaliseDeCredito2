# -*- coding: utf-8 -*-
"""
Módulo: mod_testes_hipotese.py
Descrição: Testes de hipótese estatísticos para análise de crédito.
           Inclui testes paramétricos e não-paramétricos.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# TESTES DE NORMALIDADE
# =============================================================================
class TestesNormalidade:
    """Testes para verificar normalidade dos dados."""
    
    def __init__(self, alfa: float = 0.05):
        self.alfa = alfa
        self.resultados: Dict[str, Dict] = {}
    
    def shapiro_wilk(self, dados: np.ndarray) -> Dict:
        """
        Teste de Shapiro-Wilk.
        H0: dados seguem distribuição normal.
        Melhor para n < 5000.
        """
        dados_limpos = dados[~np.isnan(dados)]
        if len(dados_limpos) > 5000:
            dados_limpos = np.random.choice(dados_limpos, 5000, replace=False)
        
        stat, pvalue = scipy_stats.shapiro(dados_limpos)
        return {
            'teste': 'Shapiro-Wilk',
            'estatistica': stat,
            'pvalue': pvalue,
            'normal': pvalue > self.alfa,
            'interpretacao': 'Normal' if pvalue > self.alfa else 'Não-Normal'
        }
    
    def jarque_bera(self, dados: np.ndarray) -> Dict:
        """
        Teste de Jarque-Bera.
        Baseado em assimetria e curtose.
        JB = (n/6) × (S² + K²/4)
        """
        dados_limpos = dados[~np.isnan(dados)]
        stat, pvalue = scipy_stats.jarque_bera(dados_limpos)
        return {
            'teste': 'Jarque-Bera',
            'estatistica': stat,
            'pvalue': pvalue,
            'normal': pvalue > self.alfa,
            'interpretacao': 'Normal' if pvalue > self.alfa else 'Não-Normal'
        }
    
    def ks_normalidade(self, dados: np.ndarray) -> Dict:
        """
        Teste Kolmogorov-Smirnov contra normal.
        Compara CDF empírica com CDF teórica.
        """
        dados_limpos = dados[~np.isnan(dados)]
        dados_norm = (dados_limpos - dados_limpos.mean()) / dados_limpos.std()
        stat, pvalue = scipy_stats.kstest(dados_norm, 'norm')
        return {
            'teste': 'Kolmogorov-Smirnov',
            'estatistica': stat,
            'pvalue': pvalue,
            'normal': pvalue > self.alfa,
            'interpretacao': 'Normal' if pvalue > self.alfa else 'Não-Normal'
        }
    
    def testar_todos(self, dados: np.ndarray) -> pd.DataFrame:
        """Executa todos os testes de normalidade."""
        resultados = [
            self.shapiro_wilk(dados),
            self.jarque_bera(dados),
            self.ks_normalidade(dados)
        ]
        return pd.DataFrame(resultados)

# =============================================================================
# TESTES DE COMPARAÇÃO DE GRUPOS
# =============================================================================
class TestesComparacao:
    """Testes para comparar médias e distribuições entre grupos."""
    
    def __init__(self, alfa: float = 0.05):
        self.alfa = alfa
    
    def teste_t_independente(self, grupo1: np.ndarray, grupo2: np.ndarray) -> Dict:
        """
        Teste t de Student para duas amostras independentes.
        H0: as médias são iguais.
        """
        g1 = grupo1[~np.isnan(grupo1)]
        g2 = grupo2[~np.isnan(grupo2)]
        
        stat, pvalue = scipy_stats.ttest_ind(g1, g2)
        
        return {
            'teste': 't-Student independente',
            'estatistica': stat,
            'pvalue': pvalue,
            'significativo': pvalue < self.alfa,
            'media_grupo1': np.mean(g1),
            'media_grupo2': np.mean(g2),
            'diferenca': np.mean(g1) - np.mean(g2)
        }
    
    def teste_t_pareado(self, antes: np.ndarray, depois: np.ndarray) -> Dict:
        """
        Teste t pareado (amostras dependentes).
        H0: não há diferença entre antes e depois.
        """
        mascara = ~np.isnan(antes) & ~np.isnan(depois)
        a = antes[mascara]
        d = depois[mascara]
        
        stat, pvalue = scipy_stats.ttest_rel(a, d)
        
        return {
            'teste': 't-Student pareado',
            'estatistica': stat,
            'pvalue': pvalue,
            'significativo': pvalue < self.alfa,
            'diferenca_media': np.mean(d - a)
        }
    
    def mann_whitney(self, grupo1: np.ndarray, grupo2: np.ndarray) -> Dict:
        """
        Teste de Mann-Whitney U (não-paramétrico).
        Alternativa ao teste t quando dados não são normais.
        """
        g1 = grupo1[~np.isnan(grupo1)]
        g2 = grupo2[~np.isnan(grupo2)]
        
        stat, pvalue = scipy_stats.mannwhitneyu(g1, g2, alternative='two-sided')
        
        return {
            'teste': 'Mann-Whitney U',
            'estatistica': stat,
            'pvalue': pvalue,
            'significativo': pvalue < self.alfa,
            'mediana_grupo1': np.median(g1),
            'mediana_grupo2': np.median(g2)
        }
    
    def chi_quadrado(self, contingencia: pd.DataFrame) -> Dict:
        """
        Teste Qui-Quadrado de independência.
        H0: as variáveis são independentes.
        """
        chi2, pvalue, dof, expected = scipy_stats.chi2_contingency(contingencia)
        
        return {
            'teste': 'Chi-Quadrado',
            'estatistica': chi2,
            'pvalue': pvalue,
            'graus_liberdade': dof,
            'significativo': pvalue < self.alfa
        }

# =============================================================================
# TESTES DE ADERÊNCIA
# =============================================================================
class TestesAderencia:
    """Testes para verificar aderência a distribuições."""
    
    def __init__(self, alfa: float = 0.05):
        self.alfa = alfa
    
    def ks_test(self, dados: np.ndarray, distribuicao: str, params: Tuple = None) -> Dict:
        """
        Teste Kolmogorov-Smirnov.
        D = max|F_n(x) - F(x)|
        """
        dados_limpos = dados[~np.isnan(dados)]
        
        if params:
            stat, pvalue = scipy_stats.kstest(dados_limpos, distribuicao, args=params)
        else:
            stat, pvalue = scipy_stats.kstest(dados_limpos, distribuicao)
        
        return {
            'teste': 'Kolmogorov-Smirnov',
            'distribuicao': distribuicao,
            'estatistica': stat,
            'pvalue': pvalue,
            'adere': pvalue > self.alfa
        }
    
    def anderson_darling(self, dados: np.ndarray, dist: str = 'norm') -> Dict:
        """
        Teste de Anderson-Darling.
        Dá mais peso às caudas que o KS.
        """
        dados_limpos = dados[~np.isnan(dados)]
        
        result = scipy_stats.anderson(dados_limpos, dist=dist)
        
        # Comparar com valor crítico (5%)
        idx_5pct = 2  # Índice do nível 5%
        critico = result.critical_values[idx_5pct]
        
        return {
            'teste': 'Anderson-Darling',
            'distribuicao': dist,
            'estatistica': result.statistic,
            'valor_critico_5pct': critico,
            'adere': result.statistic < critico
        }

# =============================================================================
# TESTES PARA MODELOS DE CRÉDITO
# =============================================================================
class TestesModeloCredito:
    """Testes específicos para validação de modelos de crédito."""
    
    def __init__(self, alfa: float = 0.05):
        self.alfa = alfa
    
    def hosmer_lemeshow(self, y_true: np.ndarray, y_prob: np.ndarray, 
                        n_grupos: int = 10) -> Dict:
        """
        Teste de Hosmer-Lemeshow para calibração.
        Compara frequências observadas e esperadas por decil de PD.
        """
        df = pd.DataFrame({'true': y_true, 'prob': y_prob})
        df['decil'] = pd.qcut(df['prob'], n_grupos, duplicates='drop')
        
        grupos = df.groupby('decil').agg(
            n=('true', 'count'),
            obs=('true', 'sum'),
            esp=('prob', 'sum')
        )
        
        # Estatística HL
        hl_stat = np.sum((grupos['obs'] - grupos['esp'])**2 / 
                        (grupos['esp'] * (1 - grupos['esp']/grupos['n']) + 1e-10))
        
        dof = len(grupos) - 2
        pvalue = 1 - scipy_stats.chi2.cdf(hl_stat, dof)
        
        return {
            'teste': 'Hosmer-Lemeshow',
            'estatistica': hl_stat,
            'graus_liberdade': dof,
            'pvalue': pvalue,
            'calibrado': pvalue > self.alfa
        }
    
    def teste_binomial(self, n_defaults: int, n_total: int, pd_esperada: float) -> Dict:
        """
        Teste binomial para calibração de PD.
        H0: PD observada = PD esperada.
        """
        # Teste bicaudal
        pvalue = scipy_stats.binom_test(n_defaults, n_total, pd_esperada, 
                                        alternative='two-sided')
        
        pd_observada = n_defaults / n_total
        
        return {
            'teste': 'Binomial',
            'n_defaults': n_defaults,
            'n_total': n_total,
            'pd_esperada': pd_esperada,
            'pd_observada': pd_observada,
            'pvalue': pvalue,
            'calibrado': pvalue > self.alfa
        }

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de testes de hipótese."""
    np.random.seed(42)
    n = 500
    
    # Dados para testes
    dados_normal = np.random.normal(100, 15, n)
    dados_nao_normal = np.random.exponential(50, n)
    grupo1 = np.random.normal(100, 10, 200)
    grupo2 = np.random.normal(110, 10, 200)
    
    # Testes de normalidade
    print("="*60)
    print("TESTES DE NORMALIDADE")
    print("="*60)
    
    norm = TestesNormalidade()
    print("\nDados Normais:")
    print(norm.testar_todos(dados_normal))
    
    print("\nDados Exponenciais:")
    print(norm.testar_todos(dados_nao_normal))
    
    # Testes de comparação
    print("\n" + "="*60)
    print("TESTES DE COMPARAÇÃO DE GRUPOS")
    print("="*60)
    
    comp = TestesComparacao()
    print("\nTeste t:")
    print(comp.teste_t_independente(grupo1, grupo2))
    
    print("\nMann-Whitney:")
    print(comp.mann_whitney(grupo1, grupo2))

if __name__ == "__main__":
    main()

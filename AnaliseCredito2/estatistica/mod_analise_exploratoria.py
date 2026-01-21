# -*- coding: utf-8 -*-
"""
Módulo: mod_analise_exploratoria.py
Descrição: Análise Exploratória de Dados (EDA) automatizada para crédito.
           Gera resumos, detecta padrões e identifica problemas nos dados.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# ANALISADOR EXPLORATÓRIO
# =============================================================================
class AnalisadorExploratorio:
    """Realiza análise exploratória automatizada."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.resumo: Dict[str, Any] = {}
        self.problemas: List[str] = []
    
    def analisar_estrutura(self) -> Dict:
        """Analisa estrutura básica do DataFrame."""
        estrutura = {
            'n_linhas': len(self.df),
            'n_colunas': len(self.df.columns),
            'memoria_mb': self.df.memory_usage(deep=True).sum() / 1024 / 1024,
            'colunas': list(self.df.columns),
            'tipos': self.df.dtypes.value_counts().to_dict()
        }
        self.resumo['estrutura'] = estrutura
        return estrutura
    
    def analisar_nulos(self) -> pd.DataFrame:
        """Analisa valores nulos por coluna."""
        nulos = pd.DataFrame({
            'coluna': self.df.columns,
            'n_nulos': self.df.isna().sum().values,
            'pct_nulos': (self.df.isna().mean() * 100).values
        }).sort_values('pct_nulos', ascending=False)
        
        # Identificar problemas
        colunas_problema = nulos[nulos['pct_nulos'] > 50]['coluna'].tolist()
        if colunas_problema:
            self.problemas.append(f"Colunas com >50% nulos: {colunas_problema}")
        
        self.resumo['nulos'] = nulos
        return nulos
    
    def analisar_numericas(self) -> pd.DataFrame:
        """Analisa variáveis numéricas."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        
        stats = []
        for col in num_cols:
            serie = self.df[col].dropna()
            if len(serie) > 0:
                stats.append({
                    'coluna': col,
                    'media': serie.mean(),
                    'mediana': serie.median(),
                    'desvio': serie.std(),
                    'min': serie.min(),
                    'max': serie.max(),
                    'cv': serie.std() / serie.mean() * 100 if serie.mean() != 0 else np.nan,
                    'negativos': (serie < 0).sum(),
                    'zeros': (serie == 0).sum()
                })
        
        df_stats = pd.DataFrame(stats)
        self.resumo['numericas'] = df_stats
        return df_stats
    
    def analisar_categoricas(self) -> Dict[str, pd.DataFrame]:
        """Analisa variáveis categóricas."""
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        
        analises = {}
        for col in cat_cols:
            freq = self.df[col].value_counts()
            freq_pct = self.df[col].value_counts(normalize=True) * 100
            
            analises[col] = pd.DataFrame({
                'frequencia': freq,
                'percentual': freq_pct
            })
            
            # Verificar alta cardinalidade
            if len(freq) > 50:
                self.problemas.append(f"{col}: alta cardinalidade ({len(freq)} categorias)")
        
        self.resumo['categoricas'] = analises
        return analises
    
    def analisar_target(self, target_col: str) -> Dict:
        """Analisa a variável target (para classificação binária)."""
        if target_col not in self.df.columns:
            return {}
        
        target = self.df[target_col]
        
        analise = {
            'tipo': str(target.dtype),
            'valores_unicos': target.nunique(),
            'distribuicao': target.value_counts().to_dict(),
            'percentuais': (target.value_counts(normalize=True) * 100).to_dict(),
            'taxa_evento': target.mean() if target.dtype in ['int64', 'float64', 'bool'] else None
        }
        
        # Verificar desbalanceamento
        if analise['taxa_evento']:
            if analise['taxa_evento'] < 0.01 or analise['taxa_evento'] > 0.99:
                self.problemas.append(f"Target altamente desbalanceado: {analise['taxa_evento']*100:.2f}%")
        
        self.resumo['target'] = analise
        return analise
    
    def analisar_duplicatas(self) -> Dict:
        """Verifica duplicatas."""
        n_duplicatas = self.df.duplicated().sum()
        
        analise = {
            'n_duplicatas': n_duplicatas,
            'pct_duplicatas': n_duplicatas / len(self.df) * 100
        }
        
        if n_duplicatas > 0:
            self.problemas.append(f"Encontradas {n_duplicatas} linhas duplicadas")
        
        self.resumo['duplicatas'] = analise
        return analise
    
    def executar_eda_completo(self, target_col: str = None) -> Dict:
        """Executa análise exploratória completa."""
        logger.info("Iniciando EDA completo...")
        
        self.analisar_estrutura()
        self.analisar_nulos()
        self.analisar_numericas()
        self.analisar_categoricas()
        self.analisar_duplicatas()
        
        if target_col:
            self.analisar_target(target_col)
        
        self.resumo['problemas_encontrados'] = self.problemas
        
        logger.info(f"EDA concluído. {len(self.problemas)} problemas identificados.")
        return self.resumo
    
    def gerar_relatorio_texto(self) -> str:
        """Gera relatório em formato texto."""
        linhas = []
        linhas.append("="*70)
        linhas.append("RELATÓRIO DE ANÁLISE EXPLORATÓRIA DE DADOS")
        linhas.append("="*70)
        
        if 'estrutura' in self.resumo:
            e = self.resumo['estrutura']
            linhas.append(f"\n📊 ESTRUTURA")
            linhas.append(f"   Linhas: {e['n_linhas']:,}")
            linhas.append(f"   Colunas: {e['n_colunas']}")
            linhas.append(f"   Memória: {e['memoria_mb']:.2f} MB")
        
        if 'nulos' in self.resumo:
            nulos = self.resumo['nulos']
            nulos_problem = nulos[nulos['pct_nulos'] > 0]
            if len(nulos_problem) > 0:
                linhas.append(f"\n⚠️ VALORES NULOS")
                for _, row in nulos_problem.head(10).iterrows():
                    linhas.append(f"   {row['coluna']}: {row['pct_nulos']:.1f}%")
        
        if 'target' in self.resumo:
            t = self.resumo['target']
            if t.get('taxa_evento'):
                linhas.append(f"\n🎯 TARGET")
                linhas.append(f"   Taxa de evento: {t['taxa_evento']*100:.2f}%")
        
        if self.problemas:
            linhas.append(f"\n❌ PROBLEMAS IDENTIFICADOS ({len(self.problemas)})")
            for p in self.problemas:
                linhas.append(f"   • {p}")
        
        return "\n".join(linhas)

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================
def eda_rapido(df: pd.DataFrame, target: str = None) -> str:
    """Executa EDA rápido e retorna relatório."""
    analisador = AnalisadorExploratorio(df)
    analisador.executar_eda_completo(target)
    return analisador.gerar_relatorio_texto()

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de análise exploratória."""
    np.random.seed(42)
    n = 1000
    
    df = pd.DataFrame({
        'valor': np.random.lognormal(10, 1, n),
        'score': np.random.beta(5, 3, n) * 600 + 300,
        'tipo': np.random.choice(['PF', 'PJ'], n, p=[0.75, 0.25]),
        'setor': np.random.choice(['Varejo', 'Indústria', 'Serviços', 'Agro'], n),
        'flag_default': (np.random.random(n) < 0.05).astype(int)
    })
    
    # Inserir alguns nulos
    df.loc[np.random.choice(n, 50), 'valor'] = np.nan
    
    print(eda_rapido(df, target='flag_default'))

if __name__ == "__main__":
    main()

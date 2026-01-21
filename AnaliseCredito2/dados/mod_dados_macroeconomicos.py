# -*- coding: utf-8 -*-
"""
Módulo: mod_dados_macroeconomicos.py
Descrição: Geração e gestão de séries temporais macroeconômicas do Brasil.
           Inclui dados sintéticos calibrados com dados reais do BACEN e IBGE:
           - Taxa SELIC
           - IPCA (Inflação)
           - PIB
           - Taxa de Desemprego
           - Inadimplência SFN
           - Spread Bancário
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# PARÂMETROS HISTÓRICOS REAIS (BACEN/IBGE - CALIBRAÇÃO)
# =============================================================================
# Valores médios e desvios observados no Brasil (2015-2025)
PARAMETROS_MACRO_BRASIL = {
    'selic': {
        'media': 10.5,
        'desvio': 3.5,
        'min': 2.0,
        'max': 14.25,
        'persistencia': 0.95  # AR(1) coef
    },
    'ipca': {
        'media': 5.5,
        'desvio': 2.5,
        'min': 2.0,
        'max': 12.0,
        'persistencia': 0.85
    },
    'pib_crescimento': {
        'media': 1.5,
        'desvio': 3.0,
        'min': -6.0,
        'max': 8.0,
        'persistencia': 0.70
    },
    'desemprego': {
        'media': 10.0,
        'desvio': 3.0,
        'min': 6.0,
        'max': 15.0,
        'persistencia': 0.92
    },
    'inadimplencia_pf': {
        'media': 5.0,
        'desvio': 1.5,
        'min': 3.0,
        'max': 8.0,
        'persistencia': 0.90
    },
    'inadimplencia_pj': {
        'media': 2.5,
        'desvio': 0.8,
        'min': 1.5,
        'max': 5.0,
        'persistencia': 0.88
    },
    'spread_pf': {
        'media': 30.0,
        'desvio': 8.0,
        'min': 18.0,
        'max': 50.0,
        'persistencia': 0.85
    },
    'spread_pj': {
        'media': 8.0,
        'desvio': 2.5,
        'min': 4.0,
        'max': 15.0,
        'persistencia': 0.87
    }
}

# Correlações entre variáveis macro
CORRELACOES_MACRO = {
    ('selic', 'ipca'): 0.6,
    ('selic', 'desemprego'): 0.3,
    ('ipca', 'spread_pf'): 0.5,
    ('desemprego', 'inadimplencia_pf'): 0.7,
    ('desemprego', 'inadimplencia_pj'): 0.5,
    ('pib_crescimento', 'desemprego'): -0.6,
    ('pib_crescimento', 'inadimplencia_pf'): -0.4,
}

# =============================================================================
# GERADOR DE SÉRIES TEMPORAIS MACRO
# =============================================================================
class GeradorSeriesMacro:
    """
    Gera séries temporais macroeconômicas com correlações realistas.
    Utiliza processo AR(1) com choques correlacionados.
    
    Modelo: X_t = μ + φ(X_{t-1} - μ) + ε_t
    Onde ε_t são choques com estrutura de correlação definida.
    """
    
    def __init__(self, semente: int = 42):
        self.semente = semente
        np.random.seed(semente)
        self.series: Dict[str, pd.Series] = {}
        self.dataframe: pd.DataFrame = pd.DataFrame()
    
    def _gerar_choques_correlacionados(self, n: int, 
                                       variaveis: List[str]) -> np.ndarray:
        """Gera choques com estrutura de correlação."""
        n_vars = len(variaveis)
        
        # Matriz de correlação
        corr_matrix = np.eye(n_vars)
        for i, var1 in enumerate(variaveis):
            for j, var2 in enumerate(variaveis):
                if i != j:
                    key = (var1, var2) if (var1, var2) in CORRELACOES_MACRO else (var2, var1)
                    if key in CORRELACOES_MACRO:
                        corr_matrix[i, j] = CORRELACOES_MACRO[key]
                        corr_matrix[j, i] = CORRELACOES_MACRO[key]
        
        # Decomposição de Cholesky
        try:
            L = np.linalg.cholesky(corr_matrix)
        except:
            # Se matriz não for positiva definida, usar diagonal
            L = np.eye(n_vars)
        
        # Gerar choques independentes e correlacionar
        Z = np.random.normal(0, 1, (n, n_vars))
        choques = Z @ L.T
        
        return choques
    
    def gerar_series(self, data_inicio: str = '2020-01-01',
                    data_fim: str = '2025-12-31',
                    frequencia: str = 'M') -> pd.DataFrame:
        """
        Gera todas as séries macroeconômicas.
        
        Args:
            data_inicio: Data inicial
            data_fim: Data final
            frequencia: 'M' mensal, 'Q' trimestral
        """
        logger.info(f"Gerando séries macro de {data_inicio} até {data_fim}")
        
        # Criar índice de datas
        datas = pd.date_range(start=data_inicio, end=data_fim, freq=frequencia)
        n = len(datas)
        
        variaveis = list(PARAMETROS_MACRO_BRASIL.keys())
        choques = self._gerar_choques_correlacionados(n, variaveis)
        
        dados = {}
        
        for i, var in enumerate(variaveis):
            params = PARAMETROS_MACRO_BRASIL[var]
            
            # Processo AR(1)
            serie = np.zeros(n)
            serie[0] = params['media']  # Valor inicial na média
            
            for t in range(1, n):
                # X_t = μ + φ(X_{t-1} - μ) + ε_t
                choque = choques[t, i] * params['desvio'] * 0.3
                serie[t] = (params['media'] + 
                           params['persistencia'] * (serie[t-1] - params['media']) +
                           choque)
                
                # Aplicar limites
                serie[t] = np.clip(serie[t], params['min'], params['max'])
            
            dados[var] = serie
        
        self.dataframe = pd.DataFrame(dados, index=datas)
        self.dataframe.index.name = 'data'
        
        logger.info(f"Séries geradas: {len(self.dataframe)} observações, "
                   f"{len(variaveis)} variáveis")
        
        return self.dataframe
    
    def obter_serie(self, variavel: str) -> pd.Series:
        """Retorna uma série específica."""
        if variavel in self.dataframe.columns:
            return self.dataframe[variavel]
        raise KeyError(f"Variável {variavel} não encontrada")
    
    def obter_valor_data(self, variavel: str, data: str) -> float:
        """Retorna valor de uma variável em data específica."""
        try:
            data_dt = pd.to_datetime(data)
            # Encontrar data mais próxima
            idx = self.dataframe.index.get_indexer([data_dt], method='nearest')[0]
            return self.dataframe.iloc[idx][variavel]
        except:
            return PARAMETROS_MACRO_BRASIL[variavel]['media']
    
    def calcular_estatisticas(self) -> pd.DataFrame:
        """Calcula estatísticas descritivas das séries."""
        stats = self.dataframe.describe()
        stats.loc['cv'] = stats.loc['std'] / stats.loc['mean']
        return stats
    
    def adicionar_defasagens(self, variaveis: List[str] = None, 
                            lags: List[int] = [1, 3, 6, 12]) -> pd.DataFrame:
        """Adiciona colunas com defasagens das variáveis."""
        if variaveis is None:
            variaveis = self.dataframe.columns.tolist()
        
        df_lags = self.dataframe.copy()
        
        for var in variaveis:
            for lag in lags:
                df_lags[f"{var}_lag{lag}"] = df_lags[var].shift(lag)
        
        return df_lags
    
    def calcular_variacoes(self) -> pd.DataFrame:
        """Calcula variações mensais e anuais."""
        df_var = pd.DataFrame(index=self.dataframe.index)
        
        for col in self.dataframe.columns:
            df_var[f"{col}_var_m"] = self.dataframe[col].pct_change() * 100
            df_var[f"{col}_var_12m"] = self.dataframe[col].pct_change(12) * 100
        
        return df_var
    
    def exportar_csv(self, caminho: str = 'dados/series_macroeconomicas.csv') -> None:
        """Exporta séries para CSV."""
        self.dataframe.to_csv(caminho, sep=';', decimal=',')
        logger.info(f"Séries exportadas para {caminho}")

# =============================================================================
# CENÁRIOS ECONÔMICOS
# =============================================================================
class GeradorCenarios:
    """
    Gera cenários macroeconômicos para stress testing.
    """
    
    CENARIOS_PREDEFINIDOS = {
        'base': {
            'selic': 10.5,
            'ipca': 4.5,
            'pib_crescimento': 2.0,
            'desemprego': 8.0,
            'inadimplencia_pf': 5.0,
            'inadimplencia_pj': 2.5
        },
        'otimista': {
            'selic': 8.0,
            'ipca': 3.5,
            'pib_crescimento': 4.0,
            'desemprego': 6.0,
            'inadimplencia_pf': 3.5,
            'inadimplencia_pj': 1.8
        },
        'pessimista': {
            'selic': 13.0,
            'ipca': 7.0,
            'pib_crescimento': -1.0,
            'desemprego': 12.0,
            'inadimplencia_pf': 7.5,
            'inadimplencia_pj': 4.0
        },
        'crise_severa': {
            'selic': 14.5,
            'ipca': 10.0,
            'pib_crescimento': -4.0,
            'desemprego': 15.0,
            'inadimplencia_pf': 10.0,
            'inadimplencia_pj': 6.0
        }
    }
    
    def __init__(self):
        pass
    
    def obter_cenario(self, nome: str) -> Dict[str, float]:
        """Retorna um cenário predefinido."""
        if nome in self.CENARIOS_PREDEFINIDOS:
            return self.CENARIOS_PREDEFINIDOS[nome]
        raise KeyError(f"Cenário {nome} não encontrado")
    
    def criar_cenario_custom(self, base: str = 'base', 
                            ajustes: Dict[str, float] = None) -> Dict[str, float]:
        """Cria cenário customizado a partir de um base."""
        cenario = self.CENARIOS_PREDEFINIDOS[base].copy()
        
        if ajustes:
            for var, valor in ajustes.items():
                if var in cenario:
                    cenario[var] = valor
        
        return cenario
    
    def calcular_impacto_pd(self, cenario: Dict[str, float],
                           pd_base: float = 0.05) -> float:
        """
        Estima impacto do cenário na PD usando modelo simplificado.
        
        Modelo: PD_cenario = PD_base × (1 + β₁×Δdesemprego + β₂×Δselic + ...)
        """
        cenario_base = self.CENARIOS_PREDEFINIDOS['base']
        
        # Sensibilidades estimadas
        betas = {
            'desemprego': 0.15,     # +15% PD para cada 1pp de desemprego
            'selic': 0.03,          # +3% PD para cada 1pp de selic
            'pib_crescimento': -0.08, # -8% PD para cada 1pp de PIB
            'ipca': 0.02            # +2% PD para cada 1pp de inflação
        }
        
        impacto_total = 0
        for var, beta in betas.items():
            delta = cenario.get(var, cenario_base[var]) - cenario_base[var]
            impacto_total += beta * delta
        
        pd_cenario = pd_base * (1 + impacto_total)
        return np.clip(pd_cenario, 0.001, 0.50)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do módulo de dados macroeconômicos."""
    
    # Gerar séries
    gerador = GeradorSeriesMacro(semente=42)
    df_macro = gerador.gerar_series('2020-01-01', '2025-12-31')
    
    print("="*60)
    print("SÉRIES MACROECONÔMICAS BRASIL (Sintéticas Calibradas)")
    print("="*60)
    print(f"\nPeríodo: {df_macro.index[0]} a {df_macro.index[-1]}")
    print(f"Observações: {len(df_macro)}")
    
    print("\n--- ESTATÍSTICAS ---")
    print(gerador.calcular_estatisticas().round(2))
    
    print("\n--- VALORES MAIS RECENTES ---")
    print(df_macro.tail(3))
    
    # Cenários
    print("\n--- CENÁRIOS ECONÔMICOS ---")
    gerador_cenarios = GeradorCenarios()
    
    for nome in ['base', 'otimista', 'pessimista', 'crise_severa']:
        cenario = gerador_cenarios.obter_cenario(nome)
        pd_impacto = gerador_cenarios.calcular_impacto_pd(cenario)
        print(f"{nome:15s}: PD estimada = {pd_impacto*100:.2f}%")
    
    # Exportar
    gerador.exportar_csv()

if __name__ == "__main__":
    main()

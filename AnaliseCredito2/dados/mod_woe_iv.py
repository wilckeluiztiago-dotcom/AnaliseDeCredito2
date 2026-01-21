# -*- coding: utf-8 -*-
"""
Módulo: mod_woe_iv.py
Descrição: Cálculo de Weight of Evidence (WOE) e Information Value (IV) para
           seleção e transformação de variáveis em modelos de credit scoring.
           
           Fórmulas:
           WOE = ln(% Bons / % Maus)
           IV = Σ (% Bons - % Maus) × WOE
           
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Dict, List, Tuple, Optional
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTES
# =============================================================================
LIMITES_IV = {
    'sem_poder': (0, 0.02),
    'fraco': (0.02, 0.1),
    'medio': (0.1, 0.3),
    'forte': (0.3, 0.5),
    'muito_forte': (0.5, float('inf'))
}

# =============================================================================
# CALCULADOR WOE/IV
# =============================================================================
class CalculadorWOE(BaseEstimator, TransformerMixin):
    """
    Calcula Weight of Evidence (WOE) e Information Value (IV).
    
    Weight of Evidence (WOE):
    WOE_i = ln(Dist_Bons_i / Dist_Maus_i)
    
    Onde:
    - Dist_Bons_i = (Nº Bons no bin i) / (Total Bons)
    - Dist_Maus_i = (Nº Maus no bin i) / (Total Maus)
    
    Information Value (IV):
    IV = Σ (Dist_Bons_i - Dist_Maus_i) × WOE_i
    
    Interpretação do IV:
    - < 0.02: Sem poder preditivo
    - 0.02 - 0.1: Poder fraco
    - 0.1 - 0.3: Poder médio
    - 0.3 - 0.5: Poder forte
    - > 0.5: Poder muito forte (verificar overfitting)
    """
    
    def __init__(self, epsilon: float = 0.0001, min_samples_bin: int = 50):
        """
        Args:
            epsilon: Valor mínimo para evitar divisão por zero
            min_samples_bin: Mínimo de amostras por bin
        """
        self.epsilon = epsilon
        self.min_samples_bin = min_samples_bin
        self.woe_mappings: Dict[str, Dict] = {}
        self.iv_values: Dict[str, float] = {}
        self.tabelas_woe: Dict[str, pd.DataFrame] = {}
        self.target_col: str = ""
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Calcula WOE e IV para todas as variáveis.
        
        Args:
            X: DataFrame com variáveis (preferencialmente já binned)
            y: Série target (0=Bom, 1=Mau)
        """
        logger.info("Calculando WOE e IV...")
        
        total_bons = (y == 0).sum()
        total_maus = (y == 1).sum()
        
        if total_maus == 0 or total_bons == 0:
            raise ValueError("Target deve ter ambas as classes (0 e 1)")
        
        for col in X.columns:
            try:
                tabela = self._calcular_woe_coluna(X[col], y, total_bons, total_maus)
                
                if tabela is not None:
                    self.tabelas_woe[col] = tabela
                    self.woe_mappings[col] = tabela.set_index('categoria')['woe'].to_dict()
                    self.iv_values[col] = tabela['iv_parcial'].sum()
                    
            except Exception as e:
                logger.warning(f"Erro ao calcular WOE para {col}: {e}")
        
        # Ordenar por IV
        self.iv_values = dict(sorted(self.iv_values.items(), 
                                     key=lambda x: x[1], reverse=True))
        
        logger.info(f"WOE calculado para {len(self.woe_mappings)} variáveis")
        return self
    
    def _calcular_woe_coluna(self, coluna: pd.Series, y: pd.Series,
                             total_bons: int, total_maus: int) -> pd.DataFrame:
        """Calcula WOE para uma coluna específica."""
        
        # Agrupar por categoria/bin
        df_temp = pd.DataFrame({'var': coluna, 'target': y})
        
        grouped = df_temp.groupby('var').agg(
            total=('target', 'count'),
            maus=('target', 'sum')
        ).reset_index()
        
        grouped['bons'] = grouped['total'] - grouped['maus']
        
        # Aplicar suavização (Laplace smoothing)
        grouped['bons'] = grouped['bons'].replace(0, self.epsilon)
        grouped['maus'] = grouped['maus'].replace(0, self.epsilon)
        
        # Calcular distribuições
        grouped['dist_bons'] = grouped['bons'] / total_bons
        grouped['dist_maus'] = grouped['maus'] / total_maus
        
        # Calcular WOE
        grouped['woe'] = np.log(grouped['dist_bons'] / grouped['dist_maus'])
        
        # Calcular IV parcial
        grouped['iv_parcial'] = (grouped['dist_bons'] - grouped['dist_maus']) * grouped['woe']
        
        # Taxa de evento
        grouped['taxa_evento'] = grouped['maus'] / grouped['total']
        
        # Renomear coluna
        grouped = grouped.rename(columns={'var': 'categoria'})
        
        return grouped
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Substitui valores pelos WOE correspondentes."""
        X_woe = X.copy()
        
        for col in X.columns:
            if col in self.woe_mappings:
                # Valor default para categorias não vistas
                media_woe = np.mean(list(self.woe_mappings[col].values()))
                X_woe[f"{col}_woe"] = X_woe[col].map(self.woe_mappings[col]).fillna(media_woe)
        
        return X_woe
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Ajusta e transforma em uma chamada."""
        self.fit(X, y)
        return self.transform(X)
    
    def obter_ranking_iv(self) -> pd.DataFrame:
        """Retorna ranking de variáveis por IV."""
        ranking = pd.DataFrame({
            'variavel': list(self.iv_values.keys()),
            'iv': list(self.iv_values.values())
        })
        
        # Classificar poder preditivo
        def classificar_iv(iv):
            for categoria, (lim_inf, lim_sup) in LIMITES_IV.items():
                if lim_inf <= iv < lim_sup:
                    return categoria
            return 'desconhecido'
        
        ranking['classificacao'] = ranking['iv'].apply(classificar_iv)
        ranking = ranking.sort_values('iv', ascending=False)
        
        return ranking
    
    def selecionar_variaveis(self, iv_minimo: float = 0.02) -> List[str]:
        """Retorna lista de variáveis com IV acima do mínimo."""
        return [var for var, iv in self.iv_values.items() if iv >= iv_minimo]
    
    def plotar_woe(self, coluna: str, salvar: bool = False, 
                   caminho: str = None) -> None:
        """Plota gráfico de WOE para uma variável."""
        if coluna not in self.tabelas_woe:
            logger.warning(f"WOE não calculado para {coluna}")
            return
        
        tabela = self.tabelas_woe[coluna]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Gráfico de WOE
        cores = ['green' if w >= 0 else 'red' for w in tabela['woe']]
        ax1.barh(tabela['categoria'].astype(str), tabela['woe'], color=cores)
        ax1.axvline(x=0, color='black', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Weight of Evidence (WOE)')
        ax1.set_title(f'WOE por Categoria - {coluna}\nIV = {self.iv_values[coluna]:.4f}')
        ax1.grid(axis='x', alpha=0.3)
        
        # Gráfico de Taxa de Evento
        ax2.barh(tabela['categoria'].astype(str), tabela['taxa_evento'], color='steelblue')
        ax2.set_xlabel('Taxa de Evento (% Maus)')
        ax2.set_title(f'Taxa de Default por Categoria - {coluna}')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if salvar and caminho:
            plt.savefig(caminho, dpi=300, bbox_inches='tight')
            logger.info(f"Gráfico salvo em {caminho}")
        
        plt.close()
    
    def gerar_relatorio(self) -> str:
        """Gera relatório textual do WOE/IV."""
        linhas = []
        linhas.append("="*60)
        linhas.append("RELATÓRIO DE WEIGHT OF EVIDENCE (WOE) E INFORMATION VALUE (IV)")
        linhas.append("="*60)
        linhas.append(f"\nTotal de variáveis analisadas: {len(self.iv_values)}")
        
        ranking = self.obter_ranking_iv()
        
        linhas.append("\n--- RANKING POR INFORMATION VALUE ---")
        for _, row in ranking.iterrows():
            linhas.append(f"{row['variavel']:40s} IV={row['iv']:.4f} ({row['classificacao']})")
        
        # Resumo por classificação
        linhas.append("\n--- RESUMO POR CLASSIFICAÇÃO ---")
        for classificacao in ranking['classificacao'].unique():
            count = (ranking['classificacao'] == classificacao).sum()
            linhas.append(f"{classificacao}: {count} variáveis")
        
        return "\n".join(linhas)

# =============================================================================
# TRANSFORMADOR WOE PARA PIPELINE SKLEARN
# =============================================================================
class WOETransformer(BaseEstimator, TransformerMixin):
    """
    Versão simplificada do transformador WOE para uso em pipelines sklearn.
    """
    
    def __init__(self, iv_threshold: float = 0.02):
        self.iv_threshold = iv_threshold
        self.calculador = CalculadorWOE()
        self.variaveis_selecionadas: List[str] = []
    
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Ajusta o transformador."""
        self.calculador.fit(X, y)
        self.variaveis_selecionadas = self.calculador.selecionar_variaveis(self.iv_threshold)
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transforma e seleciona variáveis."""
        X_woe = self.calculador.transform(X)
        
        # Manter apenas colunas WOE das variáveis selecionadas
        colunas_woe = [f"{var}_woe" for var in self.variaveis_selecionadas 
                      if f"{var}_woe" in X_woe.columns]
        
        return X_woe[colunas_woe]

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Demonstração do cálculo de WOE/IV."""
    np.random.seed(42)
    n = 5000
    
    # Criar dados de exemplo
    df = pd.DataFrame({
        'idade_bin': pd.cut(np.random.normal(40, 15, n), 
                           bins=[0, 25, 35, 45, 55, 100],
                           labels=['<25', '25-35', '35-45', '45-55', '>55']),
        'renda_bin': pd.cut(np.random.lognormal(8, 0.5, n),
                           bins=[0, 2000, 5000, 10000, 20000, np.inf],
                           labels=['Baixa', 'Media-Baixa', 'Media', 'Media-Alta', 'Alta']),
        'score_bin': pd.cut(np.random.beta(5, 3, n) * 600 + 300,
                           bins=[0, 400, 500, 600, 700, 1000],
                           labels=['Muito Ruim', 'Ruim', 'Regular', 'Bom', 'Excelente']),
        'tipo_cliente': np.random.choice(['PF', 'PJ'], n, p=[0.75, 0.25]),
        'variavel_ruim': np.random.choice(['A', 'B', 'C'], n)  # Sem poder preditivo
    })
    
    # Target correlacionado com score
    prob_default = 0.3 - (df['score_bin'].cat.codes / 4) * 0.25
    y = (np.random.random(n) < prob_default).astype(int)
    
    print(f"Taxa de default: {y.mean()*100:.2f}%")
    
    # Calcular WOE/IV
    calculador = CalculadorWOE()
    df_woe = calculador.fit_transform(df, pd.Series(y))
    
    # Exibir relatório
    print(calculador.gerar_relatorio())
    
    # Ranking
    print("\n--- RANKING IV ---")
    print(calculador.obter_ranking_iv())
    
    # Variáveis selecionadas
    print(f"\nVariáveis selecionadas (IV >= 0.02): {calculador.selecionar_variaveis()}")

if __name__ == "__main__":
    main()

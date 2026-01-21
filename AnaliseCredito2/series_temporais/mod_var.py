# -*- coding: utf-8 -*-
"""
Módulo: mod_var.py
Descrição: Modelagem de Vetores Autorregressivos (VAR) para análise multivariada.
           Útil para relacionar variáveis macroeconômicas e risco de crédito.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Union
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests
import logging

logger = logging.getLogger(__name__)

class ModeloVAR:
    """
    Classe para análise multivariada via VAR (Vector Autoregression).
    """
    
    def __init__(self, dados: pd.DataFrame):
        """
        Args:
            dados: DataFrame com as séries temporais (colunas = variáveis)
                   Deve estar estacionário para resultados válidos!
        """
        self.dados = dados.dropna()
        self.modelo = None
        self.resultados = None
        self.lags_otimos = None
        
    def selecionar_ordem(self, max_lags: int = 10) -> int:
        """
        Seleciona a ordem do lag baseada no AIC.
        """
        self.modelo = VAR(self.dados)
        selecao = self.modelo.select_order(max_lags)
        self.lags_otimos = selecao.aic
        logger.info(f"Ordem ótima selecionada (AIC): {self.lags_otimos}")
        return self.lags_otimos
    
    def ajustar(self, lags: int = None):
        """
        Ajusta o modelo VAR.
        """
        if self.modelo is None:
            self.modelo = VAR(self.dados)
            
        if lags is None:
            if self.lags_otimos is None:
                self.selecionar_ordem()
            lags = self.lags_otimos
            
        self.resultados = self.modelo.fit(lags)
        logger.info(f"Modelo VAR ajustado com {lags} lags.")
        
    def previsao(self, passos: int = 12) -> pd.DataFrame:
        """
        Realiza previsões futuras.
        """
        if self.resultados is None:
            raise ValueError("Modelo não ajustado.")
            
        lag_order = self.resultados.k_ar
        entrada = self.dados.values[-lag_order:]
        
        pred = self.resultados.forecast(y=entrada, steps=passos)
        
        df_pred = pd.DataFrame(pred, index=pd.date_range(
            start=self.dados.index[-1] + pd.Timedelta(days=30), # Aproximado mensal
            periods=passos, 
            freq='M'
        ), columns=self.dados.columns)
        
        return df_pred
    
    def teste_causalidade_granger(self, causadora: str, causada: str, max_lags: int = 4) -> Dict:
        """
        Testa se a variável 'causadora' Granger-causa a 'causada'.
        H0: X não Granger-causa Y.
        """
        d = self.dados[[causada, causadora]] # Ordem importa: [y, x]
        res = grangercausalitytests(d, maxlag=[max_lags], verbose=False)
        
        # Pegar p-valor do teste F para o max_lag especificado
        p_valor = res[max_lags][0]['ssr_ftest'][1]
        
        return {
            'causadora': causadora,
            'causada': causada,
            'lag': max_lags,
            'p_valor': p_valor,
            'conclusao': 'Rejeita H0 (Existe Causalidade)' if p_valor < 0.05 else 'Não Rejeita H0'
        }
    
    def impulso_resposta(self, periodos: int = 10, plotar: bool = False):
        """
        Análise de Impulso-Resposta (IRF).
        Mostra como um choque em uma variável afeta as outras.
        """
        if self.resultados is None:
            raise ValueError("Modelo não ajustado.")
            
        irf = self.resultados.irf(periodos)
        
        if plotar:
            plt.figure(figsize=(10, 10))
            irf.plot(orth=True)
            plt.show()
            
        return irf

if __name__ == "__main__":
    # Teste
    np.random.seed(42)
    df = pd.DataFrame({
        'PIB': np.random.randn(100).cumsum(),
        'Juros': np.random.randn(100).cumsum()
    }, index=pd.date_range('2015-01-01', periods=100, freq='M'))
    
    var = ModeloVAR(df)
    var.ajustar(lags=2)
    print("Previsão:")
    print(var.previsao(3))
    print("\nTeste Granger (Juros -> PIB):")
    print(var.teste_causalidade_granger('Juros', 'PIB', max_lags=2))

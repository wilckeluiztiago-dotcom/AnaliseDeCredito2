# -*- coding: utf-8 -*-
"""
Módulo: mod_testes_estacionariedade.py
Descrição: Implementação de testes de estacionariedade (ADF, KPSS, PP) para
           validação de séries temporais financeiras.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Union, Optional
from statsmodels.tsa.stattools import adfuller, kpss
import logging
import warnings

# Configuração de Logs
logger = logging.getLogger(__name__)

class TestadorEstacionariedade:
    """
    Classe para execução de bateria de testes de estacionariedade.
    
    Testes disponíveis:
    1. Augmented Dickey-Fuller (ADF)
       H0: A série tem raiz unitária (não estacionária)
       H1: A série é estacionária
    
    2. Kwiatkowski-Phillips-Schmidt-Shin (KPSS)
       H0: A série é estacionária de tendência
       H1: A série tem raiz unitária
    """
    
    def __init__(self, serie: Union[pd.Series, np.ndarray]):
        """
        Inicializa com a série temporal.
        
        Args:
           serie: Série temporal unidimensional
        """
        if isinstance(serie, np.ndarray):
            self.serie = pd.Series(serie)
        else:
            self.serie = serie
            
        # Remover NaNs
        if self.serie.isna().any():
            logger.warning("Série contém NaNs. Removendo para testes.")
            self.serie = self.serie.dropna()

    def executar_teste_adf(self, significancia: float = 0.05) -> Dict:
        """
        Executa o teste ADF (Augmented Dickey-Fuller).
        
        Args:
            significancia: Nível de significância (padrão 0.05)
            
        Returns:
            Dicionário com estatísticas e conclusão.
        """
        try:
            resultado = adfuller(self.serie, autolag='AIC')
            
            p_valor = resultado[1]
            estatistica = resultado[0]
            valores_criticos = resultado[4]
            
            is_estacionaria = p_valor < significancia
            
            conclusao = "ESTACIONÁRIA" if is_estacionaria else "NÃO ESTACIONÁRIA"
            
            return {
                'teste': 'ADF',
                'estatistica_teste': estatistica,
                'p_valor': p_valor,
                'lags_usados': resultado[2],
                'n_observacoes': resultado[3],
                'valores_criticos': valores_criticos,
                'conclusao': conclusao,
                'is_estacionaria': is_estacionaria
            }
            
        except Exception as e:
            logger.error(f"Erro no teste ADF: {e}")
            return {'erro': str(e)}

    def executar_teste_kpss(self, significancia: float = 0.05, regression: str = 'c') -> Dict:
        """
        Executa o teste KPSS.
        
        Args:
            significancia: Nível de significância
            regression: 'c' (constante) ou 'ct' (constante e tendência)
            
        Returns:
            Dicionário com estatísticas e conclusão.
        """
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                estatistica, p_valor, lags, valores_criticos = kpss(self.serie, regression=regression, nlags='auto')
            
            # No KPSS, H0 é Estacionariedade. Se p < sig, rejeita H0 -> Não Estacionária.
            is_estacionaria = p_valor >= significancia
            
            conclusao = "ESTACIONÁRIA" if is_estacionaria else "NÃO ESTACIONÁRIA"
            
            return {
                'teste': 'KPSS',
                'estatistica_teste': estatistica,
                'p_valor': p_valor,
                'lags_usados': lags,
                'valores_criticos': valores_criticos,
                'conclusao': conclusao,
                'is_estacionaria': is_estacionaria
            }
            
        except Exception as e:
            logger.error(f"Erro no teste KPSS: {e}")
            return {'erro': str(e)}

    def diagnostico_completo(self) -> pd.DataFrame:
        """
        Executa ambos os testes e retorna um DataFrame comparativo.
        Ideal para decisão robusta sobre diferenciação.
        """
        adf = self.executar_teste_adf()
        kpss_res = self.executar_teste_kpss()
        
        dados = [
            {
                'Teste': 'ADF',
                'H0': 'Não Estacionária',
                'P-Valor': adf.get('p_valor', np.nan),
                'Estatistica': adf.get('estatistica_teste', np.nan),
                'Resultado': adf.get('conclusao', 'Erro')
            },
            {
                'Teste': 'KPSS',
                'H0': 'Estacionária',
                'P-Valor': kpss_res.get('p_valor', np.nan),
                'Estatistica': kpss_res.get('estatistica_teste', np.nan),
                'Resultado': kpss_res.get('conclusao', 'Erro')
            }
        ]
        
        return pd.DataFrame(dados)

    def sugerir_diferenciacao(self) -> int:
        """
        Sugere o número de diferenciações (d) necessárias (0, 1 ou 2).
        Baseado em testes sequenciais.
        """
        # Teste na série original
        if self.executar_teste_adf()['is_estacionaria']:
            return 0
        
        # Teste na 1ª diferença
        diff1 = self.serie.diff().dropna()
        testador_d1 = TestadorEstacionariedade(diff1)
        if testador_d1.executar_teste_adf()['is_estacionaria']:
            return 1
            
        # Teste na 2ª diferença
        diff2 = diff1.diff().dropna()
        testador_d2 = TestadorEstacionariedade(diff2)
        if testador_d2.executar_teste_adf()['is_estacionaria']:
            return 2
            
        # Se nem assim ficar estacionária, alerta
        logger.warning("Série não estacionária mesmo após 2 diferenças.")
        return 2

if __name__ == "__main__":
    # Teste simples
    np.random.seed(42)
    # Série Random Walk (Não Estacionária)
    rw = np.cumsum(np.random.randn(100))
    # Ruído Branco (Estacionária)
    wn = np.random.randn(100)
    
    print("--- Teste Random Walk ---")
    testador = TestadorEstacionariedade(rw)
    print(testador.diagnostico_completo())
    print(f"Sugestão d: {testador.sugerir_diferenciacao()}")
    
    print("\n--- Teste White Noise ---")
    testador2 = TestadorEstacionariedade(wn)
    print(testador2.diagnostico_completo())
    print(f"Sugestão d: {testador2.sugerir_diferenciacao()}")

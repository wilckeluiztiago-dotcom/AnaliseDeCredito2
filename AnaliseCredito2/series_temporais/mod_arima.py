# -*- coding: utf-8 -*-
"""
Módulo: mod_arima.py
Descrição: Wrapper para modelos ARIMA/SARIMA com otimização automática de parâmetros.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Optional, List
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error
import itertools
import matplotlib.pyplot as plt
import logging
import warnings

logger = logging.getLogger(__name__)

class ModeloARIMA:
    """
    Classe para modelagem ARIMA/SARIMA.
    Inclui:
    - Otimização de hiperparâmetros (Grid Search baseada em AIC)
    - Ajuste de modelo
    - Previsão fora da amostra
    - Análise de resíduos
    """
    
    def __init__(self, serie: pd.Series):
        """
        Args:
            serie: Série temporal (index deve ser datetime ou ordenado)
        """
        self.serie = serie
        self.modelo_ajustado = None
        self.melhor_ordem = None
        self.melhor_sazonal = None
        
    def otimizar_parametros(self, p_range=range(0, 4), d_range=range(0, 2), 
                           q_range=range(0, 4), seasonal: bool = False, m: int = 12) -> Dict:
        """
        Realiza Grid Search para encontrar melhores parâmetros (p,d,q).
        Minimiza o AIC.
        
        Args:
            seasonal: Se True, busca também P,D,Q (SARIMA) - Computacionalmente caro!
            m: Variação sazonal (ex: 12 para mensal)
        """
        logger.info("Iniciando otimização de parâmetros ARIMA...")
        
        melhor_aic = float('inf')
        melhor_param = None
        melhor_seasonal = None
        
        # Gerar combinações
        pdq = list(itertools.product(p_range, d_range, q_range))
        
        seasonal_pdq = [(0, 0, 0, 0)]
        if seasonal:
            # Grid reduzido para sazonal para não explodir
            seasonal_pdq = list(itertools.product(range(0, 2), range(0, 2), range(0, 2), [m]))
        
        for param in pdq:
            for param_seasonal in seasonal_pdq:
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore")
                        
                        modelo = ARIMA(self.serie, order=param, 
                                     seasonal_order=param_seasonal,
                                     enforce_stationarity=False,
                                     enforce_invertibility=False)
                        
                        resultado = modelo.fit()
                        
                        if resultado.aic < melhor_aic:
                            melhor_aic = resultado.aic
                            melhor_param = param
                            melhor_seasonal = param_seasonal
                            
                except Exception:
                    continue
        
        self.melhor_ordem = melhor_param
        self.melhor_sazonal = melhor_seasonal
        
        logger.info(f"Melhor modelo encontrado: ARIMA{melhor_param}x{melhor_seasonal} - AIC:{melhor_aic:.2f}")
        
        return {
            'order': melhor_param,
            'seasonal_order': melhor_seasonal,
            'aic': melhor_aic
        }
    
    def ajustar(self, ordem: Tuple[int,int,int] = None, 
                ordem_sazonal: Tuple[int,int,int,int] = (0,0,0,0)):
        """
        Ajusta o modelo com parâmetros manuais ou os melhores encontrados.
        """
        if ordem is None:
            if self.melhor_ordem is None:
                raise ValueError("Execute otimizar_parametros() primeiro ou forneça 'ordem'.")
            ordem = self.melhor_ordem
            ordem_sazonal = self.melhor_sazonal
            
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.modelo = ARIMA(self.serie, order=ordem, seasonal_order=ordem_sazonal)
            self.modelo_ajustado = self.modelo.fit()
            
        logger.info(f"Modelo ajustado. AIC: {self.modelo_ajustado.aic:.2f}")
        
    def prever(self, passos: int = 12) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Gera previsões futuras.
        
        Returns:
            previsao_media, intervalo_confianca
        """
        if self.modelo_ajustado is None:
            raise ValueError("Modelo não ajustado.")
            
        resultado_previsao = self.modelo_ajustado.get_forecast(steps=passos)
        previsao_media = resultado_previsao.predicted_mean
        intervalo_confianca = resultado_previsao.conf_int()
        
        return previsao_media, intervalo_confianca
    
    def diagnostico_residuos(self) -> Dict:
        """
        Analisa os resíduos do modelo.
        """
        if self.modelo_ajustado is None:
            return {}
            
        residuos = self.modelo_ajustado.resid
        
        # Teste Ljung-Box para autocorrelação nos resíduos
        lb_teste = self.modelo_ajustado.test_serial_correlation(method='ljungbox')
        # Pega o p-valor do lag 10 (ou aproximado)
        try:
            p_val_lb = lb_teste[0, 1] if isinstance(lb_teste, np.ndarray) else lb_teste[1][-1] 
        except:
            p_val_lb = np.nan

        mse = np.mean(residuos**2)
        mae = np.mean(np.abs(residuos))
        
        print("\n--- Diagnóstico dos Resíduos ---")
        print(f"MSE: {mse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"Ljung-Box p-valor: {p_val_lb:.4f} (H0: Não há autocorrelação)")
        
        return {
            'residuos': residuos,
            'mse': mse,
            'mae': mae,
            'lb_pvalor': p_val_lb
        }
    
    def plotar_previsao(self, passos: int = 12, titulo: str = "Previsão ARIMA"):
        """Plot simples da previsão."""
        if self.modelo_ajustado is None:
            return
            
        media, ic = self.prever(passos)
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.serie, label='Histórico')
        plt.plot(media, label='Previsão', color='red')
        plt.fill_between(ic.index, ic.iloc[:, 0], ic.iloc[:, 1], color='pink', alpha=0.3)
        plt.title(titulo)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

if __name__ == "__main__":
    # Teste
    np.random.seed(42)
    # Série AR(1)
    dados = [0]
    for _ in range(100):
        dados.append(0.8 * dados[-1] + np.random.randn())
    ts = pd.Series(dados, index=pd.date_range('2020-01-01', periods=101, freq='M'))
    
    arima = ModeloARIMA(ts)
    arima.otimizar_parametros(p_range=[0,1,2], d_range=[0,1], q_range=[0,1])
    arima.ajustar()
    arima.diagnostico_residuos()
    print("Previsão (3 passos):")
    print(arima.prever(3)[0])

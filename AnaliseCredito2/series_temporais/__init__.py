# -*- coding: utf-8 -*-
"""
Pacote: series_temporais
Descrição: Módulos para análise e modelagem de séries temporais financeiras.
           Inclui testes de estacionariedade, modelos ARIMA, GARCH, e VAR.
"""

from .mod_testes_estacionariedade import TestadorEstacionariedade
from .mod_arima import ModeloARIMA
from .mod_garch import ModeloGARCH
from .mod_var import ModeloVAR

__all__ = [
    'TestadorEstacionariedade',
    'ModeloARIMA',
    'ModeloGARCH',
    'ModeloVAR'
]

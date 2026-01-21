# -*- coding: utf-8 -*-
"""
Módulo: mod_configuracao.py
Descrição: Configurações globais, constantes, hiperparâmetros e paths do sistema SAAC-BR.
           Centraliza todos os parâmetros do modelo para facilitar calibração e manutenção.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import numpy as np

# =============================================================================
# CONFIGURAÇÃO DE LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# =============================================================================
# PATHS DO SISTEMA
# =============================================================================
DIRETORIO_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRETORIO_DADOS = os.path.join(DIRETORIO_BASE, 'dados')
DIRETORIO_GRAFICOS = os.path.join(DIRETORIO_BASE, 'graficos')
DIRETORIO_RESULTADOS = os.path.join(DIRETORIO_BASE, 'resultados')
DIRETORIO_MODELOS = os.path.join(DIRETORIO_BASE, 'modelos_salvos')

# Criar diretórios se não existirem
for diretorio in [DIRETORIO_GRAFICOS, DIRETORIO_RESULTADOS, DIRETORIO_MODELOS]:
    os.makedirs(diretorio, exist_ok=True)

# =============================================================================
# CONSTANTES DO MODELO DE CRÉDITO
# =============================================================================
class TipoCliente(Enum):
    """Tipos de cliente no sistema."""
    PESSOA_FISICA = 'PF'
    PESSOA_JURIDICA = 'PJ'

class RatingCredito(Enum):
    """Escala de rating de crédito (similar S&P)."""
    AAA = 1
    AA = 2
    A = 3
    BBB = 4
    BB = 5
    B = 6
    CCC = 7
    CC = 8
    C = 9
    D = 10  # Default

# =============================================================================
# PARÂMETROS DE CALIBRAÇÃO BRASIL (DADOS BACEN/IBGE)
# =============================================================================
@dataclass
class ParametrosBrasil:
    """Parâmetros macroeconômicos calibrados para Brasil (dados reais BACEN/IBGE)."""
    
    # Taxas de Juros (% a.a.) - Janeiro 2026
    taxa_selic: float = 12.25
    taxa_selic_historica_media: float = 10.50
    spread_credito_pf: float = 28.5  # Spread médio PF
    spread_credito_pj: float = 8.2   # Spread médio PJ
    
    # Inadimplência (% carteira) - SFN
    inadimplencia_media_pf: float = 5.8
    inadimplencia_media_pj: float = 2.4
    inadimplencia_total_sfn: float = 3.2
    
    # Inflação e PIB
    ipca_12m: float = 4.5
    pib_crescimento: float = 2.1
    taxa_desemprego: float = 7.8
    
    # LGD e EAD médios observados
    lgd_media_garantido: float = 0.35
    lgd_media_sem_garantia: float = 0.65
    ccf_medio_cheque_especial: float = 0.85
    ccf_medio_cartao: float = 0.75

# =============================================================================
# PARÂMETROS DOS MODELOS ESTATÍSTICOS
# =============================================================================
@dataclass
class ParametrosModeloPD:
    """Hiperparâmetros do modelo de Probabilidade de Default."""
    regularizacao: str = 'l2'
    forca_regularizacao: float = 1.0
    solver: str = 'lbfgs'
    max_iteracoes: int = 1000
    tolerancia: float = 1e-6
    balanceamento_classes: bool = True
    bootstrap_iteracoes: int = 100
    nivel_confianca: float = 0.95
    ponto_corte_otimo: bool = True

@dataclass
class ParametrosModeloLGD:
    """Hiperparâmetros do modelo de Loss Given Default (Beta Inflacionada)."""
    epsilon_zero_um: float = 1e-4  # Para evitar 0 e 1 exatos
    regularizacao_logit: float = 1.0
    max_iteracoes_beta: int = 200
    usar_zoib: bool = True  # Zero-One Inflated Beta

@dataclass
class ParametrosModeloEAD:
    """Hiperparâmetros do modelo de Exposure at Default (GLM Gamma)."""
    familia: str = 'gamma'
    link: str = 'log'
    max_iteracoes: int = 100
    escala: str = 'X2'  # Pearson Chi2 para dispersão

# =============================================================================
# PARÂMETROS SÉRIES TEMPORAIS
# =============================================================================
@dataclass
class ParametrosSeriesTemporais:
    """Configurações para modelos de séries temporais."""
    # ARIMA
    arima_max_p: int = 5
    arima_max_d: int = 2
    arima_max_q: int = 5
    criterio_selecao: str = 'aic'
    
    # GARCH
    garch_p: int = 1
    garch_q: int = 1
    distribuicao_garch: str = 't'  # t-Student para caudas pesadas
    
    # VAR
    var_max_lags: int = 8
    
    # Decomposição
    periodo_sazonal: int = 12  # Mensal
    metodo_decomposicao: str = 'stl'

# =============================================================================
# PARÂMETROS SDEs (EQUAÇÕES DIFERENCIAIS ESTOCÁSTICAS)
# =============================================================================
@dataclass
class ParametrosSDE:
    """Parâmetros para modelos de SDEs."""
    
    # Monte Carlo
    numero_simulacoes: int = 10000
    passos_discretizacao: int = 252  # Dias úteis/ano
    semente_aleatoria: int = 42
    
    # Vasicek: dr = κ(θ - r)dt + σdW
    vasicek_kappa: float = 0.3      # Velocidade reversão à média
    vasicek_theta: float = 0.10     # Média de longo prazo (10%)
    vasicek_sigma: float = 0.02     # Volatilidade
    
    # CIR: dr = κ(θ - r)dt + σ√r dW
    cir_kappa: float = 0.5
    cir_theta: float = 0.08
    cir_sigma: float = 0.10
    
    # Merton Jump Diffusion
    merton_lambda: float = 0.1      # Intensidade de saltos
    merton_mu_j: float = -0.05      # Média do salto
    merton_sigma_j: float = 0.10    # Vol do salto
    
    # Heston (Volatilidade Estocástica)
    heston_v0: float = 0.04         # Vol inicial
    heston_kappa: float = 2.0       # Reversão vol
    heston_theta: float = 0.04      # Vol longo prazo
    heston_xi: float = 0.3          # Vol of vol
    heston_rho: float = -0.7        # Correlação S-v
    
    # Ornstein-Uhlenbeck
    ou_mu: float = 0.0              # Média
    ou_theta: float = 0.5           # Reversão
    ou_sigma: float = 0.1           # Volatilidade

# =============================================================================
# PARÂMETROS DE RISCO E CAPITAL
# =============================================================================
@dataclass
class ParametrosRisco:
    """Parâmetros para cálculo de risco e capital regulatório."""
    nivel_confianca_var: float = 0.99
    nivel_confianca_regulatorio: float = 0.999
    horizonte_dias: int = 252
    
    # Basileia III
    correlacao_minima_varejo: float = 0.03
    correlacao_maxima_varejo: float = 0.16
    correlacao_minima_corporate: float = 0.12
    correlacao_maxima_corporate: float = 0.24
    
    # Stress Testing
    cenario_leve_z: float = -0.5
    cenario_moderado_z: float = -1.5
    cenario_severo_z: float = -2.5
    cenario_catastrofico_z: float = -3.5
    
    # RAROC
    taxa_livre_risco: float = 0.1225  # SELIC
    hurdle_rate: float = 0.15

# =============================================================================
# GEOGRAFIA BRASIL (PARA DADOS SINTÉTICOS)
# =============================================================================
REGIOES_BRASIL: Dict[str, float] = {
    'Sudeste': 0.42,
    'Sul': 0.22,
    'Nordeste': 0.18,
    'Centro-Oeste': 0.10,
    'Norte': 0.08
}

ESTADOS_POR_REGIAO: Dict[str, List[str]] = {
    'Sudeste': ['SP', 'RJ', 'MG', 'ES'],
    'Sul': ['PR', 'SC', 'RS'],
    'Nordeste': ['BA', 'PE', 'CE', 'MA', 'PB', 'RN', 'AL', 'SE', 'PI'],
    'Centro-Oeste': ['GO', 'MT', 'MS', 'DF'],
    'Norte': ['AM', 'PA', 'RO', 'AC', 'AP', 'RR', 'TO']
}

SETORES_ECONOMICOS: Dict[str, float] = {
    'Agronegócio': 0.22,
    'Serviços': 0.35,
    'Indústria': 0.18,
    'Comércio': 0.20,
    'Tecnologia': 0.05
}

# =============================================================================
# MATRIZ DE TRANSIÇÃO DE RATING (EXEMPLO CALIBRADO)
# =============================================================================
# Probabilidades de migração anual (linha = origem, coluna = destino)
MATRIZ_TRANSICAO_RATING: np.ndarray = np.array([
    # AAA    AA      A     BBB    BB      B    CCC     CC      C      D
    [0.920, 0.070, 0.006, 0.002, 0.001, 0.001, 0.000, 0.000, 0.000, 0.000],  # AAA
    [0.005, 0.910, 0.070, 0.010, 0.003, 0.001, 0.001, 0.000, 0.000, 0.000],  # AA
    [0.001, 0.020, 0.890, 0.070, 0.012, 0.005, 0.001, 0.001, 0.000, 0.000],  # A
    [0.000, 0.002, 0.040, 0.870, 0.060, 0.020, 0.005, 0.002, 0.001, 0.000],  # BBB
    [0.000, 0.001, 0.005, 0.060, 0.830, 0.070, 0.020, 0.010, 0.003, 0.001],  # BB
    [0.000, 0.000, 0.002, 0.010, 0.050, 0.800, 0.090, 0.030, 0.015, 0.003],  # B
    [0.000, 0.000, 0.001, 0.002, 0.010, 0.050, 0.750, 0.120, 0.050, 0.017],  # CCC
    [0.000, 0.000, 0.000, 0.001, 0.002, 0.010, 0.080, 0.650, 0.200, 0.057],  # CC
    [0.000, 0.000, 0.000, 0.000, 0.001, 0.005, 0.020, 0.100, 0.500, 0.374],  # C
    [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.000],  # D (absorvente)
])

# =============================================================================
# INSTÂNCIAS GLOBAIS DE CONFIGURAÇÃO
# =============================================================================
config_brasil = ParametrosBrasil()
config_pd = ParametrosModeloPD()
config_lgd = ParametrosModeloLGD()
config_ead = ParametrosModeloEAD()
config_series = ParametrosSeriesTemporais()
config_sde = ParametrosSDE()
config_risco = ParametrosRisco()

# =============================================================================
# FUNÇÕES UTILITÁRIAS DE CONFIGURAÇÃO
# =============================================================================
def obter_caminho_grafico(nome_arquivo: str) -> str:
    """Retorna o caminho completo para salvar um gráfico."""
    if not nome_arquivo.endswith('.png'):
        nome_arquivo = f"{nome_arquivo}.png"
    return os.path.join(DIRETORIO_GRAFICOS, nome_arquivo)

def obter_caminho_resultado(nome_arquivo: str) -> str:
    """Retorna o caminho completo para salvar um resultado numérico."""
    return os.path.join(DIRETORIO_RESULTADOS, nome_arquivo)

def configurar_semente(semente: int = 42) -> None:
    """Configura semente aleatória para reprodutibilidade."""
    np.random.seed(semente)
    logger.info(f"Semente aleatória configurada: {semente}")

def exibir_configuracao() -> None:
    """Exibe configuração atual do sistema."""
    print("\n" + "="*60)
    print("CONFIGURAÇÃO DO SISTEMA SAAC-BR")
    print("="*60)
    print(f"Diretório Base: {DIRETORIO_BASE}")
    print(f"Taxa SELIC: {config_brasil.taxa_selic}%")
    print(f"Inadimplência SFN: {config_brasil.inadimplencia_total_sfn}%")
    print(f"Simulações Monte Carlo: {config_sde.numero_simulacoes}")
    print(f"Nível de Confiança VaR: {config_risco.nivel_confianca_var*100}%")
    print("="*60 + "\n")

if __name__ == "__main__":
    exibir_configuracao()

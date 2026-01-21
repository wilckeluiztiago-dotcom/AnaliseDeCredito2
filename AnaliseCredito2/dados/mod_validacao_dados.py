# -*- coding: utf-8 -*-
"""
Módulo: mod_validacao_dados.py
Descrição: Validação de integridade, esquema, tipos e qualidade dos dados de crédito.
           Implementa regras de negócio e verificações estatísticas.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# =============================================================================
# REGRAS DE VALIDAÇÃO
# =============================================================================
@dataclass
class RegraValidacao:
    """Define uma regra de validação."""
    nome: str
    coluna: str
    tipo_regra: str  # 'tipo', 'range', 'nulos', 'categorico', 'custom'
    parametros: Dict[str, Any] = field(default_factory=dict)
    obrigatoria: bool = True
    mensagem_erro: str = ""

# Esquema esperado da base de crédito
ESQUEMA_CREDITO: List[RegraValidacao] = [
    RegraValidacao('id_cliente_tipo', 'id_cliente', 'tipo', {'dtype': 'str'}),
    RegraValidacao('id_operacao_tipo', 'id_operacao', 'tipo', {'dtype': 'str'}),
    RegraValidacao('valor_positivo', 'valor_original', 'range', {'min': 0, 'max': 1e9}),
    RegraValidacao('prazo_valido', 'prazo_meses', 'range', {'min': 1, 'max': 600}),
    RegraValidacao('taxa_valida', 'taxa_juros_mensal', 'range', {'min': 0, 'max': 1}),
    RegraValidacao('score_range', 'score_credito', 'range', {'min': 0, 'max': 1000}),
    RegraValidacao('flag_boolean', 'flag_default_90d', 'tipo', {'dtype': 'bool'}),
    RegraValidacao('tipo_cliente_cat', 'tipo_cliente', 'categorico', 
                   {'valores': ['PF', 'PJ']}),
    RegraValidacao('saldo_nao_negativo', 'saldo_devedor', 'range', {'min': 0}),
    RegraValidacao('dias_atraso_nao_negativo', 'dias_atraso', 'range', {'min': 0}),
]

# =============================================================================
# VALIDADOR DE DADOS
# =============================================================================
class ValidadorDadosCredito:
    """
    Classe para validação completa de dados de crédito.
    Verifica esquema, tipos, valores e qualidade dos dados.
    """
    
    def __init__(self, regras: List[RegraValidacao] = None):
        """
        Inicializa o validador.
        
        Args:
            regras: Lista de regras de validação (usa padrão se None)
        """
        self.regras = regras or ESQUEMA_CREDITO
        self.erros: List[Dict] = []
        self.alertas: List[Dict] = []
        self.estatisticas: Dict[str, Any] = {}
    
    def validar_tipo(self, df: pd.DataFrame, coluna: str, dtype: str) -> bool:
        """Valida tipo de dados da coluna."""
        if coluna not in df.columns:
            return False
        
        if dtype == 'str':
            return df[coluna].dtype == object or str(df[coluna].dtype).startswith('str')
        elif dtype == 'int':
            return np.issubdtype(df[coluna].dtype, np.integer)
        elif dtype == 'float':
            return np.issubdtype(df[coluna].dtype, np.floating)
        elif dtype == 'bool':
            return df[coluna].dtype == bool or df[coluna].isin([0, 1, True, False]).all()
        elif dtype == 'datetime':
            return pd.api.types.is_datetime64_any_dtype(df[coluna])
        
        return True
    
    def validar_range(self, df: pd.DataFrame, coluna: str, 
                     min_val: float = None, max_val: float = None) -> Tuple[bool, int]:
        """
        Valida se valores estão dentro do intervalo permitido.
        
        Returns:
            Tuple[bool, int]: (passou, número de violações)
        """
        if coluna not in df.columns:
            return False, 0
        
        violacoes = 0
        if min_val is not None:
            violacoes += (df[coluna] < min_val).sum()
        if max_val is not None:
            violacoes += (df[coluna] > max_val).sum()
        
        return violacoes == 0, violacoes
    
    def validar_categorico(self, df: pd.DataFrame, coluna: str, 
                          valores_permitidos: List) -> Tuple[bool, List]:
        """Valida se valores categóricos são permitidos."""
        if coluna not in df.columns:
            return False, []
        
        valores_unicos = df[coluna].unique()
        valores_invalidos = [v for v in valores_unicos if v not in valores_permitidos]
        
        return len(valores_invalidos) == 0, valores_invalidos
    
    def validar_nulos(self, df: pd.DataFrame, coluna: str, 
                     max_percentual: float = 0.05) -> Tuple[bool, float]:
        """
        Valida percentual de valores nulos.
        
        Args:
            coluna: Nome da coluna
            max_percentual: Máximo percentual de nulos permitido (default 5%)
        """
        if coluna not in df.columns:
            return False, 1.0
        
        percentual_nulos = df[coluna].isna().mean()
        return percentual_nulos <= max_percentual, percentual_nulos
    
    def validar_unicidade(self, df: pd.DataFrame, coluna: str) -> Tuple[bool, int]:
        """Valida se coluna tem valores únicos (para IDs)."""
        if coluna not in df.columns:
            return False, 0
        
        duplicatas = df[coluna].duplicated().sum()
        return duplicatas == 0, duplicatas
    
    def validar_consistencia_temporal(self, df: pd.DataFrame, 
                                      col_data: str) -> Tuple[bool, int]:
        """Valida consistência de datas (não futuras)."""
        if col_data not in df.columns:
            return True, 0
        
        try:
            datas = pd.to_datetime(df[col_data])
            futuras = (datas > datetime.now()).sum()
            return futuras == 0, futuras
        except:
            return True, 0
    
    def executar_validacao(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Executa validação completa do DataFrame.
        
        Args:
            df: DataFrame a validar
            
        Returns:
            Dicionário com resultados da validação
        """
        logger.info("Iniciando validação de dados...")
        self.erros = []
        self.alertas = []
        
        resultados = {
            'passou': True,
            'total_regras': len(self.regras),
            'regras_ok': 0,
            'regras_falha': 0,
            'erros': [],
            'alertas': [],
            'estatisticas': {}
        }
        
        # Estatísticas básicas
        resultados['estatisticas'] = {
            'total_linhas': len(df),
            'total_colunas': len(df.columns),
            'colunas': list(df.columns),
            'memoria_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        # Validar cada regra
        for regra in self.regras:
            passou = True
            detalhes = ""
            
            if regra.coluna not in df.columns:
                if regra.obrigatoria:
                    passou = False
                    detalhes = f"Coluna obrigatória ausente: {regra.coluna}"
                else:
                    continue
            else:
                if regra.tipo_regra == 'tipo':
                    passou = self.validar_tipo(df, regra.coluna, regra.parametros.get('dtype', 'str'))
                    if not passou:
                        detalhes = f"Tipo inválido para {regra.coluna}"
                
                elif regra.tipo_regra == 'range':
                    passou, violacoes = self.validar_range(
                        df, regra.coluna, 
                        regra.parametros.get('min'),
                        regra.parametros.get('max')
                    )
                    if not passou:
                        detalhes = f"{violacoes} valores fora do range em {regra.coluna}"
                
                elif regra.tipo_regra == 'categorico':
                    passou, invalidos = self.validar_categorico(
                        df, regra.coluna, regra.parametros.get('valores', [])
                    )
                    if not passou:
                        detalhes = f"Valores inválidos em {regra.coluna}: {invalidos}"
                
                elif regra.tipo_regra == 'nulos':
                    passou, percentual = self.validar_nulos(
                        df, regra.coluna, regra.parametros.get('max_percentual', 0.05)
                    )
                    if not passou:
                        detalhes = f"{percentual*100:.2f}% de nulos em {regra.coluna}"
            
            if passou:
                resultados['regras_ok'] += 1
            else:
                resultados['regras_falha'] += 1
                if regra.obrigatoria:
                    resultados['passou'] = False
                    resultados['erros'].append({
                        'regra': regra.nome,
                        'coluna': regra.coluna,
                        'detalhes': detalhes
                    })
                else:
                    resultados['alertas'].append({
                        'regra': regra.nome,
                        'coluna': regra.coluna,
                        'detalhes': detalhes
                    })
        
        # Validações adicionais
        self._validar_qualidade_dados(df, resultados)
        
        logger.info(f"Validação concluída: {'PASSOU' if resultados['passou'] else 'FALHOU'}")
        logger.info(f"Regras OK: {resultados['regras_ok']}/{resultados['total_regras']}")
        
        return resultados
    
    def _validar_qualidade_dados(self, df: pd.DataFrame, resultados: Dict) -> None:
        """Validações de qualidade estatística."""
        
        # Taxa de nulos por coluna
        nulos_por_coluna = df.isna().mean()
        colunas_alta_nulidade = nulos_por_coluna[nulos_por_coluna > 0.10].to_dict()
        if colunas_alta_nulidade:
            resultados['alertas'].append({
                'regra': 'alta_nulidade',
                'detalhes': f"Colunas com >10% nulos: {colunas_alta_nulidade}"
            })
        
        # Verificar desbalanceamento de target
        if 'flag_default_90d' in df.columns:
            taxa_default = df['flag_default_90d'].mean()
            if taxa_default < 0.01:
                resultados['alertas'].append({
                    'regra': 'baixa_taxa_default',
                    'detalhes': f"Taxa de default muito baixa: {taxa_default*100:.2f}%"
                })
            elif taxa_default > 0.30:
                resultados['alertas'].append({
                    'regra': 'alta_taxa_default',
                    'detalhes': f"Taxa de default muito alta: {taxa_default*100:.2f}%"
                })
        
        resultados['estatisticas']['nulos_por_coluna'] = nulos_por_coluna.to_dict()

def validar_base(df: pd.DataFrame) -> Dict:
    """Função de conveniência para validação rápida."""
    validador = ValidadorDadosCredito()
    return validador.executar_validacao(df)

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Teste do módulo de validação."""
    # Criar dados de teste
    df_teste = pd.DataFrame({
        'id_cliente': ['CLI001', 'CLI002', 'CLI003'],
        'id_operacao': ['OP001', 'OP002', 'OP003'],
        'valor_original': [10000, 20000, 15000],
        'prazo_meses': [12, 24, 36],
        'taxa_juros_mensal': [0.02, 0.03, 0.025],
        'score_credito': [700, 650, 800],
        'flag_default_90d': [False, True, False],
        'tipo_cliente': ['PF', 'PJ', 'PF'],
        'saldo_devedor': [8000, 18000, 12000],
        'dias_atraso': [0, 95, 5]
    })
    
    resultados = validar_base(df_teste)
    
    print("\n" + "="*60)
    print("RESULTADOS DA VALIDAÇÃO")
    print("="*60)
    print(f"Status: {'PASSOU' if resultados['passou'] else 'FALHOU'}")
    print(f"Regras OK: {resultados['regras_ok']}/{resultados['total_regras']}")
    print(f"Total Linhas: {resultados['estatisticas']['total_linhas']}")
    
    if resultados['erros']:
        print("\nErros:")
        for erro in resultados['erros']:
            print(f"  - {erro['regra']}: {erro['detalhes']}")
    
    if resultados['alertas']:
        print("\nAlertas:")
        for alerta in resultados['alertas']:
            print(f"  - {alerta.get('regra', 'N/A')}: {alerta.get('detalhes', '')}")

if __name__ == "__main__":
    main()

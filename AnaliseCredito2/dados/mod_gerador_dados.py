# -*- coding: utf-8 -*-
"""
Módulo: mod_gerador_dados.py
Descrição: Geração de dados sintéticos de alta fidelidade para análise de crédito.
           Utiliza distribuições estatísticas calibradas com dados reais do Brasil
           (BACEN, IBGE, SERASA) para simular carteiras de crédito realistas.
Autor: Luiz Tiago Wilcke
Data: 21/01/2026
Versão: 1.0.0
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm, beta, lognorm, gamma, expon, poisson
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta
import random

logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTES REGIONAIS BRASIL
# =============================================================================
CIDADES_BRASIL: Dict[str, Dict[str, float]] = {
    'SP': {'São Paulo': 0.35, 'Campinas': 0.12, 'Santos': 0.08, 'Ribeirão Preto': 0.10, 
           'São José dos Campos': 0.08, 'Sorocaba': 0.07, 'Outras': 0.20},
    'RJ': {'Rio de Janeiro': 0.55, 'Niterói': 0.12, 'Duque de Caxias': 0.10, 
           'Nova Iguaçu': 0.08, 'Petrópolis': 0.05, 'Outras': 0.10},
    'MG': {'Belo Horizonte': 0.40, 'Uberlândia': 0.15, 'Contagem': 0.10,
           'Juiz de Fora': 0.10, 'Outras': 0.25},
    'PR': {'Curitiba': 0.35, 'Londrina': 0.15, 'Maringá': 0.12, 'Cascavel': 0.08,
           'Ponta Grossa': 0.08, 'Foz do Iguaçu': 0.07, 'Outras': 0.15},
    'RS': {'Porto Alegre': 0.40, 'Caxias do Sul': 0.15, 'Pelotas': 0.10,
           'Canoas': 0.10, 'Outras': 0.25},
    'SC': {'Florianópolis': 0.30, 'Joinville': 0.25, 'Blumenau': 0.20,
           'Itajaí': 0.10, 'Outras': 0.15}
}

SETORES_ECONOMICOS_DETALHADOS: Dict[str, Dict[str, float]] = {
    'PF': {
        'Assalariado CLT': 0.45,
        'Servidor Público': 0.20,
        'Autônomo': 0.15,
        'Empresário': 0.10,
        'Aposentado': 0.08,
        'Outros': 0.02
    },
    'PJ': {
        'Comércio Varejista': 0.25,
        'Serviços Profissionais': 0.20,
        'Agronegócio': 0.18,
        'Indústria Manufatura': 0.12,
        'Construção Civil': 0.10,
        'Tecnologia': 0.08,
        'Transporte Logística': 0.07
    }
}

# =============================================================================
# DISTRIBUIÇÕES ESTATÍSTICAS PARA GERAÇÃO
# =============================================================================
class GeradoresDistribuicao:
    """Classe com geradores de distribuições estatísticas calibradas."""
    
    @staticmethod
    def gerar_renda_lognormal(media: float, cv: float, n: int = 1) -> np.ndarray:
        """
        Gera valores de renda seguindo distribuição Log-Normal.
        A distribuição Log-Normal é adequada para modelar renda pois:
        - É sempre positiva
        - Tem assimetria à direita (poucas pessoas ganham muito)
        
        Parametrização: X ~ LN(μ, σ²)
        E[X] = exp(μ + σ²/2)
        CV = sqrt(exp(σ²) - 1)
        """
        sigma_quadrado = np.log(1 + cv**2)
        sigma = np.sqrt(sigma_quadrado)
        mu = np.log(media) - sigma_quadrado / 2
        
        valores = np.random.lognormal(mean=mu, sigma=sigma, size=n)
        return valores
    
    @staticmethod
    def gerar_score_beta(alfa: float, beta_param: float, 
                         min_val: float = 300, max_val: float = 900, 
                         n: int = 1) -> np.ndarray:
        """
        Gera scores de crédito usando distribuição Beta.
        A Beta é ideal pois é limitada em [0,1] e pode assumir várias formas.
        
        PDF: f(x) = x^(α-1)(1-x)^(β-1) / B(α,β)
        """
        valores_norm = np.random.beta(a=alfa, b=beta_param, size=n)
        valores_escalados = valores_norm * (max_val - min_val) + min_val
        return valores_escalados.astype(int)
    
    @staticmethod
    def gerar_prazo_gamma(shape: float, scale: float, n: int = 1) -> np.ndarray:
        """
        Gera prazos de empréstimo usando distribuição Gamma.
        Gamma modela bem tempos de espera e durações.
        
        E[X] = shape * scale
        Var[X] = shape * scale²
        """
        valores = np.random.gamma(shape=shape, scale=scale, size=n)
        return np.maximum(1, np.round(valores)).astype(int)
    
    @staticmethod
    def gerar_valor_emprestimo_pareto(alfa: float, xm: float, n: int = 1) -> np.ndarray:
        """
        Gera valores de empréstimo usando distribuição Pareto.
        Pareto modela bem distribuição de valores com cauda pesada.
        """
        valores = (np.random.pareto(a=alfa, size=n) + 1) * xm
        return valores
    
    @staticmethod
    def gerar_atraso_exponencial(taxa: float, n: int = 1) -> np.ndarray:
        """
        Gera dias de atraso usando distribuição Exponencial.
        Apropriada para modelar tempo até evento (primeiro atraso).
        """
        valores = np.random.exponential(scale=1/taxa, size=n)
        return np.round(valores).astype(int)

# =============================================================================
# CLASSE PRINCIPAL: SIMULADOR DE CARTEIRA
# =============================================================================
class SimuladorCarteiraCredito:
    """
    Simulador de carteira de crédito com características do mercado brasileiro.
    Gera dados sintéticos calibrados com estatísticas reais.
    """
    
    def __init__(self, numero_clientes: int = 10000, semente: int = 42):
        """
        Inicializa o simulador.
        
        Args:
            numero_clientes: Quantidade de clientes a gerar
            semente: Semente para reprodutibilidade
        """
        self.numero_clientes = numero_clientes
        self.semente = semente
        np.random.seed(semente)
        random.seed(semente)
        
        self.geradores = GeradoresDistribuicao()
        self.dataframe: pd.DataFrame = pd.DataFrame()
        
        logger.info(f"Simulador inicializado: {numero_clientes} clientes, semente={semente}")
    
    def _escolher_estado(self) -> str:
        """Escolhe estado baseado na distribuição de crédito no Brasil."""
        estados = ['SP', 'RJ', 'MG', 'PR', 'RS', 'SC', 'BA', 'PE', 'GO', 'DF']
        probabilidades = [0.32, 0.12, 0.10, 0.08, 0.08, 0.06, 0.06, 0.05, 0.07, 0.06]
        return np.random.choice(estados, p=probabilidades)
    
    def _escolher_cidade(self, estado: str) -> str:
        """Escolhe cidade dentro do estado."""
        if estado in CIDADES_BRASIL:
            cidades = list(CIDADES_BRASIL[estado].keys())
            probs = list(CIDADES_BRASIL[estado].values())
            return np.random.choice(cidades, p=probs)
        return f"Capital {estado}"
    
    def _gerar_perfil_cliente(self, idx: int) -> Dict:
        """Gera perfil completo de um cliente."""
        
        # Tipo de Cliente
        tipo_cliente = np.random.choice(['PF', 'PJ'], p=[0.75, 0.25])
        
        # Localização
        estado = self._escolher_estado()
        cidade = self._escolher_cidade(estado)
        
        # Setor Econômico
        setores = SETORES_ECONOMICOS_DETALHADOS[tipo_cliente]
        setor = np.random.choice(list(setores.keys()), 
                                 p=list(setores.values()))
        
        # Idade (para PF) ou Tempo de Empresa (para PJ)
        if tipo_cliente == 'PF':
            idade_anos = int(np.random.triangular(18, 35, 75))
        else:
            idade_anos = int(np.random.triangular(1, 8, 50))  # Anos de empresa
        
        # Renda/Faturamento (Log-Normal calibrada)
        if tipo_cliente == 'PF':
            renda_base = 4500 if setor == 'Assalariado CLT' else 8000
            cv = 0.8
        else:
            renda_base = 50000
            cv = 1.5
        
        renda_mensal = self.geradores.gerar_renda_lognormal(renda_base, cv, 1)[0]
        
        # Score de Crédito (Beta calibrada por perfil)
        if tipo_cliente == 'PF':
            alfa_score = 5 if setor in ['Servidor Público', 'Assalariado CLT'] else 3
            beta_score = 3 if setor in ['Servidor Público', 'Assalariado CLT'] else 4
        else:
            alfa_score = 4
            beta_score = 3
        
        score_credito = self.geradores.gerar_score_beta(alfa_score, beta_score, 300, 900, 1)[0]
        
        # Tempo de Relacionamento (meses)
        tempo_relacionamento = int(np.random.exponential(scale=36) + 1)
        
        # Quantidade de Produtos
        num_produtos = np.random.poisson(lam=2.5) + 1
        
        return {
            'id_cliente': f"CLI{idx:08d}",
            'tipo_cliente': tipo_cliente,
            'estado': estado,
            'cidade': cidade,
            'setor_economico': setor,
            'idade_anos': idade_anos,
            'renda_mensal': round(renda_mensal, 2),
            'score_credito': score_credito,
            'tempo_relacionamento_meses': tempo_relacionamento,
            'numero_produtos': num_produtos
        }
    
    def _gerar_operacao_credito(self, cliente: Dict, idx_op: int) -> Dict:
        """Gera uma operação de crédito para o cliente."""
        
        tipo_cliente = cliente['tipo_cliente']
        renda = cliente['renda_mensal']
        score = cliente['score_credito']
        
        # Tipo de Produto
        if tipo_cliente == 'PF':
            produtos = ['Empréstimo Pessoal', 'Crédito Consignado', 'Financiamento Veículo',
                       'Cartão de Crédito', 'Cheque Especial', 'Financiamento Imobiliário']
            probs_prod = [0.25, 0.20, 0.18, 0.20, 0.10, 0.07]
        else:
            produtos = ['Capital de Giro', 'Financiamento Equipamentos', 'Antecipação Recebíveis',
                       'Crédito Rural', 'Leasing', 'Conta Garantida']
            probs_prod = [0.30, 0.20, 0.25, 0.10, 0.08, 0.07]
        
        produto = np.random.choice(produtos, p=probs_prod)
        
        # Valor da Operação (função da renda e produto)
        multiplicador_base = {'Empréstimo Pessoal': 3, 'Crédito Consignado': 6,
                             'Financiamento Veículo': 12, 'Cartão de Crédito': 2,
                             'Cheque Especial': 1, 'Financiamento Imobiliário': 60,
                             'Capital de Giro': 4, 'Financiamento Equipamentos': 8,
                             'Antecipação Recebíveis': 1.5, 'Crédito Rural': 10,
                             'Leasing': 6, 'Conta Garantida': 2}
        
        valor_base = renda * multiplicador_base.get(produto, 3)
        valor_operacao = self.geradores.gerar_valor_emprestimo_pareto(3.5, valor_base * 0.3, 1)[0]
        valor_operacao = min(valor_operacao, renda * 100)  # Cap
        
        # Prazo (meses)
        prazo_base = {'Empréstimo Pessoal': 24, 'Crédito Consignado': 60,
                     'Financiamento Veículo': 48, 'Cartão de Crédito': 1,
                     'Cheque Especial': 1, 'Financiamento Imobiliário': 240,
                     'Capital de Giro': 18, 'Financiamento Equipamentos': 36,
                     'Antecipação Recebíveis': 3, 'Crédito Rural': 12,
                     'Leasing': 36, 'Conta Garantida': 6}
        
        prazo_meses = self.geradores.gerar_prazo_gamma(2, prazo_base.get(produto, 24)/2, 1)[0]
        prazo_meses = max(1, min(prazo_meses, 360))
        
        # Taxa de Juros (% a.m.) - função do score e produto
        spread_base = 0.05 - (score - 300) / 600 * 0.03  # Menor score = maior spread
        taxa_base = {'Empréstimo Pessoal': 0.035, 'Crédito Consignado': 0.018,
                    'Financiamento Veículo': 0.022, 'Cartão de Crédito': 0.12,
                    'Cheque Especial': 0.08, 'Financiamento Imobiliário': 0.008,
                    'Capital de Giro': 0.025, 'Financiamento Equipamentos': 0.018,
                    'Antecipação Recebíveis': 0.030, 'Crédito Rural': 0.012,
                    'Leasing': 0.020, 'Conta Garantida': 0.05}
        
        taxa_mensal = taxa_base.get(produto, 0.03) + spread_base + np.random.normal(0, 0.005)
        taxa_mensal = max(0.005, taxa_mensal)
        
        # Garantia
        tem_garantia = produto in ['Financiamento Veículo', 'Financiamento Imobiliário',
                                   'Financiamento Equipamentos', 'Leasing', 'Crédito Rural']
        valor_garantia = valor_operacao * np.random.uniform(1.0, 1.5) if tem_garantia else 0
        
        # Data de Contratação
        dias_atras = np.random.randint(1, 365 * 3)
        data_contratacao = datetime.now() - timedelta(days=dias_atras)
        
        # Simulação de Default (baseado em score e características)
        prob_default_base = 0.15 - (score - 300) / 600 * 0.12
        prob_default_base *= 1.3 if tipo_cliente == 'PF' else 0.8
        prob_default_base *= 0.7 if tem_garantia else 1.2
        prob_default = np.clip(prob_default_base, 0.005, 0.30)
        
        flag_default = np.random.random() < prob_default
        
        # Dias de Atraso (se não default, pode ter atraso menor)
        if flag_default:
            dias_atraso = int(np.random.exponential(scale=60) + 90)
        else:
            dias_atraso = self.geradores.gerar_atraso_exponencial(0.3, 1)[0]
            dias_atraso = dias_atraso if np.random.random() < 0.25 else 0
        
        # Saldo Devedor (proxy para EAD)
        fator_utilizacao = np.random.beta(2, 5) if produto in ['Cartão de Crédito', 'Cheque Especial'] else 0.95
        saldo_devedor = valor_operacao * fator_utilizacao * (1 - (dias_atras / 365) / (prazo_meses / 12))
        saldo_devedor = max(0, saldo_devedor)
        
        return {
            'id_operacao': f"OP{idx_op:010d}",
            'id_cliente': cliente['id_cliente'],
            'produto': produto,
            'valor_original': round(valor_operacao, 2),
            'prazo_meses': int(prazo_meses),
            'taxa_juros_mensal': round(taxa_mensal, 6),
            'taxa_juros_anual': round((1 + taxa_mensal)**12 - 1, 4),
            'tem_garantia': tem_garantia,
            'valor_garantia': round(valor_garantia, 2),
            'data_contratacao': data_contratacao.strftime('%Y-%m-%d'),
            'saldo_devedor': round(saldo_devedor, 2),
            'dias_atraso': dias_atraso,
            'flag_default_90d': flag_default,
            'prob_default_estimada': round(prob_default, 4)
        }
    
    def gerar_base_completa(self) -> pd.DataFrame:
        """
        Gera a base de dados completa com clientes e operações.
        
        Returns:
            DataFrame com toda a carteira de crédito
        """
        logger.info("Iniciando geração da base de crédito...")
        
        clientes = []
        operacoes = []
        idx_op = 0
        
        for i in range(self.numero_clientes):
            cliente = self._gerar_perfil_cliente(i)
            clientes.append(cliente)
            
            # Cada cliente pode ter 1-5 operações
            num_ops = np.random.poisson(lam=1.5) + 1
            num_ops = min(num_ops, 5)
            
            for _ in range(num_ops):
                operacao = self._gerar_operacao_credito(cliente, idx_op)
                operacoes.append(operacao)
                idx_op += 1
        
        # Criar DataFrames
        df_clientes = pd.DataFrame(clientes)
        df_operacoes = pd.DataFrame(operacoes)
        
        # Merge
        self.dataframe = df_operacoes.merge(df_clientes, on='id_cliente', how='left')
        
        logger.info(f"Base gerada: {len(self.dataframe)} operações, "
                   f"{self.numero_clientes} clientes")
        logger.info(f"Taxa de default: {self.dataframe['flag_default_90d'].mean()*100:.2f}%")
        
        return self.dataframe
    
    def exportar_csv(self, caminho: str = 'dados/base_credito_brasil.csv') -> None:
        """Exporta a base para CSV."""
        self.dataframe.to_csv(caminho, index=False, sep=';', decimal=',')
        logger.info(f"Base exportada para {caminho}")
    
    def obter_estatisticas(self) -> Dict:
        """Retorna estatísticas descritivas da carteira."""
        if self.dataframe.empty:
            return {}
        
        return {
            'total_operacoes': len(self.dataframe),
            'total_clientes': self.dataframe['id_cliente'].nunique(),
            'volume_total': self.dataframe['valor_original'].sum(),
            'ticket_medio': self.dataframe['valor_original'].mean(),
            'taxa_default': self.dataframe['flag_default_90d'].mean(),
            'score_medio': self.dataframe['score_credito'].mean(),
            'prazo_medio_meses': self.dataframe['prazo_meses'].mean()
        }

# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================
def main():
    """Executa geração de dados de exemplo."""
    simulador = SimuladorCarteiraCredito(numero_clientes=10000, semente=42)
    df = simulador.gerar_base_completa()
    
    print("\n" + "="*60)
    print("ESTATÍSTICAS DA CARTEIRA GERADA")
    print("="*60)
    
    stats = simulador.obter_estatisticas()
    for chave, valor in stats.items():
        if isinstance(valor, float):
            print(f"{chave}: {valor:,.2f}")
        else:
            print(f"{chave}: {valor:,}")
    
    print("\nDistribuição por Estado:")
    print(df['estado'].value_counts(normalize=True).head(10))
    
    print("\nDistribuição por Produto:")
    print(df['produto'].value_counts(normalize=True))
    
    # Exportar
    simulador.exportar_csv()
    
    return df

if __name__ == "__main__":
    main()

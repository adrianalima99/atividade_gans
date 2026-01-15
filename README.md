# Atividade: Comparação Empírica de GANs

## Descrição

Este projeto realiza uma **comparação empírica** entre duas arquiteturas fundamentais de Redes Adversárias Generativas (GANs):

- **Vanilla GAN** (Goodfellow et al., 2014): Utiliza Binary Cross-Entropy Loss e discriminator com saída sigmoid
- **Wasserstein GAN** (Arjovsky et al., 2017): Utiliza Wasserstein Distance e critic com weight clipping

O objetivo é comparar o desempenho, estabilidade de treinamento e velocidade de convergência entre essas duas abordagens usando um dataset sintético de formas geométricas (círculos, quadrados e triângulos).

A implementação inclui:
- Geração de dataset sintético (1000 imagens 16x16 pixels)
- Treinamento de Vanilla GAN e WGAN
- Análise comparativa com gráficos e métricas
- Experimentos com diferentes hiperparâmetros (LATENT_DIM, LEARNING_RATE, N_CRITIC)

## Requisitos

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib


### Crie um ambiente virtual (recomendado):
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # Linux/Mac
   python3 -m venv venv
   source venv/bin/activate
   ```

### Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```

---

## ⚠️ ATENÇÃO: ORGANIZAÇÃO AUTOMÁTICA DE RESULTADOS

**IMPORTANTE:** Os códigos **salvam automaticamente** os resultados nas pastas organizadas baseado nos hiperparâmetros configurados:

- **BASELINE/** - Quando: `LATENT_DIM=32`, `LEARNING_RATE=0.0002`, `N_CRITIC=5`
- **EXPERIMENTO_1_LATENT_DIM_64/** - Quando: `LATENT_DIM=64`, `LEARNING_RATE=0.0002`, `N_CRITIC=5`
- **EXPERIMENTO_2_LEARNING_RATE_0005/** - Quando: `LATENT_DIM=32`, `LEARNING_RATE=0.0005`, `N_CRITIC=5`
- **EXPERIMENTO_3_N_CRITIC_10/** - Quando: `LATENT_DIM=32`, `LEARNING_RATE=0.0002`, `N_CRITIC=10`

**Ao executar novamente:**
- Os arquivos serão salvos **dentro da pasta correspondente** (ex: `BASELINE/vanilla_gan_samples/`)
- **Os resultados dentro da pasta serão SOBRESCRITOS** se você executar com os mesmos hiperparâmetros
- Para preservar resultados anteriores, basta **alterar os hiperparâmetros** antes de executar
- Os arquivos na raiz (`synthetic_dataset.pkl` e `dataset_samples.png`) também serão sobrescritos

---

## 📋 PASSO A PASSO - Execução Completa

### Passo 1: Geração de Dados Sintéticos

Execute o primeiro código para gerar o dataset:

```bash
python codigo_1_geracao_dados_sinteticos.py
```

**O que é gerado:**
- `synthetic_dataset.pkl` - Dataset completo (1000 imagens 16x16)
- `dataset_samples.png` - Visualização de amostras do dataset

**Arquivos salvos na:** raiz do projeto

---

### Passo 2: Treinamento das GANs

Execute o código de treinamento:

```bash
python codigo_2_vanilla_wgan.py
```

**O que é gerado:**
- `[PASTA_EXPERIMENTO]/vanilla_gan_samples/epoch_10.png` até `epoch_100.png` - Imagens geradas pela Vanilla GAN
- `[PASTA_EXPERIMENTO]/wgan_samples/epoch_10.png` até `epoch_100.png` - Imagens geradas pela WGAN
- `[PASTA_EXPERIMENTO]/metrics/vanilla_gan_metrics.pkl` - Métricas de treinamento da Vanilla GAN
- `[PASTA_EXPERIMENTO]/metrics/wasserstein_gan_metrics.pkl` - Métricas de treinamento da WGAN

**Arquivos salvos em:** Pasta organizada automaticamente (BASELINE/, EXPERIMENTO_1/, etc.)
- A pasta é determinada pelos hiperparâmetros configurados no código
- Exemplo: Se `LATENT_DIM=64`, os arquivos serão salvos em `EXPERIMENTO_1_LATENT_DIM_64/`

**Tempo estimado:** 30-60 minutos (dependendo do hardware)

---

### Passo 3: Análise Comparativa

Execute a análise comparativa:

```bash
python codigo_3_analise_comparativa.py
```

**Requisitos:** Este código precisa que o Passo 2 tenha sido executado.

**O que é gerado:**
- `[PASTA_EXPERIMENTO]/analises/comparacao_perdas.png` - Gráfico comparativo das perdas
- `[PASTA_EXPERIMENTO]/analises/velocidade_convergencia.png` - Gráfico de velocidade de convergência
- `[PASTA_EXPERIMENTO]/analises/relatorio_comparativo.txt` - Relatório textual completo

**Arquivos salvos em:** `[PASTA_EXPERIMENTO]/analises/`
- A pasta é detectada automaticamente a partir das métricas do Passo 2
- Procura primeiro nas pastas organizadas (BASELINE/, EXPERIMENTO_1/, etc.)
- Se não encontrar, procura na raiz (`analises/`)

---

## ⚙️ Como Configurar os Hiperparâmetros

Para executar cada experimento, edite o arquivo `codigo_2_vanilla_wgan.py` e modifique os hiperparâmetros:

### Para BASELINE (configuração padrão):

```python
LATENT_DIM = 32
LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.0002
N_CRITIC = 5
```

**Resultados salvos em:** `BASELINE/`

---

### Para EXPERIMENTO 1 (LATENT_DIM = 64):

```python
LATENT_DIM = 64              # Alterado de 32 para 64
LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.0002
N_CRITIC = 5
```

**Resultados salvos em:** `EXPERIMENTO_1_LATENT_DIM_64/`

---

### Para EXPERIMENTO 2 (LEARNING_RATE = 0.0005):

```python
LATENT_DIM = 32
LEARNING_RATE_G = 0.0005     # Alterado de 0.0002 para 0.0005
LEARNING_RATE_D = 0.0005     # Alterado de 0.0002 para 0.0005
N_CRITIC = 5
```

**Resultados salvos em:** `EXPERIMENTO_2_LEARNING_RATE_0005/`

---

### Para EXPERIMENTO 3 (N_CRITIC = 10):

```python
LATENT_DIM = 32
LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.0002
N_CRITIC = 10                # Alterado de 5 para 10
```

**Resultados salvos em:** `EXPERIMENTO_3_N_CRITIC_10/`

---

## 🔄 Como Executar Novamente (Sem Perder Resultados)

**IMPORTANTE:** Com a organização automática, você não precisa mais se preocupar em perder resultados!

### Comportamento Automático:

1. **Se executar com os mesmos hiperparâmetros:**
   - Os arquivos **dentro da pasta correspondente serão SOBRESCRITOS**
   - Exemplo: Executar novamente com `LATENT_DIM=64` sobrescreverá `EXPERIMENTO_1_LATENT_DIM_64/`

2. **Se alterar os hiperparâmetros:**
   - Os resultados serão salvos em **uma pasta diferente**
   - Os resultados anteriores são **automaticamente preservados**
   - Exemplo: Se você já tem `BASELINE/` e executar com `LATENT_DIM=64`, criará `EXPERIMENTO_1_LATENT_DIM_64/`

### Passo a passo para executar todos os experimentos:

```bash
# 1. Configure hiperparâmetros para BASELINE em codigo_2_vanilla_wgan.py
python codigo_2_vanilla_wgan.py    # Treina BASELINE
python codigo_3_analise_comparativa.py  # Analisa BASELINE

# 2. Configure hiperparâmetros para EXPERIMENTO 1
python codigo_2_vanilla_wgan.py    # Treina EXPERIMENTO 1
python codigo_3_analise_comparativa.py  # Analisa EXPERIMENTO 1

# 3. Configure hiperparâmetros para EXPERIMENTO 2
python codigo_2_vanilla_wgan.py    # Treina EXPERIMENTO 2
python codigo_3_analise_comparativa.py  # Analisa EXPERIMENTO 2

# 4. Configure hiperparâmetros para EXPERIMENTO 3
python codigo_2_vanilla_wgan.py    # Treina EXPERIMENTO 3
python codigo_3_analise_comparativa.py  # Analisa EXPERIMENTO 3
```

**Nota:** Você só precisa executar `codigo_1_geracao_dados_sinteticos.py` uma vez no início!

---

## 📁 Estrutura do Projeto

Consulte `ESTRUTURA_PROJETO.md` para detalhes sobre:
- Organização das pastas de experimentos
- Conteúdo dos resultados
- Informações para o relatório final

---

## 🧪 Experimentos Realizados

- **BASELINE/** - Configuração padrão (LATENT_DIM=32, LR=0.0002, N_CRITIC=5)
- **EXPERIMENTO_1_LATENT_DIM_64/** - LATENT_DIM alterado para 64
- **EXPERIMENTO_2_LEARNING_RATE_0005/** - LEARNING_RATE alterado para 0.0005
- **EXPERIMENTO_3_N_CRITIC_10/** - N_CRITIC alterado para 10

Todos os resultados estão organizados nas pastas respectivas com seus próprios arquivos de métricas, amostras e análises.

---

## 📝 Resumo Rápido

```bash
# Execução completa (primeira vez ou sobrescrevendo):
python codigo_1_geracao_dados_sinteticos.py    # Gera dataset
python codigo_2_vanilla_wgan.py                 # Treina GANs
python codigo_3_analise_comparativa.py          # Gera análises
```

**Rotas dos arquivos:**
- Dataset: `synthetic_dataset.pkl` (raiz)
- Métricas: `[PASTA_EXPERIMENTO]/metrics/*.pkl` (pasta organizada)
- Amostras: `[PASTA_EXPERIMENTO]/vanilla_gan_samples/` e `[PASTA_EXPERIMENTO]/wgan_samples/` (pasta organizada)
- Análises: `[PASTA_EXPERIMENTO]/analises/*.png` e `[PASTA_EXPERIMENTO]/analises/*.txt` (pasta organizada)

**Nota:** `[PASTA_EXPERIMENTO]` é determinado automaticamente pelos hiperparâmetros configurados no `codigo_2_vanilla_wgan.py`

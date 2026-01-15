# Estrutura do Projeto - Atividade GANs

## 📁 Organização Automática

**IMPORTANTE:** Os códigos salvam automaticamente os resultados nas pastas organizadas baseado nos hiperparâmetros configurados no `codigo_2_vanilla_wgan.py`. Não é necessário criar ou organizar as pastas manualmente - tudo é feito automaticamente durante a execução.

- Os resultados são salvos **diretamente** nas pastas `BASELINE/`, `EXPERIMENTO_1_LATENT_DIM_64/`, etc.
- Se você executar novamente com os mesmos hiperparâmetros, os arquivos **dentro da pasta correspondente serão sobrescritos**
- Para preservar resultados anteriores, altere os hiperparâmetros antes de executar

---

## 📁 Estrutura de Pastas

```
atividade_gans/
├── codigo_1_geracao_dados_sinteticos.py    # Gera dataset sintético
├── codigo_2_vanilla_wgan.py                # Treina Vanilla GAN e WGAN
├── codigo_3_analise_comparativa.py         # Gera análise comparativa
├── requirements.txt                        # Dependências do projeto
├── README.md                               # Instruções de uso
├── ESTRUTURA_PROJETO.md                    # Este arquivo
├── docs/                                   # Documentos do professor
│   ├── descricao_atividade.md
│   └── readme_.md
├── synthetic_dataset.pkl                   # Dataset gerado
├── dataset_samples.png                     # Visualização do dataset
│
├── BASELINE/                               # Resultados do baseline (configuração padrão)
│   ├── vanilla_gan_samples/               # Amostras geradas pela Vanilla GAN (10 imagens)
│   ├── wgan_samples/                      # Amostras geradas pela WGAN (10 imagens)
│   ├── metrics/                           # Métricas de treinamento (.pkl)
│   │   ├── vanilla_gan_metrics.pkl
│   │   └── wasserstein_gan_metrics.pkl
│   └── analises/                          # Análise comparativa do baseline
│       ├── comparacao_perdas.png         # Gráfico comparativo de perdas
│       ├── velocidade_convergencia.png   # Gráfico de velocidade de convergência
│       └── relatorio_comparativo.txt     # Relatório textual comparativo
│
├── EXPERIMENTO_1_LATENT_DIM_64/           # Experimento 1: LATENT_DIM = 64
│   ├── vanilla_gan_samples/              # Amostras da Vanilla GAN
│   ├── wgan_samples/                     # Amostras da WGAN
│   ├── metrics/                          # Métricas de treinamento
│   │   ├── vanilla_gan_metrics.pkl
│   │   └── wasserstein_gan_metrics.pkl
│   └── analises/                         # Análise comparativa
│       ├── comparacao_perdas.png
│       ├── velocidade_convergencia.png
│       └── relatorio_comparativo.txt
│
├── EXPERIMENTO_2_LEARNING_RATE_0005/      # Experimento 2: LEARNING_RATE = 0.0005
│   ├── vanilla_gan_samples/              # Amostras da Vanilla GAN
│   ├── wgan_samples/                     # Amostras da WGAN
│   ├── metrics/                          # Métricas de treinamento
│   │   ├── vanilla_gan_metrics.pkl
│   │   └── wasserstein_gan_metrics.pkl
│   └── analises/                         # Análise comparativa
│       ├── comparacao_perdas.png
│       ├── velocidade_convergencia.png
│       └── relatorio_comparativo.txt
│
└── EXPERIMENTO_3_N_CRITIC_10/             # Experimento 3: N_CRITIC = 10
    ├── vanilla_gan_samples/              # Amostras da Vanilla GAN
    ├── wgan_samples/                     # Amostras da WGAN
    ├── metrics/                          # Métricas de treinamento
    │   ├── vanilla_gan_metrics.pkl
    │   └── wasserstein_gan_metrics.pkl
    └── analises/                         # Análise comparativa
        ├── comparacao_perdas.png
        ├── velocidade_convergencia.png
        └── relatorio_comparativo.txt
```

---

## 📊 Descrição das Pastas

### **BASELINE/**
Resultados do treinamento com configuração padrão (valores originais dos hiperparâmetros):
- **LATENT_DIM = 32**
- **LEARNING_RATE_G = 0.0002**
- **LEARNING_RATE_D = 0.0002**
- **N_CRITIC = 5**

**Conteúdo:**
- `vanilla_gan_samples/`: 10 imagens geradas pela Vanilla GAN ao longo do treinamento (épocas 10, 20, 30, ..., 100)
- `wgan_samples/`: 10 imagens geradas pela WGAN ao longo do treinamento (épocas 10, 20, 30, ..., 100)
- `metrics/`: Arquivos pickle com todas as métricas de treinamento (perdas, acurácias, tempos, etc.)
- `analises/`: Gráficos comparativos e relatório textual com análise detalhada

---

### **EXPERIMENTO_1_LATENT_DIM_64/**
Resultados do primeiro experimento modificando a dimensão do espaço latente:
- **Modificação:** `LATENT_DIM = 64` (alterado de 32 para 64)
- **Objetivo:** Analisar como a dimensão do espaço latente afeta a qualidade e diversidade das imagens geradas

**Conteúdo:** Mesma estrutura do BASELINE, mas com resultados do experimento 1.

---

### **EXPERIMENTO_2_LEARNING_RATE_0005/**
Resultados do segundo experimento modificando a taxa de aprendizado:
- **Modificação:** `LEARNING_RATE_G = 0.0005` e `LEARNING_RATE_D = 0.0005` (alterado de 0.0002 para 0.0005)
- **Objetivo:** Analisar como a taxa de aprendizado influencia a estabilidade do treinamento

**Conteúdo:** Mesma estrutura do BASELINE, mas com resultados do experimento 2.

---

### **EXPERIMENTO_3_N_CRITIC_10/**
Resultados do terceiro experimento modificando o número de atualizações do critic:
- **Modificação:** `N_CRITIC = 10` (alterado de 5 para 10)
- **Objetivo:** Analisar como o equilíbrio entre generator e critic afeta o desempenho da WGAN

**Conteúdo:** Mesma estrutura do BASELINE, mas com resultados do experimento 3.

---

## 📄 Arquivos em Cada Pasta `analises/`

### `comparacao_perdas.png`
Gráfico com 4 subplots comparando:
1. Perda do Discriminador/Critic
2. Perda do Gerador
3. Acurácias do Discriminador (Vanilla GAN)
4. Distância de Wasserstein (WGAN)

### `velocidade_convergencia.png`
Gráfico com 2 subplots mostrando:
1. Tempo de execução por época
2. Tempo acumulado de treinamento

### `relatorio_comparativo.txt`
Relatório textual detalhado contendo:
- Métricas de convergência
- Comparação de desempenho
- Estabilidade de treinamento
- Velocidade de convergência
- Tempo computacional
- Conclusões e observações

---

## 📚 Arquivos em Cada Pasta `metrics/`

### `vanilla_gan_metrics.pkl`
Arquivo pickle contendo dicionário com:
- `d_loss`: Lista de perdas do discriminador por época
- `g_loss`: Lista de perdas do gerador por época
- `d_real_acc`: Lista de acurácias em imagens reais por época
- `d_fake_acc`: Lista de acurácias em imagens fake por época
- `epoch_times`: Lista de tempos de execução por época

### `wasserstein_gan_metrics.pkl`
Arquivo pickle contendo dicionário com:
- `c_loss`: Lista de perdas do critic por época
- `g_loss`: Lista de perdas do gerador por época
- `wasserstein_dist`: Lista de distâncias de Wasserstein por época
- `epoch_times`: Lista de tempos de execução por época

**Para carregar:**
```python
import pickle
# Carregar do baseline
with open('BASELINE/metrics/vanilla_gan_metrics.pkl', 'rb') as f:
    metrics = pickle.load(f)

# Ou carregar de um experimento específico
with open('EXPERIMENTO_1_LATENT_DIM_64/metrics/vanilla_gan_metrics.pkl', 'rb') as f:
    metrics = pickle.load(f)
```

**Nota:** Os arquivos são salvos automaticamente nas pastas organizadas. Se você executar o código 3, ele detecta automaticamente qual pasta usar.

---

## 📚 Arquivos em Cada Pasta `*_samples/`

Cada pasta contém 10 imagens PNG:
- `epoch_10.png`: Amostras geradas na época 10
- `epoch_20.png`: Amostras geradas na época 20
- `epoch_30.png`: Amostras geradas na época 30
- ...
- `epoch_100.png`: Amostras geradas na época 100

Cada imagem contém uma grade 4x4 (16 amostras geradas) na respectiva época.

---

## 📝 Informações para o Relatório

Para elaborar o relatório final em PDF, você tem disponível:

### **4 Análises Completas:**
1. `BASELINE/analises/relatorio_comparativo.txt` - Resultados baseline
2. `EXPERIMENTO_1_LATENT_DIM_64/analises/relatorio_comparativo.txt` - Resultados Experimento 1
3. `EXPERIMENTO_2_LEARNING_RATE_0005/analises/relatorio_comparativo.txt` - Resultados Experimento 2
4. `EXPERIMENTO_3_N_CRITIC_10/analises/relatorio_comparativo.txt` - Resultados Experimento 3

### **16 Gráficos:**
- 4 gráficos de comparação de perdas (um por análise)
- 4 gráficos de velocidade de convergência (um por análise)
- Todos em alta resolução (PNG, 300 DPI)

### **40 Amostras de Imagens:**
- 10 imagens do baseline (5 Vanilla GAN + 5 WGAN)
- 30 imagens dos experimentos (15 Vanilla GAN + 15 WGAN)
- Cada imagem mostra 16 amostras geradas

### **Modificações Realizadas:**

**Experimento 1:**
- Hiperparâmetro modificado: `LATENT_DIM`
- Valor original: 32
- Valor testado: 64
- Arquivo: `codigo_2_vanilla_wgan.py`, linha ~51
- **Como configurar:** Altere `LATENT_DIM = 64` no código
- **Pasta de saída:** `EXPERIMENTO_1_LATENT_DIM_64/`

**Experimento 2:**
- Hiperparâmetros modificados: `LEARNING_RATE_G` e `LEARNING_RATE_D`
- Valor original: 0.0002
- Valor testado: 0.0005
- Arquivo: `codigo_2_vanilla_wgan.py`, linhas ~58-60
- **Como configurar:** Altere `LEARNING_RATE_G = 0.0005` e `LEARNING_RATE_D = 0.0005`
- **Pasta de saída:** `EXPERIMENTO_2_LEARNING_RATE_0005/`

**Experimento 3:**
- Hiperparâmetro modificado: `N_CRITIC`
- Valor original: 5
- Valor testado: 10
- Arquivo: `codigo_2_vanilla_wgan.py`, linha ~69
- **Como configurar:** Altere `N_CRITIC = 10`
- **Pasta de saída:** `EXPERIMENTO_3_N_CRITIC_10/`

**Nota:** O código detecta automaticamente qual pasta usar baseado nos hiperparâmetros configurados. Você só precisa alterar os valores e executar!

---

## 📚 Objetivo do Relatório

O relatório deve conter (conforme especificação do professor):

1. **Introdução:** Contextualização teórica sobre GANs
2. **Fundamentação Matemática:** Equações e conceitos de Vanilla GAN e WGAN
3. **Metodologia:** 
   - Descrição do dataset (1000 imagens 16x16, 3 formas geométricas)
   - Descrição dos hiperparâmetros testados
   - Descrição das modificações em cada experimento
4. **Resultados e Discussão:**
   - Comparação dos resultados do baseline
   - Análise dos resultados de cada experimento
   - Gráficos e tabelas comparativas
   - Discussão dos efeitos de cada hiperparâmetro
5. **Conclusões:**
   - Comparação do desempenho das duas arquiteturas (Vanilla GAN vs WGAN)
   - Principais descobertas
   - Conclusões gerais

---

## 📚 Referências Úteis

- **Vanilla GAN:** Goodfellow et al., 2014 - "Generative Adversarial Networks"
- **Wasserstein GAN:** Arjovsky et al., 2017 - "Wasserstein GAN"
- Documentos originais do professor em `docs/`


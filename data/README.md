# Dados do Projeto (CUHK Face Sketch Database - CUFS)

Este diretório armazena os rótulos versionados e o local padrão onde as imagens brutas do dataset devem ser colocadas para treinamento e avaliação local ou em VM.

## Arquivos e Estrutura Esperada

- `data/labels.csv`: Arquivo CSV versionado contendo 170 imagens rotuladas manualmente no formato `filename,label`:
  - `0`: Masculino (`Masculino`)
  - `1`: Feminino (`Feminino`)
- `data/raw/photos/`: Diretório onde as imagens `.jpg` do dataset CUFS devem residir (ignorado pelo `.gitignore`).

## Como Obter as Imagens

Dataset original no Kaggle: [`arbazkhan971/cuhk-face-sketch-database-cufs`](https://www.kaggle.com/datasets/arbazkhan971/cuhk-face-sketch-database-cufs).

### Opção 1: Via CLI (`kaggle` configurado)

Configure suas credenciais em `~/.kaggle/kaggle.json` ou via variáveis `KAGGLE_USERNAME` e `KAGGLE_KEY`, instale o extra `kaggle` (`pip install -e ".[kaggle]"`) e execute:

```bash
cufs-cnn download --output-dir data/raw
```

### Opção 2: Manualmente

Baixe e extraia o dataset de modo que as fotos fiquem acessíveis em `data/raw/photos/`.

### Opção 3: Teste Rápido sem Download (`--synthetic`)

Para validar o ambiente e executar o pipeline ponta a ponta sem credenciais do Kaggle:

```bash
cufs-cnn train --synthetic --epochs 2
```

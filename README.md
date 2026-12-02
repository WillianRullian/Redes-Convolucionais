# Classificação Facial com Redes Convolucionais (CUFS)

[![CI](https://github.com/WillianRullian/Redes-Convolucionais/actions/workflows/ci.yml/badge.svg)](https://github.com/WillianRullian/Redes-Convolucionais/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.16%2B-orange)
![Version](https://img.shields.io/badge/version-2.0.0-green)

Classificação binária de imagens faciais (`0 = Masculino`, `1 = Feminino`) no **CUHK Face Sketch Database (CUFS)** usando uma Rede Neural Convolucional (CNN) personalizada em **Python** e **TensorFlow/Keras**, com suporte a execução **local via CLI** e em **VM via Jupyter Notebook/Lab**.

## Sobre o Projeto

Desenvolvido inicialmente durante a **Residência de Software TIC 36** (**RESTIC36** — Trilha de Ciência de Dados, realizada pelo **CEPEDI** com coordenação da **SOFTEX** e apoio do **MCTI**), este projeto continua sendo mantido e atualizado com foco em reprodutibilidade, código modular em Python, validação sem vazamento de dados e portabilidade para execução local ou em nuvem.

Os fundamentos metodológicos originais estão documentados no [Relatório Técnico (ABNT)](docs/Relatorio_Tecnico_ABNT_Detalhado.pdf).

## Arquitetura do Projeto

```mermaid
flowchart TD
    subgraph Interfaces["Camada de Execução"]
        CLI["CLI Local (cufs-cnn / run_local.py)"]
        VM["VM / JupyterLab (notebooks/cufs_cnn_vm.ipynb)"]
    end

    subgraph Dados["Pipeline de Dados (src/cufs_cnn/data.py)"]
        SRC["Dataset CUFS (Kaggle / Local / Sintético)"]
        VAL["Auditoria e Rótulos (data/labels.csv)"]
        PREP["Redimensionamento e Normalização (250x200x3)"]
        SPLIT["Split Estratificado (60% Treino / 20% Val / 20% Teste)"]
        OVER["Oversampling Apenas no Treino"]
    end

    subgraph Modelo["Modelagem e Treino (src/cufs_cnn/model.py)"]
        CNN["CNN Personalizada (Conv2D 32-64-128 + GAP + Dense 64 + Dropout 0.5 + Sigmoid)"]
        ES["EarlyStopping (val_loss)"]
    end

    subgraph Avaliacao["Avaliação e Inferência (evaluation.py / pipeline.py)"]
        THR["Calibração de Threshold na Validação (Youden)"]
        TEST["Métricas no Teste (ROC-AUC, F1-Score, Matriz de Confusão)"]
        ART["Artefatos (model.keras, metrics.json, gráficos PNG)"]
        PRED["Inferência Individual (cufs-cnn predict)"]
    end

    CLI --> SRC
    VM --> SRC
    SRC --> VAL --> PREP --> SPLIT --> OVER
    OVER --> CNN
    SPLIT --> ES
    CNN --> ES --> THR --> TEST
    TEST --> ART --> PRED
```

## Execução Local (Python CLI)

1. **Clonar e configurar o ambiente virtual**:
   ```bash
   git clone https://github.com/WillianRullian/Redes-Convolucionais.git
   cd Redes-Convolucionais
   python -m venv .venv
   ```
   - **Windows (PowerShell)**: `.\.venv\Scripts\Activate.ps1`
   - **Linux / macOS**: `source .venv/bin/activate`

2. **Instalar o pacote**:
   ```bash
   pip install --upgrade pip
   pip install -e ".[all]"
   ```

3. **Executar o pipeline**:
   ```bash
   # Baixar (requer credenciais Kaggle) e validar o dataset
   cufs-cnn download --output-dir data/raw
   cufs-cnn validate --photos-dir data/raw/photos --labels-path data/labels.csv

   # Treinar com o dataset CUFS real
   cufs-cnn train --epochs 20 --batch-size 32 --output-dir artifacts

   # Ou executar um teste rápido offline com dados sintéticos
   cufs-cnn train --synthetic --epochs 2 --batch-size 8 --output-dir .tmp_smoke

   # Avaliar e realizar predição
   cufs-cnn evaluate --model-path artifacts/model.keras
   cufs-cnn predict --model-path artifacts/model.keras --image data/raw/photos/m-039-01.jpg

   # Abrir Jupyter Notebook localmente
   cufs-cnn notebook --host 127.0.0.1 --port 8888
   ```

## Execução em VM com Jupyter Notebook

- **Via Docker Compose (recomendado)**:
  ```bash
  mkdir -p artifacts data/raw
  cp .env.example .env
  # Defina JUPYTER_TOKEN no .env (ou deixe vazio para geração automática nos logs)
  docker compose up --build -d
  ```
- **Via VM Linux (Ubuntu/Debian)**:
  ```bash
  chmod +x deploy/vm/*.sh
  ./deploy/vm/setup_vm.sh
  ./deploy/vm/start_jupyter_vm.sh
  ```
- **Acesso seguro pelo navegador (túnel SSH)**:
  ```bash
  ssh -N -L 8888:localhost:8888 usuario@IP_DA_VM
  ```
  Acesse `http://localhost:8888/lab?token=SEU_JUPYTER_TOKEN` e abra [`notebooks/cufs_cnn_vm.ipynb`](notebooks/cufs_cnn_vm.ipynb). Veja detalhes completos em [`deploy/vm/README.md`](deploy/vm/README.md).

## Qualidade, Testes e Documentação

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -v
```

- [Relatório Técnico (ABNT)](docs/Relatorio_Tecnico_ABNT_Detalhado.pdf)
- [Guia de Dados (CUFS)](data/README.md)
- [Guia de Deploy em VM](deploy/vm/README.md)
- [Histórico de Versões (`CHANGELOG.md`)](CHANGELOG.md)
- [Guia de Contribuição (`CONTRIBUTING.md`)](CONTRIBUTING.md)

## Autores

- **Willian Rullian Ferreira dos Anjos**
- **Maick Vieira Alves**

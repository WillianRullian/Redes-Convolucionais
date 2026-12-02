# Classificação Facial com Redes Convolucionais (CUFS)

[![CI](https://github.com/WillianRullian/Redes-Convolucionais/actions/workflows/ci.yml/badge.svg)](https://github.com/WillianRullian/Redes-Convolucionais/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-2.0.0-green)

Implementação modular em **Python** de uma Rede Neural Convolucional (CNN) com TensorFlow/Keras para classificação binária de imagens faciais no **CUHK Face Sketch Database (CUFS)** (`0 = Masculino`, `1 = Feminino`).

> [!NOTE]
> A arquitetura foi refatorada na versão `2.0.0` para priorizar código Python testável, reprodutível e instalável (`src/cufs_cnn`), oferecendo execução **local via CLI** e execução em **VM via Jupyter Notebook/Lab** (Docker ou Linux bare-metal). O relatório técnico acadêmico original está preservado em [`docs/Relatorio_Tecnico_ABNT_Detalhado.pdf`](docs/Relatorio_Tecnico_ABNT_Detalhado.pdf).

---

## Principais Melhorias da Refatoração (`v2.0.0`)

- **Predominância em Python**: toda a lógica de dados, modelagem, avaliação, visualização e inferência reside em `src/cufs_cnn/`. O notebook [`notebooks/cufs_cnn_vm.ipynb`](notebooks/cufs_cnn_vm.ipynb) é apenas uma camada interativa leve sem outputs binários salvos.
- **Eliminação de vazamento de dados (Data Leakage)**: na versão original (`v1.0.0`), o oversampling da classe minoritária era aplicado antes do `train_test_split`, duplicando amostras entre treino, validação e teste. Agora, a divisão estratificada ocorre **primeiro** e o oversampling é aplicado **exclusivamente ao conjunto de treino**.
- **Calibração de threshold sem viés**: o threshold ótimo (índice de Youden, `TPR - FPR`) é calibrado no conjunto de **validação** antes da avaliação final no conjunto de **teste**.
- **Portabilidade sem lock-in**: remoção de dependências exclusivas do Google Colab (`google.colab`) e substituição do antigo `requirements (2).txt` (dump de ambiente Linux/CUDA do Colab) por `pyproject.toml`, `requirements.txt` e `requirements-dev.txt`.
- **Qualidade e CI**: tipagem, logging estruturado, linter/formatador (`ruff`), suíte automatizada (`pytest`) e workflow de integração contínua no GitHub Actions.

---

## Estrutura do Repositório

```text
Redes-Convolucionais/
├── src/cufs_cnn/               # Pacote Python principal
│   ├── __init__.py
│   ├── __main__.py             # Execução via `python -m cufs_cnn`
│   ├── cli.py                  # Interface de linha de comando (CLI)
│   ├── config.py               # Dataclasses tipadas e validadas
│   ├── data.py                 # Download, auditoria, split estratificado e pré-processamento
│   ├── evaluation.py           # ROC-AUC, Youden threshold, relatório e métricas JSON
│   ├── labeling.py             # Widget portátil ipywidgets para rotulação manual
│   ├── model.py                # Arquitetura CNN (101.569 parâmetros), treino e persistência
│   ├── pipeline.py             # Orquestração treino/avaliação/predição
│   ├── utils.py                # Logging estruturado e seeds globais
│   └── visualization.py        # Gráficos compatíveis com modo headless e Jupyter
├── scripts/
│   └── run_local.py            # Runner local sem instalação prévia
├── notebooks/
│   └── cufs_cnn_vm.ipynb       # Notebook leve para Jupyter em VM ou local
├── deploy/vm/                  # Provisionamento Linux VM (bash, systemd e guia SSH)
├── data/
│   ├── labels.csv              # 170 rótulos versionados (filename,label)
│   └── README.md               # Instruções de obtenção do dataset CUFS
├── docs/
│   └── Relatorio_Tecnico_ABNT_Detalhado.pdf
├── tests/                      # Suíte de testes pytest (dados, modelo, métricas, CLI)
├── .github/workflows/ci.yml    # Pipeline CI (ruff + pytest + validação do notebook)
├── Dockerfile                  # Imagem pronta para JupyterLab / CLI em VM
├── docker-compose.yml          # Serviços `jupyter` e `trainer`
├── Makefile                    # Atalhos para desenvolvimento e deploy
├── pyproject.toml              # Configuração PEP 621, extras, ruff e pytest
├── requirements.txt            # Dependências enxutas de execução
├── requirements-dev.txt        # Dependências de desenvolvimento, testes e notebook
├── CHANGELOG.md                # Histórico de versões (SemVer)
└── CONTRIBUTING.md             # Guia de contribuição (Conventional Commits)
```

---

## Modo 1: Execução Local (Python CLI)

### 1. Clonar e configurar ambiente virtual

```bash
git clone https://github.com/WillianRullian/Redes-Convolucionais.git
cd Redes-Convolucionais

python -m venv .venv
```

Ative o ambiente virtual:

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS**:
  ```bash
  source .venv/bin/activate
  ```

Instale o pacote em modo editável (incluindo suporte a Jupyter, Kaggle e ferramentas de dev):

```bash
pip install --upgrade pip
pip install -e ".[all]"
```

> Caso queira apenas o runtime básico para treino/predição local: `pip install -e .`

### 2. Obter e validar o dataset CUFS

Configure suas credenciais do Kaggle (`~/.kaggle/kaggle.json` ou variáveis `KAGGLE_USERNAME` e `KAGGLE_KEY`) e baixe o dataset:

```bash
cufs-cnn download --output-dir data/raw
cufs-cnn validate --photos-dir data/raw/photos --labels-path data/labels.csv
```

*(Consulte [`data/README.md`](data/README.md) para mais detalhes sobre o dataset.)*

### 3. Treinar, avaliar e fazer predições

- **Treinamento completo com dataset real**:
  ```bash
  cufs-cnn train --photos-dir data/raw/photos --labels-path data/labels.csv --epochs 20 --batch-size 32 --output-dir artifacts
  ```
- **Smoke test rápido sem Kaggle (dataset sintético)**:
  ```bash
  cufs-cnn train --synthetic --epochs 2 --batch-size 8 --output-dir .tmp_smoke
  ```
- **Avaliação de modelo salvo**:
  ```bash
  cufs-cnn evaluate --model-path artifacts/model.keras --photos-dir data/raw/photos --labels-path data/labels.csv
  ```
- **Inferência em uma imagem**:
  ```bash
  cufs-cnn predict --model-path artifacts/model.keras --image data/raw/photos/m-039-01.jpg
  ```
- **Abrir Jupyter Notebook localmente**:
  ```bash
  cufs-cnn notebook --host 127.0.0.1 --port 8888
  ```

Também é possível executar diretamente via `python -m cufs_cnn ...` ou `python scripts/run_local.py ...`.

---

## Modo 2: Execução em VM com Jupyter Notebook

Você pode subir o ambiente interativo em uma Máquina Virtual (EC2, Compute Engine, Azure VM, Oracle Cloud ou servidor Linux) usando **Docker Compose** ou **Linux Bare-Metal**.

### Opção A: Docker Compose (Recomendada)

```bash
cp .env.example .env
# Edite JUPYTER_TOKEN (e opcionalmente KAGGLE_USERNAME / KAGGLE_KEY) no arquivo .env
docker compose up --build -d
```

Para executar apenas o treinamento headless via container:

```bash
docker compose --profile cli run --rm trainer
```

### Opção B: VM Linux (Ubuntu/Debian) + `systemd`

```bash
chmod +x deploy/vm/*.sh
./deploy/vm/setup_vm.sh
export JUPYTER_TOKEN="substitua-por-um-token-forte"
./deploy/vm/start_jupyter_vm.sh
```

### Acesso Seguro pelo Navegador (Túnel SSH)

Em vez de expor a porta `8888` publicamente no firewall da VM, encaminhe a porta via SSH a partir da sua máquina local:

```bash
ssh -N -L 8888:localhost:8888 usuario@IP_DA_VM
```

Depois abra no navegador: `http://localhost:8888/lab?token=SEU_JUPYTER_TOKEN` e execute [`notebooks/cufs_cnn_vm.ipynb`](notebooks/cufs_cnn_vm.ipynb).

Instruções completas (incluindo unidade `systemd` e notas para GPU NVIDIA) estão em [`deploy/vm/README.md`](deploy/vm/README.md).

---

## Testes, Qualidade de Código e Versionamento

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest -v
```

Este projeto adota **Semantic Versioning (`SemVer`)** e **Conventional Commits**. Consulte [`CONTRIBUTING.md`](CONTRIBUTING.md) e [`CHANGELOG.md`](CHANGELOG.md).

---

## Autores e Colaboradores

- **Willian Rullian Ferreira dos Anjos** — [GitHub](https://github.com/WillianRullian)
- **Maick Vieira Alves** — [GitHub](https://github.com/MaickCross)

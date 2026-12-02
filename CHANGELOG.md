# Changelog

Todas as mudanças notáveis neste projeto serão documentadas neste arquivo.

O formato é baseado em [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e este projeto adere ao [Semantic Versioning](https://semver.org/lang/pt-BR/).

## [2.0.0] - 2026-12-02

### Breaking Changes
- Removido o notebook monolítico `CNN_1_15.ipynb` acoplado ao Google Colab; substituído pelo pacote Python modular `src/cufs_cnn` e pelo notebook leve `notebooks/cufs_cnn_vm.ipynb` sem outputs salvos.
- Reorganizados os arquivos de dados e documentação para `data/labels.csv` e `docs/Relatorio_Tecnico_ABNT_Detalhado.pdf`.
- Removido `requirements (2).txt` (dump bruto do Colab) em favor de `pyproject.toml`, `requirements.txt` e `requirements-dev.txt`.

### Added
- Pacote Python instalável `cufs_cnn` (`config`, `data`, `model`, `evaluation`, `visualization`, `labeling`, `pipeline`, `utils`, `cli`).
- Execução local via CLI (`cufs-cnn download|validate|train|evaluate|predict|notebook`), `python -m cufs_cnn`, `scripts/run_local.py` e `Makefile`.
- Suporte a modo `--synthetic` para smoke tests e validação offline sem credenciais do Kaggle.
- Suporte completo a deploy em VM com JupyterLab/Notebook via `Dockerfile`, `docker-compose.yml` e scripts em `deploy/vm/` (`setup_vm.sh`, `start_jupyter_vm.sh`, `cufs-jupyter.service`).
- Suíte de testes automatizados em `tests/` com `pytest` e workflow CI em `.github/workflows/ci.yml` com `ruff` + `pytest`.
- Documentação de contribuição (`CONTRIBUTING.md`) e guia de dados (`data/README.md`).

### Fixed
- Corrigido vazamento de dados (data leakage): o oversampling da classe minoritária agora ocorre exclusivamente no split de treino após `train_test_split` estratificado.
- Corrigido viés na escolha de threshold: a calibração pelo índice de Youden agora é feita no conjunto de validação antes da avaliação final em teste.
- Corrigida compatibilidade de visualização em ambientes headless (CLI/VM/CI) com backend `Agg`.

## [1.0.0] - 2024-12-01

### Added
- Versão inicial baseada no notebook `CNN_1_15.ipynb` desenvolvido no Google Colab.
- Rótulos iniciais `labels.csv` para o dataset CUFS.
- Relatório técnico acadêmico (`Relatorio_Tecnico_ABNT_Detalhado.pdf`).

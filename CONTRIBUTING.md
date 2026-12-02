# Guia de Contribuição

Obrigado pelo interesse em contribuir com o projeto **Redes Convolucionais (CUFS CNN)**!

## Padrão de Versionamento e Commits

Este repositório segue:
- **Semantic Versioning ([SemVer](https://semver.org/))**: `MAJOR.MINOR.PATCH`
  - `MAJOR`: mudanças incompatíveis de API/estrutura (ex.: `v2.0.0`).
  - `MINOR`: novas funcionalidades retrocompatíveis.
  - `PATCH`: correções de bugs retrocompatíveis.
- **Conventional Commits**:
  - `feat(escopo): descrição` — nova funcionalidade
  - `fix(escopo): descrição` — correção de bug
  - `docs(escopo): descrição` — documentação
  - `style(escopo): descrição` — formatação sem alteração semântica
  - `refactor(escopo): descrição` — refatoração de código
  - `test(escopo): descrição` — adição ou ajuste de testes
  - `chore(escopo): descrição` — manutenção, dependências, build, release

## Ambiente de Desenvolvimento

```bash
python -m venv .venv
# Ative o ambiente (.venv\Scripts\Activate.ps1 no Windows ou source .venv/bin/activate no Linux)
pip install -e ".[all]"
```

## Portões de Qualidade antes do Commit

1. **Lint e Formatação**:
   ```bash
   ruff check src tests scripts
   ruff format --check src tests scripts
   ```
2. **Testes Automatizados**:
   ```bash
   pytest -v
   ```
3. **Política para Notebooks (`.ipynb`)**:
   - Mantenha toda lógica reutilizável dentro de `src/cufs_cnn/` (Python deve permanecer como linguagem predominante).
   - **Nunca** commite notebooks com outputs ou imagens base64 salvos. Limpe todas as saídas antes de commitar (`jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).

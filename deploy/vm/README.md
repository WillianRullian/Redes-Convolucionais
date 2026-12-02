# Deploy em VM com Jupyter Notebook / JupyterLab

Este guia descreve como subir o projeto em uma máquina virtual (AWS EC2, GCP Compute Engine, Azure VM, Oracle Cloud ou servidor Linux local) mantendo o núcleo de código 100% em Python (`src/cufs_cnn`) e utilizando o notebook leve [`notebooks/cufs_cnn_vm.ipynb`](../../notebooks/cufs_cnn_vm.ipynb) apenas como interface interativa.

---

## Opção A: VM com Docker Compose (Recomendada)

1. Crie o diretório de artefatos (evita permissões de `root` em bind mounts no Linux), copie `.env.example` para `.env` e defina um `JUPYTER_TOKEN` forte (se omitido, o container gera um token aleatório e exibe nos logs):
   ```bash
   mkdir -p artifacts data/raw
   cp .env.example .env
   ```
2. Suba o serviço Jupyter na VM:
   ```bash
   docker compose up --build -d
   ```
3. Verifique os logs e a URL de acesso:
   ```bash
   docker compose logs -f jupyter
   ```
4. Para executar o treinamento sem abrir notebook (modo headless):
   ```bash
   docker compose --profile cli run --rm trainer
   ```

---

## Opção B: VM Linux Bare-Metal (Ubuntu/Debian)

1. Clone o repositório e execute o script de setup:
   ```bash
   git clone https://github.com/WillianRullian/Redes-Convolucionais.git
   cd Redes-Convolucionais
   chmod +x deploy/vm/*.sh
   ./deploy/vm/setup_vm.sh
   ```
2. Inicie o Jupyter na VM:
   ```bash
   export JUPYTER_TOKEN="meu-token-seguro"
   ./deploy/vm/start_jupyter_vm.sh
   ```

### Execução Persistente com `systemd`

1. Copie o projeto para `/opt/Redes-Convolucionais` (ou ajuste `WorkingDirectory`/`ExecStart` em `deploy/vm/cufs-jupyter.service`).
2. Instale e ative o serviço:
   ```bash
   sudo cp deploy/vm/cufs-jupyter.service /etc/systemd/system/cufs-jupyter.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now cufs-jupyter
   sudo systemctl status cufs-jupyter
   ```

---

## Acesso Seguro via Túnel SSH (Recomendado)

Evite expor a porta `8888` diretamente para a internet (`0.0.0.0/0` no Security Group/Firewall). Em vez disso, mantenha a porta fechada externamente e crie um túnel SSH do seu computador local para a VM:

```bash
ssh -N -L 8888:localhost:8888 usuario@IP_DA_VM
```

Com o túnel ativo, acesse localmente no navegador:

```text
http://localhost:8888/lab?token=SEU_JUPYTER_TOKEN
```

E abra `notebooks/cufs_cnn_vm.ipynb`.

---

## Notas para VMs com GPU NVIDIA

- Certifique-se de que o driver NVIDIA e o `nvidia-container-toolkit` (no caso de Docker) estejam instalados no host.
- O TensorFlow 2.16+ suporta CUDA via pacotes pip oficiais em Linux (`tensorflow[and-cuda]` caso queira acelerar com GPU na VM).
- Dentro do notebook, a célula inicial já exibe `tf.config.list_physical_devices("GPU")` para confirmar a detecção.

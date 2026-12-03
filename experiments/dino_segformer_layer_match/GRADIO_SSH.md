# Run the DINO–SegFormer Gradio UI over SSH

Run the server commands from the repository root. Open the SSH tunnel from your Mac.

## 1. Check GPU access on the server

```bash
conda run -n selo python -m pip install -e ".[experiments]"
nvidia-smi
conda run -n selo python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

PyTorch should report `True` and at least one GPU. If it reports `False`, fix CUDA access before starting Gradio.

## 2. Start Gradio on the server

Bind Gradio to the server’s loopback interface:

```bash
HOST=127.0.0.1 PORT=7860 CONDITION=night \
  bash experiments/dino_segformer_layer_match/run_gradio_anchor.sh
```

For a larger input image and similarity panel:

```bash
HOST=127.0.0.1 PORT=7860 CONDITION=night \
  bash experiments/dino_segformer_layer_match/run_gradio_anchor.sh \
    --input_display_height 1050 \
    --panel_display_height 1900 \
    --panel_cell_inches 5.0 \
    --panel_dpi 260
```

## 3. Open the SSH tunnel from your Mac

Use your SSH key, SSH port, and server login:

```bash
ssh -i /path/to/key -p 22 -N \
  -L 7860:127.0.0.1:7860 user@gpu-server
```

Leave the tunnel running and open `http://localhost:7860` in your browser.

If port `7860` is already in use on your Mac, change the forwarding argument to `-L 17860:127.0.0.1:7860` and open `http://localhost:17860`. Gradio still listens on port `7860` on the server.

## 4. Troubleshoot the connection

If the page won’t load, check whether Gradio responds on the server:

```bash
curl -I http://127.0.0.1:7860
ps -ef | rg 'gradio_anchor_app\.py|run_gradio_anchor\.sh'
```

If Gradio responds, check the tunnel on your Mac:

```bash
ps -ef | rg '[s]sh .* -L (7860|17860):127\.0\.0\.1:7860'
```

`SSH_PORT_HINT` only changes the example command printed by the launcher. The `-p` flag in the SSH command on your Mac sets the actual SSH port.
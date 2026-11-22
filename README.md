# Learning Multi-Agent Communication and Cooperative Visual Exploration

```bash
uv --version
uv self update
uv venv --python 3.14

source .venv/bin/activate    # Mac or Ubuntu
# or
.\.venv\Scripts\activate.ps1 # Window
```

```bash
uv pip install -r requirements.txt
```

## Run

```bash
python script.py --mode infer --ckpt checkpoints/best_drone_policy.pt --infer_episodes 5
```

```bash
python script2.py --mode both --episodes 600 --no_render
python script2.py --mode both --episodes 1200
```

```bash
python script3.py --mode train --episodes 600
```
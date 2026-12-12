# Learning Multi-Agent Communication and Cooperative Exploration

![](./core/checkpoints/best_gifs/four_rooms.gif) ![](./core/checkpoints/best_gifs/corridor_rooms.gif)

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

`ma-comm-exp/core/`

```bash
python train.py --mode both --episodes 600
```

```bash
python main.py --mode train --episodes 600 --no_render
python main.py --mode infer --ckpt checkpoints/best_drone_policy.pt
python main.py --mode train --map_type four_rooms
python main.py --mode infer --infer_map pillars
```

```bash
python baseline.py
```

## Project Structure

```md
ma-comm-exp
├── core                                
│   ├── config.py     
│   ├── env.py                # ***
│   ├── infer.py   
│   ├── main.py               # architecture
│   ├── models.py   
│   ├── ppo.py   
│   ├── train.py   
│   ├── utils.py     
│   └── viewer.py            
│
```
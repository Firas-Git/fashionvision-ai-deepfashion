"""Convenient entry point for environment inspection, fitting and evaluation."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

def environment():
    import torch, torchvision, importlib.util
    packages={name:bool(importlib.util.find_spec(name)) for name in ("jupyter","ipykernel","nbclient","streamlit","sklearn","matplotlib","PIL")}
    print(json.dumps({"python":sys.version,"torch":torch.__version__,"torchvision":torchvision.__version__,"cuda_available":torch.cuda.is_available(),"cuda_runtime":torch.version.cuda,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"packages":packages},indent=2))

def train():
    from src.dataset import make_loaders
    from src.models import MLP,CNN
    from src.train import train_model
    from src.utils import plot_history, seed_everything
    import matplotlib.pyplot as plt
    seed_everything()
    train_loader,val_loader,_=make_loaders(download=True)
    for name,model in (("MLP",MLP()),("CNN",CNN())):
        history,_=train_model(model,train_loader,val_loader,name)
        fig=plot_history(history,name); plt.close(fig)

def evaluate():
    from src.dataset import make_loaders
    from src.models import MLP,CNN
    from src.evaluate import evaluate_model,load_checkpoint
    _,_,test_loader=make_loaders(download=True)
    for name,ctor in (("MLP",MLP),("CNN",CNN)):
        path=ROOT/"models"/f"{name.lower()}_best.pt"
        if not path.exists(): raise FileNotFoundError(f"Missing {path}; run `python run_project.py train` first.")
        result=evaluate_model(load_checkpoint(ctor(),path),test_loader,name)
        print(f"{name} official test accuracy={result['accuracy']:.4f}; macro-F1={result['macro_f1']:.4f}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("command",choices=["environment","train","evaluate","all"]); args=parser.parse_args()
    if args.command=="environment": environment()
    elif args.command=="train": train()
    elif args.command=="evaluate": evaluate()
    else: train(); evaluate()

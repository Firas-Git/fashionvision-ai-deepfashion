"""Training loop with validation checkpointing and early stopping."""
import time, torch
from pathlib import Path
from .config import DEVICE, EPOCHS, LEARNING_RATE, PATIENCE, MODEL_DIR, METRICS_DIR, BATCH_SIZE, SEED
from .utils import save_json

def _epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training); loss_sum=correct=total=0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits=model(images); loss=criterion(logits, labels)
            if training: loss.backward(); optimizer.step()
        loss_sum += loss.item()*labels.size(0); correct += (logits.argmax(1)==labels).sum().item(); total += labels.size(0)
    return loss_sum/total, correct/total

def train_model(model, train_loader, val_loader, name, epochs=EPOCHS, lr=LEARNING_RATE, patience=PATIENCE, device=DEVICE):
    model=model.to(device); criterion=torch.nn.CrossEntropyLoss(); optimizer=torch.optim.Adam(model.parameters(), lr=lr)
    history={k:[] for k in ("train_loss","val_loss","train_accuracy","val_accuracy")}; best=float("inf"); stale=0; start=time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        tl,ta=_epoch(model,train_loader,criterion,device,optimizer)
        vl,va=_epoch(model,val_loader,criterion,device)
        for key,value in zip(history,(tl,vl,ta,va)): history[key].append(value)
        print(f"{name} epoch {epoch+1:02d}/{epochs}: train loss={tl:.4f} acc={ta:.4f} | val loss={vl:.4f} acc={va:.4f}")
        if vl < best:
            best=vl; stale=0
            torch.save({"model_name":name,"model_state_dict":model.state_dict(),"epoch":epoch+1,"val_loss":vl,"val_accuracy":va}, MODEL_DIR/f"{name.lower()}_best.pt")
        else:
            stale+=1
            if stale>=patience: print(f"Early stopping after {epoch+1} epochs."); break
    elapsed=time.perf_counter()-start
    save_json({"model":name,"epochs_ran":len(history["train_loss"]),"training_seconds":elapsed,"best_validation_loss":best,"history":history,"device":str(device),"configuration":{"seed":SEED,"batch_size":BATCH_SIZE,"learning_rate":lr,"max_epochs":epochs,"early_stopping_patience":patience,"optimizer":"Adam","loss":"CrossEntropyLoss","train_samples":len(train_loader.dataset),"validation_samples":len(val_loader.dataset)}}, METRICS_DIR/f"{name.lower()}_training.json")
    return history, elapsed

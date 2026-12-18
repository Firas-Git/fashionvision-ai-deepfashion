"""Official test-set evaluation utilities.

Inference timing is amortized forward-pass time per image during batched
inference. It is not single-image end-to-end latency and excludes preprocessing.
"""
import time, torch
import numpy as np
import csv
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from .config import CLASS_NAMES, DEVICE, METRICS_DIR, PREDICTIONS_DIR
from .utils import save_json

def evaluate_model(model, loader, name, device=DEVICE):
    """Evaluate a model; milliseconds_per_image is batched forward time amortized per image."""
    model=model.to(device).eval(); ys=[]; preds=[]; probs=[]; elapsed=0.0; count=0
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device); t=time.perf_counter(); logits=model(x)
            if device.type=="cuda": torch.cuda.synchronize()
            elapsed += time.perf_counter()-t; p=logits.softmax(1).cpu(); preds.extend(p.argmax(1).numpy()); probs.extend(p.numpy()); ys.extend(y.numpy()); count+=len(y)
    precision,recall,f1,_=precision_recall_fscore_support(ys,preds,labels=range(10),zero_division=0)
    result={"model":name,"accuracy":accuracy_score(ys,preds),"macro_precision":float(precision.mean()),"macro_recall":float(recall.mean()),"macro_f1":float(f1.mean()),"per_class":{CLASS_NAMES[i]:{"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i])} for i in range(10)},"classification_report":classification_report(ys,preds,target_names=CLASS_NAMES,output_dict=True,zero_division=0),"confusion_matrix":confusion_matrix(ys,preds,labels=range(10)).tolist(),"inference_seconds":elapsed,"milliseconds_per_image":1000*elapsed/count,"labels":ys,"predictions":preds,"probabilities":probs}
    METRICS_DIR.mkdir(parents=True,exist_ok=True); save_json({k:v for k,v in result.items() if k not in ("labels","predictions","probabilities")}, METRICS_DIR/f"{name.lower()}_test_metrics.json")
    PREDICTIONS_DIR.mkdir(parents=True,exist_ok=True)
    with (PREDICTIONS_DIR/f"{name.lower()}_test_predictions.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.writer(handle); writer.writerow(["image_index","true_label_id","true_label","predicted_label_id","predicted_label","confidence"])
        for i,(truth,prediction,scores) in enumerate(zip(ys,preds,probs)):
            writer.writerow([i,truth,CLASS_NAMES[truth],prediction,CLASS_NAMES[prediction],f"{max(scores):.8f}"])
    return result

def load_checkpoint(model, path, device=DEVICE):
    checkpoint=torch.load(path,map_location=device,weights_only=True); model.load_state_dict(checkpoint["model_state_dict"]); return model

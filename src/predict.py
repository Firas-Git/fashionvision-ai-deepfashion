"""Single-image inference with input checks and post-hoc OOD rejection."""
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from .models import build_model
from .evaluate import load_checkpoint
from .config import CLASS_NAMES, DEVICE, MODEL_DIR
from .ood import (
    feature_distance,
    get_model_threshold,
    load_calibration,
    open_image,
    penultimate_features,
    reject_reasons,
    validate_image,
)

def preprocess_image(image):
    image = open_image(image)
    image=ImageOps.grayscale(image).resize((28,28),Image.Resampling.LANCZOS)
    # Estimate polarity from all four corners rather than a single pixel.
    import numpy as np
    arr=np.asarray(image)
    corners=np.concatenate((arr[:2,:2].ravel(),arr[:2,-2:].ravel(),arr[-2:,:2].ravel(),arr[-2:,-2:].ravel()))
    if corners.mean()>127: image=ImageOps.invert(image)
    return transforms.Normalize((0.5,),(0.5,))(transforms.ToTensor()(image)).unsqueeze(0)

def predict_image(image, model_name="cnn", checkpoint_path=None, device=DEVICE, confidence_threshold=None, calibration=None):
    """Predict one upload; return an explicit unsupported result when rejected."""
    try:
        image = open_image(image)
    except ValueError as exc:
        return {"supported":False,"status":"unsupported","rejection_reasons":[str(exc)],"confidence":None,"class_name":None,"probabilities":None}
    valid, reason = validate_image(image)
    if not valid:
        return {"supported":False,"status":"unsupported","rejection_reasons":[reason],"confidence":None,"class_name":None,"probabilities":None}

    path=checkpoint_path or MODEL_DIR/f"{model_name.lower()}_best.pt"
    model=build_model(model_name); model=load_checkpoint(model,path,device).to(device).eval()
    calibration = calibration if calibration is not None else load_calibration()
    model_calibration = calibration.get("models",{}).get(model_name.lower(),{})
    threshold = float(confidence_threshold if confidence_threshold is not None else get_model_threshold(model_name,calibration))
    tensor=preprocess_image(image).to(device)
    with torch.inference_mode():
        logits=model(tensor)
        probs=logits.softmax(1)[0]
        index=int(probs.argmax().item())
        confidence=float(probs[index].item())
        features=penultimate_features(model,tensor,model_name)
        if model_calibration:
            distance=float(feature_distance(features,torch.tensor([index],device=device),model_calibration)[0].item())
            reasons=reject_reasons(confidence,index,distance,model_calibration,threshold)
        else:
            distance=None
            reasons=["OOD validation calibration is unavailable"]
    accepted=not reasons
    probability_list=probs.cpu().tolist()
    return {
        "supported":accepted,
        "status":"supported" if accepted else "unsupported",
        "rejection_reasons":reasons,
        "class_id":index if accepted else None,
        "class_name":CLASS_NAMES[index] if accepted else None,
        "confidence":confidence,
        "confidence_threshold":threshold,
        "feature_distance":distance,
        "probabilities":dict(zip(CLASS_NAMES,probability_list)) if accepted else None,
    }

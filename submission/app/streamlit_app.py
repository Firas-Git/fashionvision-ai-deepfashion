"""Local FashionVision AI demo. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import streamlit as st
import pandas as pd
from src.config import CLASS_NAMES, MODEL_DIR, DEVICE
from src.predict import predict_image
from src.ood import load_calibration, open_image, validate_image

def _clear_uploaded_image(key):
    st.session_state[key] = None

st.set_page_config(page_title="FashionVision AI",page_icon="👗",layout="wide")
st.title("FashionVision AI")
st.subheader("Deep learning based Fashion-MNIST image classification")
st.markdown("Explore a locally trained neural network that recognizes ten clothing categories. Upload a grayscale clothing image to inspect its predicted class and probability distribution.")
with st.sidebar:
    st.header("About this project")
    st.write("Fashion-MNIST contains 28 × 28 grayscale images. This educational demo resizes and converts uploads to grayscale before inference.")
    st.caption(f"Runtime device: {DEVICE}")
    st.warning("Softmax confidence is not a guarantee that an image is in-distribution. The app combines a validation-calibrated confidence cutoff with a feature-distance check and basic image validation; OOD false accepts and valid-image rejections remain possible.")
    task = st.radio("Project", ("Fashion-MNIST", "DeepFashion"))

if task == "DeepFashion":
    from src.config import DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_CHECKPOINT_DIR
    from src.deepfashion import annotation_metadata, build_deepfashion_model
    from src.deepfashion_ood import (CALIBRATION_PATH, assess_deepfashion_output,
                                     load_deepfashion_calibration, penultimate_features,
                                     validate_deepfashion_image)
    from torchvision import transforms
    import torch
    import hashlib
    deep_models = [name for name in ("mlp", "cnn", "resnet18") if (DEEPFASHION_CHECKPOINT_DIR / f"{name}_best.pt").is_file()]
    st.subheader("DeepFashion category and attribute prediction")
    st.info("Upload a clear image of a clothing item. Documents, text, screenshots, landscapes, animals, unrelated objects, and ambiguous images may be rejected or flagged for review.")
    st.info("Training images are cropped using the dataset's annotated clothing boxes. Uploaded images have no box annotation and are resized as provided, so framing and background differences can affect these predictions.")
    if not deep_models:
        st.warning("No DeepFashion checkpoint is available. The Fashion-MNIST checkpoints cannot be used for this task.")
        st.code("python scripts/run_deepfashion.py train --model resnet18")
        st.stop()
    deep_name = st.selectbox("DeepFashion model", deep_models)
    checkpoint_path = DEEPFASHION_CHECKPOINT_DIR / f"{deep_name}_best.pt"
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        categories = checkpoint.get("category_names")
        attributes = checkpoint.get("attribute_names")
        if not categories or not attributes:
            raise ValueError("Checkpoint is missing its category or attribute label map.")
        category_file = DEEPFASHION_ANNOTATIONS_DIR / "list_category_cloth.txt"
        attribute_file = DEEPFASHION_ANNOTATIONS_DIR / "list_attr_cloth.txt"
        if category_file.is_file() and attribute_file.is_file():
            local_categories, local_attributes = annotation_metadata(DEEPFASHION_ANNOTATIONS_DIR)
            if categories != local_categories or attributes != local_attributes:
                raise ValueError("Checkpoint label maps do not match the locally configured annotations.")
    except Exception as exc:
        st.error(f"Could not load the DeepFashion checkpoint and label maps: {exc}")
        st.stop()
    st.write(f"Checkpoint label maps: {len(categories)} categories and {len(attributes)} attributes.")
    if not (category_file.is_file() and attribute_file.is_file()):
        st.caption("Local annotations are not installed. The saved checkpoint label maps are used for inference; annotations and images are required only for dataset validation or training.")
    deep_upload = st.file_uploader("Upload a clothing image", type=["png", "jpg", "jpeg", "bmp"], key="deepfashion_upload")
    if deep_upload:
        try:
            deep_image = open_image(deep_upload).convert("RGB")
            st.image(deep_image, caption="Uploaded clothing image", width="stretch")
            quality, quality_reason = validate_deepfashion_image(deep_image)
            calibration = load_deepfashion_calibration()
            if quality == "rejected":
                st.error("Unsupported image")
                st.write("This image does not appear to contain a recognizable clothing item. Please upload a clear image of clothing.")
                st.caption(quality_reason)
            elif not calibration:
                st.warning("DeepFashion image screening is not calibrated, so the app will not show a clothing prediction.")
                st.caption(f"Run `python scripts/calibrate_deepfashion_ood.py` with the local validation dataset. Expected calibration file: {CALIBRATION_PATH}")
            else:
                gate_checkpoint_path = DEEPFASHION_CHECKPOINT_DIR / "resnet18_best.pt"
                gate_checkpoint = torch.load(gate_checkpoint_path, map_location=DEVICE, weights_only=True)
                if gate_checkpoint.get("category_names") != categories:
                    raise ValueError("ResNet18 OOD gate category map does not match the selected checkpoint.")
                expected_hash = calibration.get("checkpoint_sha256")
                actual_hash = hashlib.sha256(gate_checkpoint_path.read_bytes()).hexdigest()
                if expected_hash and actual_hash != expected_hash:
                    raise ValueError("OOD calibration does not match the installed ResNet18 checkpoint.")
                prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                           transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
                tensor = prep(deep_image).unsqueeze(0).to(DEVICE)
                gate_model = build_deepfashion_model("resnet18", len(categories), len(attributes)).to(DEVICE)
                gate_model.load_state_dict(gate_checkpoint["model_state_dict"])
                gate_model.eval()
                with torch.inference_mode():
                    features = penultimate_features(gate_model, tensor)
                    gate_logits = gate_model.category_head(features)
                    screen = assess_deepfashion_output(deep_image, gate_logits, features, calibration)

                    if screen["status"] == "rejected":
                        st.error("Unsupported image")
                        st.write("This image does not appear to contain a recognizable clothing item. Please upload a clear image of clothing.")
                        st.caption("Screening reason(s): " + ", ".join(screen["reasons"]))
                    elif screen["status"] == "warning":
                        st.warning("Ambiguous image: clothing could not be identified reliably. Please try a clearer image of one clothing item.")
                        st.caption("Screening reason(s): " + ", ".join(screen["reasons"]))
                    else:
                        if deep_name == "resnet18":
                            category_logits = gate_logits
                            attribute_logits = gate_model.attribute_head(features)
                        else:
                            model = build_deepfashion_model(deep_name, len(categories), len(attributes)).to(DEVICE)
                            model.load_state_dict(checkpoint["model_state_dict"])
                            model.eval()
                            category_logits, attribute_logits = model(tensor)
                        category_scores = category_logits.softmax(1)[0].cpu()
                        attribute_scores = attribute_logits.sigmoid()[0].cpu()
                        predicted = int(category_scores.argmax())
                        st.metric("Predicted category", categories[predicted], f"Model score {category_scores[predicted]:.1%}")
                        st.caption("OOD screening is a conservative heuristic, not a guarantee. A model score is not a probability that an upload belongs to DeepFashion.")
                        st.write("Highest-scoring attributes")
                        top = sorted(enumerate(attribute_scores.tolist()), key=lambda pair: pair[1], reverse=True)[:10]
                        st.write(", ".join(f"{attributes[i]} ({score:.0%})" for i, score in top))
            st.button("Upload another image", key="clear_deepfashion_upload", on_click=_clear_uploaded_image, args=("deepfashion_upload",))
        except Exception as exc:
            st.error("Could not safely process this image; no clothing prediction was shown.")
            st.caption(str(exc))
            st.button("Upload another image", key="clear_deepfashion_upload_error", on_click=_clear_uploaded_image, args=("deepfashion_upload",))
    st.stop()

st.subheader("Fashion-MNIST clothing classification")
available=[m for m in ("CNN","MLP") if (MODEL_DIR/f"{m.lower()}_best.pt").exists()]
if not available:
    st.error("No trained checkpoints found. Run `python run_project.py train` first.")
    st.stop()
col1,col2=st.columns([1,1])
with col1:
    model_name=st.selectbox("Model",available)
    upload=st.file_uploader("Upload an image",type=["png","jpg","jpeg","bmp"])
    st.info("For the closest match to training data, use a centered clothing item on a plain background.")
    calibration=load_calibration()
    model_calibration=calibration.get("models",{}).get(model_name.lower())
    if model_calibration:
        calibrated=float(model_calibration["confidence_threshold"])
        confidence_threshold=st.slider("Minimum softmax confidence",min_value=0.0,max_value=1.0,value=calibrated,step=0.001,format="%.3f")
        st.caption(f"Reference cutoff is the 5th percentile of validation confidence. Validation acceptance with both checks: {model_calibration['validation_acceptance_rate']:.1%}.")
    else:
        confidence_threshold=None
        st.error("OOD calibration is missing. Run `python scripts/calibrate_ood.py` before using image predictions.")
with col2:
    if upload:
        try:
            image=open_image(upload)
        except ValueError as exc:
            st.error("Unsupported Image")
            st.write("This image may not belong to one of the ten Fashion-MNIST categories. Please upload a single clothing item.")
            st.caption(str(exc))
        else:
            st.image(image,caption="Uploaded image",width="stretch")
            valid,validation_reason=validate_image(image)
            if not valid:
                st.error("Unsupported Image")
                st.write("This image may not belong to one of the ten Fashion-MNIST categories. Please upload a single clothing item.")
                st.caption(validation_reason)
            elif model_calibration:
                result=predict_image(image,model_name,confidence_threshold=confidence_threshold,calibration=calibration)
                if not result["supported"]:
                    st.error("Unsupported Image")
                    st.write("This image may not belong to one of the ten Fashion-MNIST categories. Please upload a single clothing item.")
                    st.caption("Screening reason(s): " + ", ".join(result["rejection_reasons"]))
                else:
                    st.metric("Prediction",result["class_name"],f"Confidence {result['confidence']:.1%}")
                    ranking=sorted(result["probabilities"].items(),key=lambda item:item[1],reverse=True)
                    st.write(f"The model assigns its highest score to **{ranking[0][0]}** ({ranking[0][1]:.1%}); the next highest score is **{ranking[1][0]}** ({ranking[1][1]:.1%}).")
                    chart=pd.DataFrame({"Category":list(result["probabilities"]),"Probability":list(result["probabilities"].values())}).set_index("Category")
                    st.bar_chart(chart)
                    st.caption("Softmax is not a calibrated probability of belonging to Fashion-MNIST. Rejection is a heuristic and can make false accepts or false rejections.")
st.divider()
st.markdown("**Categories:** "+" · ".join(CLASS_NAMES))
st.caption("Models are trained from scratch on the official Fashion-MNIST training split. The official test set is reserved for final evaluation.")

import torch
from src.models import CNN
from src.predict import predict_image, preprocess_image
from PIL import Image

def test_preprocess_uploaded_image():
    x=preprocess_image(Image.new("RGB",(80,40),(20,20,20)))
    assert x.shape==(1,1,28,28)
    assert torch.isfinite(x).all()

def test_checkpoint_loading(tmp_path):
    from src.evaluate import load_checkpoint
    model=CNN(); path=tmp_path/"checkpoint.pt"
    torch.save({"model_state_dict":model.state_dict()},path)
    loaded=load_checkpoint(CNN(),path)
    assert loaded(torch.randn(1,1,28,28)).shape==(1,10)

def test_prediction_function_with_checkpoint(tmp_path):
    from src.predict import predict_image
    model=CNN(); path=tmp_path/"cnn.pt"
    torch.save({"model_state_dict":model.state_dict()},path)
    result=predict_image(Image.new("L",(28,28),100),"cnn",path)
    assert result["status"] in {"supported","unsupported"}
    if result["supported"]:
        assert 0 <= result["class_id"] < 10
        assert len(result["probabilities"])==10
        assert abs(sum(result["probabilities"].values())-1)<1e-5
    else:
        assert result["class_name"] is None
        assert result["probabilities"] is None

def test_blank_image_rejected_without_category():
    result=predict_image(Image.new("RGB",(128,128),(255,255,255)),"cnn")
    assert not result["supported"]
    assert result["class_name"] is None
    assert "blank" in result["rejection_reasons"][0].lower()

def test_corrupt_image_rejected_helpfully():
    import io
    result=predict_image(io.BytesIO(b"not an image"),"cnn")
    assert not result["supported"]
    assert result["class_name"] is None
    assert "readable image" in result["rejection_reasons"][0]

"""Run the requested illustrative examples through the actual CNN checkpoint."""
from pathlib import Path
import json
import sys
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import METRICS_DIR
from src.predict import predict_image


cases = [
    ("sneaker", ROOT/"tests/fixtures/fashion_mnist/sneaker.png", "Sneaker"),
    ("dress", ROOT/"tests/fixtures/fashion_mnist/dress.png", "Dress"),
    ("bag", ROOT/"tests/fixtures/fashion_mnist/bag.png", "Bag"),
    ("dog", ROOT/"tests/fixtures/ood/dog.jpg", "Unknown / Unsupported Image"),
    ("car", ROOT/"tests/fixtures/ood/car.jpg", "Unknown / Unsupported Image"),
    ("landscape", ROOT/"tests/fixtures/ood/landscape.jpg", "Unknown / Unsupported Image"),
]
rows=[]
for name,path,expected in cases:
    result=predict_image(Image.open(path),"cnn")
    displayed=result["class_name"] if result["supported"] else "Unknown / Unsupported Image"
    row={"case":name,"expected_ui_result":expected,"actual_ui_result":displayed,"supported":result["supported"],"confidence":result["confidence"],"confidence_threshold":result.get("confidence_threshold"),"feature_distance":result.get("feature_distance"),"rejection_reasons":result["rejection_reasons"]}
    rows.append(row)
    print(f"{name}: {displayed}; confidence={result['confidence']:.4f}; reasons={result['rejection_reasons']}")

blank=Image.new("RGB",(128,128),(255,255,255))
result=predict_image(blank,"cnn")
displayed=result["class_name"] if result["supported"] else "Unknown / Unsupported Image"
rows.append({"case":"blank","expected_ui_result":"Unsupported Image","actual_ui_result":displayed,"supported":result["supported"],"confidence":result["confidence"],"confidence_threshold":result.get("confidence_threshold"),"feature_distance":result.get("feature_distance"),"rejection_reasons":result["rejection_reasons"]})
print(f"blank: {displayed}; reasons={result['rejection_reasons']}")

output=METRICS_DIR/"ood_example_results.json"
output.write_text(json.dumps({"model":"CNN","checkpoint":"models/cnn_best.pt (read only)","note":"Small illustrative smoke test, not a representative OOD benchmark.","results":rows},indent=2),encoding="utf-8")
print(f"Recorded actual predictions in {output}")

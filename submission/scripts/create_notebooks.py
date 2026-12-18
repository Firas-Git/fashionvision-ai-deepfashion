"""Create the seven linked, execution-ready project notebooks."""
from pathlib import Path
import nbformat as nbf

OUT=Path(__file__).resolve().parents[1]/"notebooks"
OUT.mkdir(exist_ok=True)
def md(s): return nbf.v4.new_markdown_cell(s.strip())
def code(s): return nbf.v4.new_code_cell(s.strip())
common='''from pathlib import Path\nimport sys\nROOT=Path.cwd()\nif not (ROOT/"src").exists(): ROOT=ROOT.parent\nsys.path.insert(0,str(ROOT))\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt, torch\nfrom src.config import CLASS_NAMES, DEVICE, DATA_DIR, MODEL_DIR, FIGURES_DIR\nfrom src.utils import seed_everything\nseed_everything()\nFIGURES_DIR.mkdir(parents=True,exist_ok=True)\nprint(f"Project root: {ROOT} | Device: {DEVICE} | Torch: {torch.__version__}")'''
intro=[md("""# FashionVision AI — Deep Learning Based Fashion Image Classification

## 1. Problem and motivation
Clothing catalogs contain many images that need consistent category labels. This project studies whether small neural networks can classify grayscale garment images automatically. The task is a ten-class supervised image classification problem.

## 2. Objectives
1. Explore Fashion-MNIST and its class balance and image statistics.
2. Build reproducible preprocessing and a train/validation split from the official training partition.
3. Implement an MLP baseline and a custom CNN from scratch.
4. Compare models on the untouched official test partition using standard classification metrics.
5. Demonstrate inference in a local Streamlit interface.

## 3. Deep learning and image classification
A neural network learns parameters by minimizing a loss between its class scores and known labels. For each image, the classifier outputs ten logits; softmax converts them to a probability distribution. Cross-entropy loss penalizes low probability assigned to the true class. Image classification assigns one label to an entire image.

## 4. Dataset and proposed methodology
Fashion-MNIST contains 70,000 grayscale 28×28 images in ten categories. The official training partition has 60,000 examples and the test partition has 10,000. We reserve 6,000 training-partition examples for validation. No test data informs model fitting, checkpoint choice, or hyperparameters.

## 5. Workflow
```mermaid\nflowchart LR\nA[Official training data] --> B[Train/validation split]\nB --> C[Fit MLP and CNN]\nC --> D[Select best validation checkpoint]\nD --> E[Single final test evaluation]\nE --> F[Report, figures, demo]\n```\n
## 6. Deliverables
Seven executed notebooks, reusable source modules, trained checkpoints, JSON metrics, figures, an academic report, tests, and a local application. Results are reported only after execution; unavailable artifacts are never replaced with invented values.

### Conclusion
The experiment is designed to compare a fully connected baseline with a spatially structured convolutional model under the same split and evaluation protocol.""")]

nb2=[md("""# 02 — Dataset Exploration

## 1. Load and inspect Fashion-MNIST
Fashion-MNIST provides fixed-size grayscale images and integer class identifiers. We load the official training and test partitions directly through torchvision and inspect their raw structure before normalization."""),code(common+'''\nfrom torchvision.datasets import FashionMNIST\ntrain_raw=FashionMNIST(DATA_DIR,train=True,download=True)\ntest_raw=FashionMNIST(DATA_DIR,train=False,download=True)\nprint(f"Training: {len(train_raw):,}; official test: {len(test_raw):,}")\nprint(f"Image shape: {tuple(train_raw.data.shape[1:])}; classes: {len(CLASS_NAMES)}")\nprint(dict(enumerate(CLASS_NAMES)))'''),md("""## 2. Class balance and representative examples
Every class has the same number of records in the official training data. The grid below gives concrete examples from all ten labels."""),code('''counts=np.bincount(train_raw.targets.numpy(),minlength=10)\nfig,axes=plt.subplots(1,2,figsize=(15,4))\naxes[0].bar(CLASS_NAMES,counts); axes[0].tick_params(axis="x",rotation=60); axes[0].set_ylabel("Images"); axes[0].set_title("Training class distribution")\naxes[1].axis("off"); axes[1].text(.05,.7,f"Samples: {len(train_raw):,}\\nClasses: {len(CLASS_NAMES)}\\nPer class: {int(counts[0]):,}",fontsize=14)\nfig.tight_layout(); fig.savefig(FIGURES_DIR/"class_distribution.png",dpi=160); plt.show()\nfig,axes=plt.subplots(2,5,figsize=(11,5))\nfor label,ax in enumerate(axes.flat):\n idx=int((train_raw.targets==label).nonzero()[0][0]); ax.imshow(train_raw.data[idx],cmap="gray"); ax.set_title(CLASS_NAMES[label]); ax.axis("off")\nfig.suptitle("One example per class"); fig.tight_layout(); fig.savefig(FIGURES_DIR/"class_examples.png",dpi=160); plt.show()\nprint("Counts per class:",counts.tolist(),"; balanced:",bool(np.all(counts==counts[0])))'''),md("""## 3. Pixel intensity distribution
Pixel values are unsigned integers in [0,255]. The histogram shows a large background mass and a broad range of garment intensities, supporting a simple linear rescaling for neural network input."""),code('''pixels=train_raw.data.numpy().ravel()\nplt.figure(figsize=(7,4)); plt.hist(pixels,bins=32,color="slateblue"); plt.xlabel("Raw intensity (0–255)"); plt.ylabel("Pixel count"); plt.title("Pixel intensity distribution"); plt.savefig(FIGURES_DIR/"pixel_intensity.png",dpi=160); plt.show()\nprint(f"Observed range: {pixels.min()}–{pixels.max()}, mean={pixels.mean():.2f}, std={pixels.std():.2f}")'''),md("""### Conclusion
The dataset has 60,000 training and 10,000 official test examples, 28×28 images, and ten balanced labels. This notebook reads labels and samples only; no model is fit here.""")]

nb3=[md("""# 03 — Data Preprocessing

## 1. Tensor conversion and normalization
`ToTensor` converts grayscale pixels to floating point values in [0,1]. Normalization with mean 0.5 and standard deviation 0.5 maps these values to [-1,1], which keeps the input scale centered around zero.

## 2. Train/validation split and loaders
Only the official training partition is split. A fixed generator seed makes the 54,000/6,000 partition reproducible; the official test loader remains separate and unshuffled."""),code(common+'''\nfrom src.dataset import make_loaders, get_transform\ntrain_loader,val_loader,test_loader=make_loaders(download=True)\nprint("Subset sizes:",len(train_loader.dataset),len(val_loader.dataset),"; untouched test:",len(test_loader.dataset))\nx,y=next(iter(train_loader)); print("Batch tensors:",tuple(x.shape),tuple(y.shape),"input range:",(x.min().item(),x.max().item()))\nassert x.shape[1:]==(1,28,28) and y.min()>=0 and y.max()<10'''),md("""## 3. Visualize normalized data and verify labels
Shuffling changes training order each epoch and reduces order effects. Validation and test loaders remain stable for repeatable measurement. A batch size of 128 balances gradient noise and memory use on a modest GPU."""),code('''fig,axes=plt.subplots(2,5,figsize=(10,4))\nfor image,label,ax in zip(x[:10],y[:10],axes.flat):\n ax.imshow(image.squeeze().numpy(),cmap="gray",vmin=-1,vmax=1); ax.set_title(CLASS_NAMES[label]); ax.axis("off")\nfig.suptitle("Normalized training batch"); fig.tight_layout(); fig.savefig(FIGURES_DIR/"normalized_batch.png",dpi=160); plt.show()\nprint("Labels in batch:",[(int(i),CLASS_NAMES[int(i)]) for i in y[:10]])'''),md("""### Conclusion
The source data module provides one shared transformation, seeded split, and Windows-safe `num_workers=0` DataLoaders. The official test data remains outside the optimization and validation steps.""")]

nb4=[md("""# 04 — Model Development

## 1. MLP baseline
An MLP flattens each image into 784 features, then applies dense layers, ReLU nonlinearities, dropout, and a ten-logit output. It is a useful baseline but does not directly encode image neighborhood structure.

## 2. Custom CNN
Convolutions apply learned local filters, producing feature maps that respond to visual patterns. ReLU adds nonlinearity; max pooling reduces spatial resolution. Batch normalization stabilizes intermediate activations and dropout regularizes the classifier head. No pretrained weights are used.

## 3. Shared objective
Cross-entropy compares output logits with integer labels. Adam updates parameters using adaptive first and second moment estimates. Both architectures consume `[batch, 1, 28, 28]` and produce ten logits."""),code(common+'''\nfrom src.models import MLP,CNN\nmodels={"MLP":MLP(),"CNN":CNN()}\nfor name,model in models.items():\n output=model(torch.zeros(2,1,28,28)); params=sum(p.numel() for p in model.parameters() if p.requires_grad)\n print(f"{name}: output={tuple(output.shape)}, trainable parameters={params:,}")\n print(model)'''),md("""### Conclusion
The MLP is the non-spatial baseline. The CNN's filters and pooling preserve local structure and allow it to build hierarchical visual features. The next notebook trains both using identical data partitions.""")]

nb5=[md("""# 05 — Model Training

## 1. Reproducible optimization
We train both from scratch with Adam, cross-entropy, batch size 128, and a validation-selected checkpoint. Training and validation loss/accuracy are recorded each epoch. Early stopping limits wasted computation after validation loss stops improving. The test partition is not accessed in this notebook."""),code(common+'''\nfrom src.dataset import make_loaders\nfrom src.models import MLP,CNN\nfrom src.train import train_model\nfrom src.utils import plot_history,save_json\ntrain_loader,val_loader,test_loader=make_loaders(download=True)\nassert len(train_loader.dataset)==54000 and len(val_loader.dataset)==6000\ntraining_histories={}\nfor name,model in (("MLP",MLP()),("CNN",CNN())):\n history,seconds=train_model(model,train_loader,val_loader,name,epochs=10,lr=1e-3,patience=3)\n training_histories[name]=history\n fig=plot_history(history,name); plt.show(); plt.close(fig)\n print(f"{name} fit time: {seconds:.1f} seconds; best val accuracy={max(history['val_accuracy']):.4f}")'''),md("""## 2. Interpret the learning curves
Training metrics indicate fit to the optimization subset; validation metrics estimate generalization to held-out examples from the same official training partition. The best-validation weights are saved under `models/` and are selected without consulting test results.

### Conclusion
Training artifacts include the best checkpoint for each model, per-epoch histories, elapsed time, and saved learning curves. Final comparison is performed only in notebook 06.""")]

nb6=[md("""# 06 — Model Evaluation

## 1. Final test protocol
The official 10,000-image test set is evaluated once per selected checkpoint. Accuracy measures overall correctness; macro precision, recall, and F1 weight each class equally. Confusion matrices and per-class reports help locate category-specific errors. Inference timing measures forward-pass time over batches."""),code(common+'''\nfrom src.dataset import make_loaders\nfrom src.models import MLP,CNN\nfrom src.evaluate import evaluate_model,load_checkpoint\nfrom src.utils import plot_history\nfrom sklearn.metrics import ConfusionMatrixDisplay\ntrain_loader,val_loader,test_loader=make_loaders(download=True)\nresults={}\nfor name,constructor in (("MLP",MLP),("CNN",CNN)):\n model=load_checkpoint(constructor(),MODEL_DIR/f"{name.lower()}_best.pt")\n results[name]=evaluate_model(model,test_loader,name)\n r=results[name]; print(f"{name}: accuracy={r['accuracy']:.4f}, macro-F1={r['macro_f1']:.4f}, inference={r['milliseconds_per_image']:.4f} ms/image")\n print(pd.DataFrame(r["classification_report"]).T.round(3).to_string())\n fig,ax=plt.subplots(figsize=(8,7)); ConfusionMatrixDisplay(np.array(r["confusion_matrix"]),display_labels=CLASS_NAMES).plot(ax=ax,xticks_rotation=60,cmap="Blues",colorbar=False); ax.set_title(f"{name} official test confusion matrix"); fig.tight_layout(); fig.savefig(FIGURES_DIR/f"{name.lower()}_confusion_matrix.png",dpi=160); plt.show(); plt.close(fig)'''),md("""## 2. Objective comparison and example errors
The same untouched test examples are used for each model. We compare aggregate metrics, show representative correct and incorrect CNN cases, and inspect class-level confusion. Results below are generated from actual checkpoint predictions."""),code('''comparison=pd.DataFrame([{k:r[k] for k in ("accuracy","macro_precision","macro_recall","macro_f1","milliseconds_per_image")} for r in results.values()],index=list(results))\ndisplay(comparison.round(4))\nax=comparison[["accuracy","macro_f1"]].plot(kind="bar",ylim=(0,1),ylabel="Score",title="Official test model comparison",rot=0); ax.figure.tight_layout(); ax.figure.savefig(FIGURES_DIR/"model_comparison.png",dpi=160); plt.show()\nbest_name=max(results,key=lambda n:results[n]["accuracy"]); print("Best accuracy:",best_name)\nr=results[best_name]; labels=np.array(r["labels"]); pred=np.array(r["predictions"]);\n# Recover original test images for examples; output from loader has stable dataset order.\nall_images=torch.cat([batch for batch,_ in test_loader]).numpy()\nfor kind,mask in (("Correct",pred==labels),("Incorrect",pred!=labels)):\n ids=np.flatnonzero(mask)[:10]; fig,axes=plt.subplots(2,5,figsize=(11,4))\n for i,ax in zip(ids,axes.flat): ax.imshow(all_images[i,0],cmap="gray",vmin=-1,vmax=1); ax.set_title(f"T:{CLASS_NAMES[labels[i]]}\\nP:{CLASS_NAMES[pred[i]]}",fontsize=8); ax.axis("off")\n fig.suptitle(f"{best_name}: {kind} examples"); fig.tight_layout(); fig.savefig(FIGURES_DIR/f"{kind.lower()}_examples.png",dpi=160); plt.show(); plt.close(fig)\nprint("Interpretation: CNN captures local spatial features; class-level confusions remain visible in the matrix and report.")'''),md("""### Conclusion
This is the first point at which the official test set is used. The recorded metrics, confusion matrices, and comparisons form the empirical basis for the final conclusions and written report.""")]

nb7=[md("""# 07 — Final Conclusions

## 1. Evidence-based summary
This notebook reads the metrics generated by notebooks 05 and 06. It does not substitute assumed values when artifacts are missing."""),code(common+'''\nimport json\nfrom src.config import METRICS_DIR\nrecords={}\nfor name in ("mlp","cnn"):\n path=METRICS_DIR/f"{name}_test_metrics.json"\n if path.exists(): records[name.upper()]=json.loads(path.read_text())\nif records:\n table=pd.DataFrame([{ "Model":k,"Accuracy":v["accuracy"],"Macro precision":v["macro_precision"],"Macro recall":v["macro_recall"],"Macro F1":v["macro_f1"]} for k,v in records.items()]).set_index("Model")\n display(table.round(4)); best=max(records,key=lambda k:records[k]["accuracy"]); print(f"Best test accuracy: {best} ({records[best]['accuracy']:.4f})")\nelse:\n print("Actual test metrics are unavailable. Execute notebooks 05 and 06 to create metrics before interpreting model performance.")'''),md("""## 2. Discussion, limits, and next steps
The CNN is expected to benefit from spatial inductive bias, but conclusions must follow the generated test metrics above. The dataset uses small grayscale catalog-like images; results do not imply reliable recognition of arbitrary real-world photographs. The held-out test is a single fixed benchmark, and no data augmentation or extensive hyperparameter search was used.

Possible next steps include controlled augmentation, learning-rate schedules, calibration analysis, repeated seeded runs, and testing on a separately collected real-image dataset with appropriate consent and labels.

## 3. Final conclusion
The project establishes a reproducible baseline comparison with a clear separation between model selection and final evaluation. The source modules, checkpoints, report, and local demo make the experiment inspectable and repeatable.""")]

books=[("01_Project_Introduction.ipynb",intro),("02_Dataset_Exploration.ipynb",nb2),("03_Data_Preprocessing.ipynb",nb3),("04_Model_Development.ipynb",nb4),("05_Model_Training.ipynb",nb5),("06_Model_Evaluation.ipynb",nb6),("07_Final_Conclusions.ipynb",nb7)]
for filename,cells in books:
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3 (FashionVisionAI)","language":"python","name":"fashionvisionai"},"language_info":{"name":"python","version":"3.11"}})
    nbf.write(nb,OUT/filename)
    print("Created",filename)

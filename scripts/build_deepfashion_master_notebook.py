from pathlib import Path
import nbformat
cells=[]
def md(s): cells.append(nbformat.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbformat.v4.new_code_cell(s.strip()))
md(r'''# FashionVision AI — DeepFashion Complete Project

### Category Classification and Multi-Label Attribute Prediction

**Deep Learning & Computer Vision · Academic presentation**  
**Models:** MLP · Custom CNN · ResNet18  |  **Status:** genuine three-epoch baselines; attribute prediction remains weak.

This single notebook presents the completed DeepFashion work. It reads saved results and checkpoints; **training is disabled by default**. Figures and examples are derived from local project data. No result is illustrative or fabricated.

## Contents

1. [Project introduction](#section-1--project-introduction) · 2. [Dataset](#section-2--dataset-description) · 3. [Exploration](#section-3--dataset-exploration-and-analysis) · 4. [Preprocessing](#section-4--data-preprocessing) · 5. [Architectures](#section-5--model-architectures) · 6. [Multi-task learning](#section-6--multi-task-learning) · 7. [Training](#section-7--training-methodology) · 8. [Evaluation](#section-8--model-evaluation) · 9. [Discussion](#section-9--results-interpretation-and-discussion) · 10. [Inference](#section-10--prediction-demonstration) · 11. [Application](#section-11--streamlit-application) · 12. [Limitations](#section-12--limitations-and-future-improvements) · 13. [Conclusion](#section-13--final-conclusion) · 14. [References](#section-14--references)

Run from the notebook folder or project root. If raw data is missing, checkpoint metrics and history sections remain usable; dataset-dependent cells display a clear prerequisite message.''')
md(r'''## Section 1 — Project Introduction

Fashion-MNIST was the original educational baseline: small, centered grayscale images in ten balanced classes. For the final computer-vision study, the approved DeepFashion Category and Attribute Prediction benchmark adds real fashion photos, 50 categories, 1,000 labels, bounding boxes, varied poses/backgrounds, and long-tail label support. The project predicts **one clothing category** and **multiple clothing attributes** for each image. Fashion-MNIST assets remain preserved and separate from DeepFashion.

The workflow below shows the implemented pipeline.''')
code(r'''from pathlib import Path
import sys, json
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from IPython.display import display, Markdown
_candidates=[Path.cwd().resolve(), *Path.cwd().resolve().parents]
ROOT=next((p for p in _candidates if (p/'src').is_dir() and (p/'data/deepfashion/img').is_dir()),None)
if ROOT is None: ROOT=next((p for p in _candidates if (p/'src').is_dir() and (p/'results/deepfashion').is_dir()),None)
if ROOT is None: raise FileNotFoundError('Cannot locate project source and DeepFashion results.')
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.config import DEEPFASHION_DIR, DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_PARTITION_FILE, DEEPFASHION_PATH_OVERRIDES, DEEPFASHION_CHECKPOINT_DIR, DEEPFASHION_RESULTS_DIR, DEVICE
from src.deepfashion import DeepFashionIndex, DeepFashionDataset, build_deepfashion_model, multitask_loss
plt.rcParams.update({'figure.dpi':115,'axes.titlesize':12,'axes.labelsize':10,'font.size':9})
MODELS=('mlp','cnn','resnet18')
METRICS={n:json.loads((DEEPFASHION_RESULTS_DIR/f'{n}_test_metrics.json').read_text(encoding='utf-8')) for n in MODELS}
HISTORIES={n:json.loads((DEEPFASHION_RESULTS_DIR/f'{n}_training_history.json').read_text(encoding='utf-8')) for n in MODELS}
INDEX=None; DATA_ERROR=None
try: INDEX=DeepFashionIndex(image_root=DEEPFASHION_DIR,annotation_dir=DEEPFASHION_ANNOTATIONS_DIR,partition_file=DEEPFASHION_PARTITION_FILE,path_overrides_file=DEEPFASHION_PATH_OVERRIDES,verify_images=True)
except (FileNotFoundError,ValueError,OSError) as exc: DATA_ERROR=f'{type(exc).__name__}: {exc}'
print('Project root:',ROOT,'| inference device:',DEVICE)
print('Saved full-test metrics and training histories loaded for:',', '.join(MODELS))
if INDEX is not None:
    SPLITS={n:int((INDEX.split_codes==i).sum()) for n,i in [('Training',0),('Validation',1),('Test',2)]}
    print(f'Local dataset validation PASS: {len(INDEX.paths):,} images · {INDEX.category_count} categories · {INDEX.attribute_count} attributes')
else:
    SPLITS=None; print('Local dataset exploration unavailable:',DATA_ERROR)
    print('Saved metrics/checkpoints remain available; install official data locally for image-level exploration.')''')
code(r'''fig,ax=plt.subplots(figsize=(11,2.7)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
for x,label in [(0.02,'Official\nDeepFashion'),(.22,'Validate &\npartition'),(.42,'RGB · box crop\n224×224'),(.62,'MLP / CNN /\nResNet18'),(.82,'Category +\n1,000 attributes')]:
    ax.text(x+.075,.52,label,ha='center',va='center',bbox={'boxstyle':'round,pad=.65','fc':'#eaf1f8','ec':'#4776a8','lw':1.4})
for x in (.17,.37,.57,.77): ax.annotate('',xy=(x+.045,.52),xytext=(x,.52),arrowprops={'arrowstyle':'->','lw':1.5,'color':'#53657d'})
ax.set_title('Implemented project workflow',weight='bold'); plt.show()''')
md(r'''## Section 2 — Dataset Description

The official DeepFashion Category and Attribute Prediction Benchmark contains **289,222 images**, **50 clothing categories**, **1,000 attributes**, category and attribute annotations, bounding boxes, and official partitions. The project uses the full coarse annotations, not the partial fine-attribute package.

| Split | Images |
|---|---:|
| Training | 209,222 |
| Validation | 40,000 |
| Test | 40,000 |
| **Total** | **289,222** |

Category classification is single-label. Attribute prediction is multi-label. The benchmark is for non-commercial research use; obtain it from the official source and follow its terms. Raw images/archives are not redistributed with this submission.''')
code(r'''if INDEX is not None:
    ds=pd.DataFrame({'Split':list(SPLITS),'Images':list(SPLITS.values())}); ds.loc[len(ds)]=['Total',sum(SPLITS.values())]; display(ds)
    print('All partition paths resolve; annotation rows align with unique partition paths.')
    print('Unknown attribute values (0):',int((INDEX.attributes==0).sum()),'| Windows path aliases:',len(INDEX.path_overrides))
else: display(Markdown(f'**Dataset not available here.** Expected images: `{DEEPFASHION_DIR / "img"}`. Saved evaluation artifacts still load.'))''')
md(r'''## Section 3 — Dataset Exploration and Analysis

These plots use actual annotation counts. The image panel shows local benchmark images with ground-truth category, present attributes, and bounding boxes. If images are unavailable, cells explain this and do not fabricate examples.''')
code(r'''if INDEX is not None:
    tr=np.flatnonzero(INDEX.split_codes==0); cc=np.bincount(INDEX.category_ids[tr],minlength=INDEX.category_count); ac=(INDEX.attributes[tr]==1).sum(axis=0)
    order=np.argsort(cc)
    fig,ax=plt.subplots(1,3,figsize=(16,5))
    ax[0].bar(list(SPLITS),list(SPLITS.values()),color=['#31688e','#35b779','#fde725']); ax[0].set_title('Official split sizes'); ax[0].set_ylabel('Images')
    ax[1].barh(np.array(INDEX.category_names)[order],cc[order],color='#31688e'); ax[1].set_title('Train images per category'); ax[1].set_xlabel('Images')
    ax[2].hist(ac,bins=35,color='#35b779',edgecolor='white'); ax[2].set_yscale('log'); ax[2].set_title('Attribute positive support'); ax[2].set_xlabel('Positive train images per attribute'); ax[2].set_ylabel('Attributes')
    fig.suptitle('Actual DeepFashion annotation distribution',weight='bold'); fig.tight_layout(); plt.show()
    print(f'Category support: {int(cc[cc>0].min()):,}–{int(cc.max()):,} among represented classes; zero-support IDs={int((cc==0).sum())}.')
    print(f'Attribute positives: {int(ac.min()):,}–{int(ac.max()):,}; attributes with <100 positives={int((ac<100).sum())}.')
    ctable=pd.DataFrame({'Category':INDEX.category_names,'Training images':cc}).sort_values('Training images')
    display(Markdown('**Least represented categories**')); display(ctable.head(5).reset_index(drop=True))
    display(Markdown('**Most represented categories**')); display(ctable.tail(5).sort_values('Training images',ascending=False).reset_index(drop=True))
    atable=pd.DataFrame({'Attribute':INDEX.attribute_names,'Positive training images':ac}).sort_values('Positive training images')
    display(Markdown('**Least frequent attributes**')); display(atable.head(5).reset_index(drop=True))
    display(Markdown('**Most frequent attributes**')); display(atable.tail(5).sort_values('Positive training images',ascending=False).reset_index(drop=True))
else:
    p=DEEPFASHION_RESULTS_DIR/'phase2/diagnostics/category_distribution_by_split.csv'
    if p.exists(): display(pd.read_csv(p).head(8)); print('Showing saved annotation diagnostics; raw image examples need local data.')
    else: print('Neither local image data nor saved split diagnostics are available.')''')
code(r'''if INDEX is not None:
    from PIL import Image,ImageDraw
    train_rows=np.flatnonzero(INDEX.split_codes==0); selected=[]; seen=set()
    for r in train_rows:
        c=int(INDEX.category_ids[r])
        if c not in seen: selected.append(int(r)); seen.add(c)
        if len(selected)==4: break
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    for ax,r in zip(axes.flat,selected):
        path=INDEX.image_path_for(INDEX.paths[r])
        with Image.open(path) as im: image=im.convert('RGB')
        x1,y1,x2,y2=map(int,INDEX.boxes[r]); ImageDraw.Draw(image).rectangle((x1,y1,x2,y2),outline='red',width=max(2,image.width//180))
        pos=np.flatnonzero(INDEX.attributes[r]==1); attrs=', '.join(INDEX.attribute_names[int(i)] for i in pos[:4]) or 'none present'
        ax.imshow(image); ax.axis('off'); ax.set_title(f'GT category: {INDEX.category_names[int(INDEX.category_ids[r])]}\nGT attributes: {attrs}',fontsize=9)
    fig.suptitle('Real training images · ground-truth boxes and labels',weight='bold'); fig.tight_layout(); plt.show()
else: print('Image examples skipped: official images are not installed locally.')''')
md(r'''## Section 4 — Data Preprocessing

The loader in `src/deepfashion.py` aligns annotation rows by image path, converts to RGB, clips/applies the annotated clothing box, resizes to 224×224, converts to a tensor, and normalizes with ImageNet channel statistics. Category IDs 1–50 map to indices 0–49. Attribute values are 1 (present), -1 (absent), and 0 (unknown); unknowns are masked in loss and F1. The supplied package has 1/-1 only. `DeepFashionDataset` returns image, category target, binary attribute targets, and a known-label mask. Split assignment comes only from the official partition file.''')
code(r'''if INDEX is not None:
    from PIL import Image
    from torchvision import transforms
    r=int(np.flatnonzero(INDEX.split_codes==0)[0]); path=INDEX.image_path_for(INDEX.paths[r])
    with Image.open(path) as f: original=f.convert('RGB')
    x1,y1,x2,y2=map(int,INDEX.boxes[r]); crop=original.crop((max(0,x1),max(0,y1),min(original.width,x2+1),min(original.height,y2+1)))
    prep=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))]); tensor=prep(crop)
    view=(tensor*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]).permute(1,2,0).numpy().clip(0,1)
    fig,ax=plt.subplots(1,3,figsize=(12,4)); ax[0].imshow(original); ax[0].set_title('Original RGB'); ax[1].imshow(crop); ax[1].set_title('Bounding-box crop'); ax[2].imshow(view); ax[2].set_title('224×224 normalized tensor')
    for a in ax:a.axis('off')
    fig.tight_layout(); plt.show()
    ds=DeepFashionDataset('train',annotation_index=INDEX); sample=ds[0]
    print('Original:',original.size,'crop:',crop.size,'tensor:',tuple(sample[0].shape),sample[0].dtype)
    print('Dataset item:', '(image, category, attributes, known_mask)','| known labels:',int(sample[3].sum()),'/ 1000')
else: print('Preprocessing image demonstration skipped; local raw images are unavailable.')''')
md(r'''## Section 5 — Model Architectures

- **MLP:** adaptive average pooling to 16×16, flattening, fully connected encoder 768→512→256 with ReLU/dropout, then category and attribute heads. It is a dense baseline that loses spatial detail.
- **Custom CNN:** three convolutional blocks with 32/64/128 channels, batch normalization, ReLU and max-pooling; global adaptive pooling feeds both heads.
- **ResNet18:** standard residual network initialized from scratch (`weights=None`). Skip connections support deeper feature extraction. Its original classifier is replaced with 50-category and 1,000-attribute heads.

Parameter counts below are calculated from the actual constructors. The block diagram is a high-level representation; source code remains available for full layer details.''')
code(r'''from src.deepfashion import MultiTaskMLP,MultiTaskCNN,MultiTaskResNet18
rows=[]
for name,ctor in [('MLP',MultiTaskMLP),('Custom CNN',MultiTaskCNN),('ResNet18',MultiTaskResNet18)]:
    model=ctor(50,1000); n=sum(p.numel() for p in model.parameters() if p.requires_grad); model.eval()
    with torch.inference_mode(): c,a=model(torch.zeros(1,3,224,224))
    rows.append({'Model':name,'Trainable parameters':n,'Category output':tuple(c.shape),'Attribute output':tuple(a.shape)}); del model
param_df=pd.DataFrame(rows); display(param_df)
fig,ax=plt.subplots(figsize=(12,3.5)); ax.axis('off')
for x,y,t in [(.04,.5,'RGB 3×224×224'),(.25,.5,'Encoder\nMLP / CNN / ResNet18'),(.49,.5,'Feature vector'),(.72,.74,'Category head\n50 logits'),(.72,.26,'Attribute head\n1,000 logits')]: ax.text(x,y,t,ha='center',va='center',bbox={'boxstyle':'round,pad=.55','fc':'#edf3fa','ec':'#4b6f91'})
for a,b in [((.12,.5),(.18,.5)),((.34,.5),(.40,.5)),((.57,.52),(.67,.72)),((.57,.48),(.67,.28))]: ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':1.5})
ax.set_title('Shared encoder, separate task heads',weight='bold'); plt.show()''')
md(r'''## Section 6 — Multi-Task Learning

For image $x$, category logits are $z_c\in\mathbb{R}^{50}$ and attribute logits $z_a\in\mathbb{R}^{1000}$.

$$L_{cat}=\operatorname{CrossEntropy}(z_c,y_c),\qquad
L_{attr}=\frac{\sum_i m_i\,\operatorname{BCEWithLogits}(z_{a,i},y_{a,i})}{\max(1,\sum_i m_i)},\qquad
L=L_{cat}+L_{attr}.$$

The known-label mask $m_i$ excludes unknown annotations from attribute loss and F1. The two task losses have equal scalar weight in the implementation. Inference uses softmax for categories and sigmoid for attributes; baseline test F1 thresholds sigmoid scores at 0.5.''')
code(r'''import inspect
print('Actual implementation from src/deepfashion.py:')
print(inspect.getsource(multitask_loss))
print('Unknown (0) labels in supplied data:',int((INDEX.attributes==0).sum()) if INDEX is not None else 'not checked; data unavailable')''')
md(r'''## Section 7 — Training Methodology

The available MLP, custom CNN, and ResNet18 baselines were each trained **from scratch for three epochs** with seed 42, batch size 32, AdamW, learning rate $3\times10^{-4}$, and weight decay $10^{-4}$. The recorded baseline used CUDA on an NVIDIA RTX 3050 Laptop GPU (6 GB). Validation combined loss selects each checkpoint; the official test split is reserved for final evaluation. This code has no learning-rate scheduler or mixed precision. Histories store epoch-level train/validation metrics, but not every RNG state; bitwise replay is not guaranteed.''')
code(r'''fig,ax=plt.subplots(1,3,figsize=(15,4)); colors={'mlp':'#31688e','cnn':'#35b779','resnet18':'#d1495b'}
for n in MODELS:
    h=HISTORIES[n]; ep=[r['epoch'] for r in h]
    ax[0].plot(ep,[r['train']['loss'] for r in h],marker='o',color=colors[n],label=n+' train'); ax[0].plot(ep,[r['validation']['loss'] for r in h],marker='s',ls='--',color=colors[n],label=n+' val')
    ax[1].plot(ep,[r['train']['category_accuracy'] for r in h],marker='o',color=colors[n],label=n+' train'); ax[1].plot(ep,[r['validation']['category_accuracy'] for r in h],marker='s',ls='--',color=colors[n],label=n+' val')
    ax[2].plot(ep,[r['validation']['attribute_macro_f1'] for r in h],marker='s',ls='--',color=colors[n],label=n)
for a,t,y in zip(ax,['Combined loss','Category accuracy','Validation attribute macro-F1'],['Loss','Accuracy','F1']): a.set_title(t);a.set_xlabel('Epoch');a.set_ylabel(y);a.grid(alpha=.25);a.legend(fontsize=7)
fig.suptitle('Actual saved three-epoch histories',weight='bold');fig.tight_layout();plt.show()
display(pd.DataFrame([['Initialization','From scratch'],['Epochs',3],['Seed',42],['Batch size',32],['Optimizer','AdamW'],['Learning rate','3e-4'],['Weight decay','1e-4'],['Selection','Lowest validation combined loss'],['Device','CUDA · RTX 3050 Laptop GPU'],['Input','RGB 224×224; ImageNet normalization']],columns=['Setting','Baseline configuration']))
print('Epoch rows loaded:',{n:len(HISTORIES[n]) for n in MODELS})''')
code(r'''# Optional full baseline reproduction. Explicitly disabled on notebook open.
RUN_TRAINING=False
if RUN_TRAINING:
    import subprocess
    for n in MODELS:
        run=f'notebook_reproduction_{n}'
        subprocess.run([sys.executable,'scripts/run_deepfashion.py','train','--model',n,'--epochs','3','--batch-size','32','--workers','6','--run-name',run],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'scripts/run_deepfashion.py','evaluate','--model',n,'--batch-size','32','--workers','0','--run-name',run],cwd=ROOT,check=True)
else: print('Training not started. Existing checkpoints, histories, and held-out metrics are used.')
print('Entry point: scripts/run_deepfashion.py; train and evaluate are separate actions.')''')
md(r'''## Section 8 — Model Evaluation

This table is loaded from saved metric JSON files and asserts that each is the full official 40,000-image test partition. Attribute test metrics use the baseline's fixed **0.5** threshold. Validation-only threshold diagnostics are kept separate below.''')
code(r'''labels={'mlp':'MLP','cnn':'Custom CNN','resnet18':'ResNet18'}
items=[]
for n in MODELS:
    m=METRICS[n]; assert m['test_samples']==40000 and m['test_split']=='official DeepFashion test partition'
    items.append({'Model':labels[n],'Best epoch':m['checkpoint_epoch'],'Test images':m['test_samples'],'Category accuracy':m['category_accuracy'],'Category macro-F1':m['category_macro_f1'],'Attribute micro-F1 (0.5)':m['attribute_micro_f1'],'Attribute macro-F1 (0.5)':m['attribute_macro_f1']})
eval_df=pd.DataFrame(items).set_index('Model'); display(eval_df.style.format({c:'{:.2%}' for c in eval_df if 'F1' in c or 'accuracy' in c}))
print('Verified from results/deepfashion/*_test_metrics.json; n=40,000/model.')
fig,ax=plt.subplots(2,2,figsize=(11,7))
for a,(key,title) in zip(ax.flat,[('category_accuracy','Category accuracy'),('category_macro_f1','Category macro-F1'),('attribute_micro_f1','Attribute micro-F1 · 0.5'),('attribute_macro_f1','Attribute macro-F1 · 0.5')]):
    vals=[METRICS[n][key] for n in MODELS]; bars=a.bar(['MLP','Custom CNN','ResNet18'],vals,color=['#31688e','#35b779','#d1495b']); a.set_title(title);a.set_ylabel('Score');a.set_ylim(0,max(vals)*1.2+1e-4);a.grid(axis='y',alpha=.2);a.bar_label(bars,labels=[f'{v:.2%}' for v in vals],padding=3,fontsize=8)
fig.suptitle('Saved full-test baseline metrics',weight='bold');fig.tight_layout();plt.show()''')
code(r'''diag=DEEPFASHION_RESULTS_DIR/'phase2/diagnostics'; cp=diag/'resnet18_validation_per_category.csv'
if cp.exists():
    per_cat=pd.read_csv(cp); display(per_cat.sort_values('f1',ascending=False).head(8))
    cmf=diag/'resnet18_validation_confusion_matrix.csv'
    if cmf.exists():
        df=pd.read_csv(cmf,index_col=0); cm=df.to_numpy(); from matplotlib.colors import LogNorm
        fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(cm,cmap='Blues',norm=LogNorm(vmin=1,vmax=max(2,cm.max())))
        ax.set_title('ResNet18 validation confusion matrix · log color scale');ax.set_xlabel('Predicted category');ax.set_ylabel('True category')
        ticks=np.arange(0,len(df),5);ax.set_xticks(ticks,df.columns[ticks],rotation=75,ha='right',fontsize=7);ax.set_yticks(ticks,df.index[ticks],fontsize=7);fig.colorbar(im,ax=ax,label='Images');fig.tight_layout();plt.show()
    print('Per-category and confusion-matrix diagnostics above use validation, not test, predictions.')
else: print('Saved validation per-category diagnostics are unavailable.')
af=diag/'resnet18_validation_per_attribute.csv'
if af.exists():
    pa=pd.read_csv(af); cols=['attribute','positive_support','p_at_0.5','r_at_0.5','f1_at_0.5','p_at_global_macro_threshold','r_at_global_macro_threshold','f1_at_global_macro_threshold'];display(pa.sort_values('f1_at_0.5',ascending=False)[cols].head(10))
    print('These are validation diagnostics; tuned validation thresholds are not test metrics.')
else: print('Saved per-attribute validation diagnostics are unavailable.')''')
md(r'''## Section 9 — Results Interpretation and Discussion

ResNet18 leads category accuracy and macro-F1 in these short runs. Residual connections and a deeper feature extractor plausibly help represent varied clothing imagery, but these experiments do not isolate architecture from optimization behavior. Accuracy is support-weighted; macro-F1 weights all 50 label IDs equally. Four category IDs have zero examples in each supplied split; represented training category counts span 11–52,138. Attribute positives span 28–27,055 per label, with 314 attributes below 100 positives. The fixed 0.5 threshold, sparse positives, and short schedule plausibly contribute to weak attribute F1, but the experiments do not establish individual causal effects. No longer optimization experiment was completed; no convergence or state-of-the-art claim is made.''')
md(r'''## Section 10 — Prediction Demonstration

The next cell loads the saved ResNet18 checkpoint and its embedded label maps. It selects three official test images by partition membership only; ground-truth category labels are not accessed or used for tuning. Preprocessing matches the Streamlit upload path: RGB conversion, whole-image resize to 224×224, and ImageNet normalization. Training/evaluation crop annotated boxes, so this cell intentionally demonstrates the documented mismatch.''')
code(r'''if INDEX is not None:
    from PIL import Image
    from torchvision import transforms
    ckpt=DEEPFASHION_CHECKPOINT_DIR/'resnet18_best.pt'; checkpoint=torch.load(ckpt,map_location=DEVICE,weights_only=True)
    cats=checkpoint['category_names']; attrs=checkpoint['attribute_names']; model=build_deepfashion_model('resnet18',len(cats),len(attrs)).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    prep=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    test_rows=np.flatnonzero(INDEX.split_codes==2); positions=[0,10000,30000] if len(test_rows)>30000 else [0,len(test_rows)//3,2*len(test_rows)//3]
    rows=[int(test_rows[i]) for i in positions]; records=[]; fig,axes=plt.subplots(1,len(rows),figsize=(13,4))
    with torch.inference_mode():
        for ax,r in zip(np.atleast_1d(axes),rows):
            path=INDEX.image_path_for(INDEX.paths[r])
            with Image.open(path) as f: image=f.convert('RGB')
            cl,al=model(prep(image).unsqueeze(0).to(DEVICE)); probs=cl.softmax(1)[0].cpu(); ap=al.sigmoid()[0].cpu(); k=int(probs.argmax()); top=ap.topk(5)
            records.append({'Official test row (zero-based)':int(np.where(test_rows==r)[0][0]),'Predicted category':cats[k],'Softmax score':float(probs[k]),'Top attributes':', '.join(f'{attrs[int(j)]} ({float(v):.1%})' for v,j in zip(top.values,top.indices))})
            ax.imshow(image);ax.axis('off');ax.set_title(f'Prediction: {cats[k]}\nScore: {float(probs[k]):.1%}')
    display(pd.DataFrame(records));fig.suptitle('Actual ResNet18 inference · official test images; labels not used',weight='bold');fig.tight_layout();plt.show()
    print(f'Loaded checkpoint {ckpt.name}, epoch {checkpoint["epoch"]}, device {DEVICE}. Attribute values are ranked sigmoid scores, not OOD guarantees.')
else: print('Inference skipped: local official images unavailable; checkpoint:',DEEPFASHION_CHECKPOINT_DIR/'resnet18_best.pt')''')
md(r'''## Section 11 — Streamlit Application

The app is separate from this notebook. It has Fashion-MNIST and DeepFashion modes, uploads an image, loads the corresponding saved checkpoint, and presents category predictions; DeepFashion also shows ranked attribute scores. Checkpoint label maps are used directly and checked against local annotation maps when present. Raw data is not required merely to run DeepFashion inference.

**Application workflow:** upload → decode/RGB → task-specific checkpoint and preprocessing → category/attribute heads → displayed predictions. The app was independently started during delivery verification, and Streamlit's test harness rendered output for an official test-split upload without app exceptions. No ground-truth label was used for tuning. Launch from project/submission root with:

```powershell
streamlit run app/streamlit_app.py
```

DeepFashion uploads have no benchmark box; the app resizes the full image and displays this limitation. Softmax scores do not prove dataset membership.''')
code(r'''app=ROOT/'app/streamlit_app.py'
print('Streamlit app exists:',app.is_file())
print('Launch command: streamlit run app/streamlit_app.py')
print('DeepFashion labels: loaded from checkpoint; local annotation comparison is optional')
print('Crop caveat: training/evaluation use annotated crops; uploads are resized whole')''')
md(r'''## Section 12 — Limitations and Future Improvements

**Completed:** three three-epoch baseline runs, validation-loss checkpointing, full held-out evaluation, and saved ResNet18 validation diagnostics. **Not completed:** longer optimization training.

- Three epochs are preliminary; longer training and a validation-controlled learning-rate schedule are future work.
- Category support is highly skewed and four category IDs are absent from every supplied split; class-aware sampling/weighting should be studied.
- Attribute prediction is weak. Sparse labels, loss weighting, and threshold calibration need controlled evaluation. Baseline test metrics use fixed 0.5; validation threshold analysis must remain separate from test results.
- Upload preprocessing differs from benchmark preprocessing. A user-provided crop or reliable detector is possible future work, not implemented here.
- Runs used a 6 GB laptop GPU. Deterministic CUDA and complete RNG-state capture are not enabled.
- Dataset images are not distributed. Fresh data acquisition/extraction remains manual; the validator checks prepared files only.
- OOD examples are a small smoke test, not a representative benchmark.

No new training was launched for this notebook.''')
md(r'''## Section 13 — Final Conclusion

FashionVision AI grew from an introductory Fashion-MNIST comparison into a more demanding DeepFashion multi-task study. The pipeline validates the official partition, preprocesses RGB images with annotated boxes, and jointly predicts categories and attributes. MLP, custom CNN, and scratch-initialized ResNet18 were evaluated with validation-based checkpoint selection on the official held-out split.

ResNet18 is the strongest available three-epoch category baseline: 67.16% accuracy and 27.49% macro-F1. Attribute prediction remains a major challenge: 3.87% micro-F1 and 0.44% macro-F1 at threshold 0.5. These are genuine preliminary results, not converged claims. The project includes reusable training/evaluation code, saved checkpoints and histories, a local inference application, and an honest account of imbalance and preprocessing limitations.

| Summary | Result |
|---|---|
| Benchmark | 289,222 images · 50 categories · 1,000 attributes |
| Architectures | MLP · Custom CNN · ResNet18, all trained from scratch |
| Training | 3 epochs each; validation checkpoint selection |
| Strongest category baseline | ResNet18 · 67.16% accuracy · 27.49% macro-F1 |
| Attribute baseline | ResNet18 · 3.87% micro-F1 · 0.44% macro-F1 at 0.5 |
| Status | Preliminary baseline comparison; optimization remains future work |''')
md(r'''## Section 14 — References

1. Liu, Z., Luo, P., Qiu, S., Wang, X., & Tang, X. (2016). “DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations.” *CVPR*. [Official Category and Attribute Prediction benchmark](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html).
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). “Deep Residual Learning for Image Recognition.” *CVPR*, 770–778. https://doi.org/10.1109/CVPR.2016.90.
3. Xiao, H., Rasul, K., & Vollgraf, R. (2017). “Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.” arXiv:1708.07747.
4. Paszke, A. et al. (2019). “PyTorch: An Imperative Style, High-Performance Deep Learning Library.” *NeurIPS*, 32.
5. PyTorch documentation: `torch.nn.CrossEntropyLoss`, `torch.nn.BCEWithLogitsLoss`, and `torchvision.models.resnet18`. https://pytorch.org/docs/.

---

**End of presentation notebook.** See `../reports/FINAL_PROJECT_REPORT.md`, `../reports/FINAL_PROJECT_AUDIT_V2.md`, and `../reports/FINAL_DELIVERY_CHECKLIST.md` for the project report and delivery verification.''')
out=Path('submission/notebooks/DeepFashion_Complete_Project.ipynb'); out.parent.mkdir(parents=True,exist_ok=True)
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}})
nbformat.write(nb,out)
print(f'Created {out}: {sum(c.cell_type=="markdown" for c in cells)} markdown and {sum(c.cell_type=="code" for c in cells)} code cells.')

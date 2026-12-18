"""Execute all notebooks in sequence and preserve cell outputs."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
os.environ["IPYTHONDIR"]=str(ROOT/".ipython")
NOTEBOOKS=ROOT/"notebooks"
names=["01_Project_Introduction.ipynb","02_Dataset_Exploration.ipynb","03_Data_Preprocessing.ipynb","04_Model_Development.ipynb","05_Model_Training.ipynb","06_Model_Evaluation.ipynb","07_Final_Conclusions.ipynb"]
for name in names:
    path=NOTEBOOKS/name
    notebook=nbformat.read(path,as_version=4)
    print(f"Executing {name} ...",flush=True)
    NotebookClient(notebook,timeout=3600,kernel_name="fashionvisionai",resources={"metadata":{"path":str(ROOT)}}).execute()
    nbformat.write(notebook,path)
    print(f"Saved executed outputs in {name}",flush=True)

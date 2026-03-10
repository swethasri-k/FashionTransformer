**Full Outfit Generation Pipeline folder**

This floder generates full fashion outfits based on textual descriptions using a notebook-based pipeline — no user interface is involved.you can perform fill in the blank and compactability on single outfit .The entire process is run in Google Colab or Jupyter Notebook,this code is integrated with tikinter to bulid the interface

---

**Folder Structure**

```
full_outfit_pipeline/
├── generate_my_embeddings.py
├── single_compact.py
├── single_fitb.py
├── full_out.py
├── outfit_clip_transformer.py
└── full_outfit_generation_pipeline.ipynb
```

---

**How to Run (in Colab or Jupyter Notebook)**

1. **Clone the OutfitTransformer Repository**  
   Inside your Colab environment or local setup, clone the following repository of this paper mentioned in below website:
   ```
   https://paperswithcode.com/paper/outfittrafnsformer-learning-outfit
   ```

2. **Open the Notebook**  
   Launch `full_outfit_generation_pipeline.ipynb` in **Google Colab** or **Jupyter Notebook**.

3. **Run Initial Cells**  
   Execute all code cells up to the **Fashion CLIP block**.  
   This step will generate the necessary metadata JSON file.

4. **Continue Execution**  
   Once the metadata is generated, run the next cell in the notebook.

5. **Upload Required Files**  
   Upload the following files to this path in the cloned repo:
   ```
   /outfit-transformer/src/run/
   ```
   - `generate_my_embeddings.py`
   - `single_compact.py`
   - `single_fitb.py`
   - `full_out.py`

6. **Replace Model File**  
   Overwrite the file:
   ```
   /outfit-transformer/src/models/outfit_clip_transformer.py
   ```
   with the provided `outfit_clip_transformer.py` from this folder.

7. **Generate the Outfit**  
   Continue running the notebook to perform inference and generate outfits based on your text descriptions.







# Setup Instructions

1. unzip the interface.zip
2. Navigate to the full outfit generator directory 
    ```bash
    cd interface/full_outfit_generator
    ```
3. Clone the required repository
    ```bash
    git clone https://github.com/owj0421/outfit_transformer.git
    ```
4. Download `checkpoints` folder and `DATASET_used` folder from [here](https://drive.google.com/drive/folders/1U_tVhK62Kj2ElrXI6A7YGjPld0gnRHhS?usp=sharing)
5. Move the `checkpoints` folder to `interface/full_outfit_generator/outfit_transformer/`

6. Move the `DATASET_used` folder to `interface/`
7. Replace the model file  
    Replace:
    ```
    interface/full_outfit_generator/outfit_transformer/src/models/outfit_clip_transformer.py
    ```
    with:
    ```
    interface/outfit_clip_transformer.py
    ```
8. Move scripts  
    Move the following files:
    ```
    interface/full_out.py
    interface/generate_my_embeddings.py
    ```
    to:
    ```
    interface/full_outfit_generator/outfit_transformer/src/run/
    ```

9. Navigate back to the interface folder  
    ```bash
    cd ..
    ```

10. Install dependencies  
   ```bash
   pip install -r requirements.txt
   ```

11. Run the application 
   ```bash
   python main.py
   ```

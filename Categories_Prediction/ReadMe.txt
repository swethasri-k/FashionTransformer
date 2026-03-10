1.Ensure you have all the necessary libraries PyTorch[2.6.0]
, Python[3.13.2], numpy[2.2.4], pandas[2.2.3], os, sklearn[1.6.1], imblearn[0.13.0],transformers[4.51.3](for feature extraction only) ,collections and pickle. 

2.Some Experiments were conducted on a remote machine equipped with an NVIDIA A40 GPU with 46 GB VRAM. The GPU was running with driver version 550.54.15 and supported CUDA version 12.4.Use this kind of setup to get run enabled code.

3.You can download original data from https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset/data
it contains a csv file named styles.csv and images folder.

4.Use notebook "DataCleaning.ipynb" to clean the data.

5.Then you will get filtered_data csv file after cleaning.

6.Now extract features of each image which has entry in filtered_data csv file. you can extract features using following python file "Feature_Extraction_CLIP.py"

you can readily get extracted features from : https://drive.google.com/drive/folders/1WwwDAUJq3IcYtpnELh6dh2BGJDHY2Tw3
with file name CLIP_features.zip. unzip to get .npy files which contain 
feature of images.

7.After ensuring environment mentioned in [2] execute following files get outputs of different classifications.
"Article_Type_Prediction.py" -- predicting article type of fashion item
"Base_Colour_Prediction.py"  -- predicting base colour of fashion item
"Season_Prediction.py"       -- predicting season of use for fashion item
"Sub_Category_Prediction.py" -- predicting subcategory of the fashion item
"Usage_Prediction.py"        -- predicting  usage(event) of the fashion item.

or else you can readily get saved weights of each model from (ordered as above)
16_clip_mlp_model.pth
17_clip_mlp_model.pth
20_clip_mlp_model.pth
18_clip_mlp_model.pth
19_clip_mlp_model.pth
and corresponding label encoders can be found with 
16_clip_label_encoder.pkl
17_clip_label_encoder.pkl
20_clip_label_encoder.pkl
18_clip_label_encoder.pkl
19_clip_label_encoder.pkl
and corresponding standard scaler params can be found with 
16_clip_scaler.pkl
17_clip_scaler.pkl
20_clip_scaler.pkl
18_clip_scaler.pkl
19_clip_scaler.pkl

10.To check output of models for new image you can use file named "Image_Labelling.ipynb".

All the best model exploration files were place in link : https://drive.google.com/drive/folders/1WwwDAUJq3IcYtpnELh6dh2BGJDHY2Tw3




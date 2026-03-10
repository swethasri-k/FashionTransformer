# 👗 Fashion Transformer – Personalized Wardrobe & Outfit Generation

A **multimodal Transformer-based system** for personalized fashion recommendation and outfit generation.  
Built as part of **CS776 (Prof. Priyanka Bagade, Jan–Apr 2025)**.  

---

## 🚀 Features
- **Fashion Transformer**: Multimodal Transformer leveraging **FashionCLIP embeddings** and **category-specific embeddings**.  
  - Achieved **95% AUC** in outfit compatibility prediction.  
  - Achieved **69% Top-1 accuracy** in complementary item retrieval.  
- **Wardrobe Classification**:  
  - Built a **CLIP + MLP pipeline** with **SMOTE augmentation**.  
  - Achieved **98% sub-category classification accuracy**.  
- **Pipeline Modules**:  
  - Wardrobe classification  
  - Occasion detection  
  - Outfit retrieval  
  - Personalized outfit generation  
- **Full-Stack Deployment**:  
  - **Flask backend** for model inference  
  - **React frontend** for real-time wardrobe management and outfit generation  

---

## 📊 Results
| Task                          | Metric         | Score |
|-------------------------------|----------------|-------|
| Outfit compatibility          | AUC            | **95%** |
| Complementary item retrieval  | Top-1 Accuracy | **69%** |
| Wardrobe classification       | Accuracy       | **98%** |

---

## 🛠️ Tech Stack
- **Machine Learning**: PyTorch, FashionCLIP, Transformers, SMOTE  
- **Backend**: Flask (Python)  
- **Frontend**: React.js

---

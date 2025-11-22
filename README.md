# 💰 Automated AI-Based Financial Transaction Categorization

-By Team DURONTO ( Hari Kumar A, Agarwal Ramesh )

### 🚀 Project Overview
This project aims to **automate the categorization of financial transactions** using AI — enabling users to better understand their spending behavior across different merchants and platforms.  

Modern payment platforms like **Google Pay, Paytm, and UPI** generate a large number of transactions. Manually labeling each transaction (like *Food Delivery*, *Travel*, or *Shopping*) is inefficient.  
My system uses **semantic similarity** and **machine learning** to intelligently classify these transactions into predefined categories — even for **previously unseen merchants**.

---

## 🧠 Approach

### **Step 1 — Semantic + Incremental Classification**
We use **sentence embeddings** and a **centroid similarity classifier (or k-NN in embedding space)** to group similar merchants.  
- Example: “Swiggy” ≈ “Zomato” → Category: *Food Delivery*  
- The model generalizes well to **unseen merchant names**.  
- Adding a new keyword or category is seamless — no need to retrain the entire model.

### **Step 2 — Hybrid Model Enhancement**
A lightweight classifier combines **semantic embeddings** with **numeric & time-based features** (e.g., amount, frequency, time-of-day) to improve accuracy.  
This makes the system context-aware — differentiating between “Amazon Pay - Recharge” vs “Amazon Pay - Shopping”.

---

## 🧩 Tech Stack

| Component | Technology |
|------------|-------------|
| **Language** | Python 3.10 |
| **ML Libraries** | scikit-learn, NumPy, pandas |
| **NLP & Embeddings** | SentenceTransformers, spaCy |
| **Visualization** | Matplotlib, Seaborn |
| **Web / UI (optional)** | Flask + HTML/CSS |
| **Version Control** | Git & GitHub |

---

## 🎥 Demo
👉 **[Click here to watch the demo](https://drive.google.com/file/d/1ORSChJ-Lp6uULgcLerxOTTFnm-9e_Vug/view)**  

---  

## ⚙️ Workflow

1. **Extract transactions** (e.g., from GPay CSV or downloaded data).
2. **Preprocess** — remove person-to-person payments, normalize text.
3. **Generate sentence embeddings** for merchant/description fields.
4. **Classify** each transaction based on similarity to known clusters.
5. **Display categorized output** with confidence scores and visual charts.

---

## 📊 Sample Output

| Description | Predicted Category | Confidence |
|--------------|--------------------|-------------|
| Amazon Pay | Online Shopping | 99.17% |
| BMTC BUS KA01F9125 | Transport | 97.84% |
| Kanti Sweets Mahadevpura | Food & Dining | 96.45% |

A bar chart and pie chart visualize category-wise spending patterns.

<img width="320" height="262" alt="image" src="https://github.com/user-attachments/assets/52c02689-6d86-4cb2-9062-3dca6ae1a1ff" />

<img width="470" height="262" alt="image" src="https://github.com/user-attachments/assets/31ae83ef-5a4d-4677-afa3-a7718bf88754" />



---

## 🧩 Future Enhancements
- Integration with live **bank APIs or GPay exports**.
- Personalized categorization based on user habits.
- Mobile-friendly **dashboard for analytics & alerts**.
- Auto-detection of **fraudulent or unusual transactions**.

---

## 🌟 Repository Setup

```bash
# Clone repository
git clone https://github.com/Hari-Kumar-A/NITSHacks_Duronto.git
cd NITSHacks_Duronto

# Install dependencies
pip install -r requirements.txt

# Run the model
python app.py

# Recipe Chatbot – Local LLM Integration

## Project Overview

This project implements a **locally runnable recipe chatbot** that suggests recipes based on user-provided ingredients.

The system uses:
- A **hybrid approach** combining deterministic recipe matching and a **fine-tuned FLAN-T5-small model**
- **FastAPI** for backend API
- **Streamlit** for chatbot UI
- Runs fully on **CPU** (no GPU required)

The hybrid design is used to ensure **reliable and correct recipe suggestions**, while the LLM is used to generate **clear, conversational recipe instructions**.

---

## Getting the Project

### Option 1: Download as ZIP (Recommended for Beginners)

1. Visit the GitHub repository page
2. Click the green **"Code"** button
3. Select **"Download ZIP"**
4. Extract the ZIP file to your desired location
5. Navigate to the extracted folder:
```bash
cd task2_recipe_chatbot
```

### Option 2: Clone with Git

If you have Git installed:
```bash
git clone <repository-url>
cd task2_recipe_chatbot
```

---

## Setup Instructions

### System Requirements
- Python **3.8 or higher**
- 8 GB RAM minimum
- Internet connection (for first-time dependency and model download)
- Windows / Linux / macOS

---

## Installation Commands

### 1. Navigate to Project Directory
```bash
cd task2_recipe_chatbot
```

### 2. Create Virtual Environment
```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows**
```bash
.\venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## How to Run the Project

### Step 1: Preprocess Data
```bash
python model/preprocess_data.py
```

**Output Files:**
- `data/train.jsonl`
- `data/val.jsonl`

### Step 2: Fine-Tune the Model
```bash
python model/fine_tune.py
```

- Trains **FLAN-T5-small** on the recipe dataset
- Runs on **CPU**
- Approximate time: **30–45 minutes**

**Output:**
- `trained_model/` directory created

### Step 3: Start API Server
```bash
uvicorn api.app:app --reload
```

**API URL:**
- http://localhost:8000

**Health Check:**
- http://localhost:8000/health

### Step 4: Start Chatbot UI
```bash
streamlit run ui/app.py
```

**UI URL:**
- http://localhost:8501

---

## Sample Input and Expected Output (Verification)

### Sample Input 1
```
chicken, onion, chilli
```

**Expected Output**
```
Recipe Name: Spicy Chicken Stir Fry

Steps:
1. Heat oil in a pan.
2. Add sliced onions and sauté until soft.
3. Add chicken pieces and cook until browned.
4. Add chopped chilli and cook for 5 minutes.
5. Serve hot with rice.
```

### Sample Input 2
```
egg, onion
```

**Expected Output**
```
Recipe Name: Simple Egg Onion Scramble

Steps:
1. Beat eggs in a bowl.
2. Heat oil in a pan.
3. Add onions and sauté until soft.
4. Add eggs and stir gently until cooked.
5. Serve hot.
```

### Sample Input 3
```
hi
```

**Expected Output**
```
Hello! 👋 I'm your recipe assistant.
Please tell me what ingredients you have, and I'll suggest a recipe.
```

### Sample Input 4
```
random text
```

**Expected Output**
```
I'm here to help with cooking 🍳
Please provide ingredients like: chicken, onion, garlic.
```

---

## Notes

- The chatbot works best with **1–5 ingredients**
- The LLM is used for recipe explanation, not as the sole source of truth
- This avoids hallucinated or incorrect recipes
- The project is fully **local** and **verifiable**




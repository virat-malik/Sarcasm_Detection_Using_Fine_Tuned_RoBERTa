# 🎭 Context-Aware Sarcasm Detection in Social Media Posts Using Fine-Tuned RoBERTa

A deep learning-based sarcasm detection system that leverages a fine-tuned RoBERTa Transformer model to classify social media posts as **Sarcastic** or **Non-Sarcastic**.

The model is trained on a multi-domain dataset collected from Twitter/X, Reddit SARC, and Sarcastic News Headlines datasets, enabling robust sarcasm detection across different writing styles and contexts.

---

## 🖥️ Application Interface

The project includes an interactive Gradio-based web interface for sarcasm prediction. Users can enter a statement and receive:

- Prediction (Sarcastic / Non-Sarcastic)
- Confidence Score
- Precision
- Recall

![Application Interface](images/ui_demo.png)

![Running Application](images/app_running.png)

---

## ✨ Features

- Fine-Tuned RoBERTa Transformer Model
- Context-Aware Sarcasm Detection
- Multi-Domain Dataset Integration
- Interactive Gradio User Interface
- Confidence Score Prediction
- Precision, Recall and F1-Score Evaluation
- Real-Time Text Classification
- Confusion Matrix Visualization

---

## 📊 Dataset Information

The model was trained on a combined multi-domain sarcasm dataset collected from multiple sources to improve generalization across different social media platforms.

| Dataset Source | Approximate Samples |
|---------------|-------------------|
| Sarcastic News Headlines | 28,619 |
| Reddit SARC Dataset | ~40,000 |
| Twitter/X Sarcasm Dataset | ~35,000 |
| **Total Dataset Size** | **100,000+** |

### Data Preprocessing

The following preprocessing steps were applied:

- Text cleaning and normalization
- Removal of URLs and special characters
- Lowercasing of text
- Context preservation for conversational data
- Tokenization using RoBERTa Tokenizer

---

## 🏗️ Model Architecture

The sarcasm detection pipeline follows a context-aware transformer-based architecture. The model combines text preprocessing, contextual information, and a fine-tuned RoBERTa encoder for binary classification.

![Model Architecture](images/architecture.png)

### Architecture Flow

Input Dataset
      ↓
Data Preprocessing
      ↓
Context Integration
      ↓
RoBERTa Tokenization
      ↓
Fine-Tuned RoBERTa Encoder
      ↓
Classification Layer
      ↓
Output (Sarcastic / Non-Sarcastic)

---

## 📈 Performance Metrics

The fine-tuned RoBERTa model achieved the following performance on the test dataset:

| Metric | Score |
|----------|----------|
| Accuracy | 84.69% |
| Precision | 82.59% |
| Recall | 88.05% |
| F1-Score | 85.23% |

### Performance Summary

- High recall indicates strong sarcasm detection capability.
- Balanced precision and recall reduce false predictions.
- Fine-tuned RoBERTa demonstrated robust performance across multiple social media domains.

---

## 🎯 Confusion Matrix

The confusion matrix provides a visual representation of the model's classification performance and highlights the distribution of correct and incorrect predictions.

![Confusion Matrix](images/confusion_matrix.png)

---

## 📁 Project Structure

```text
Sarcasm_Detection_Using_Fine_Tuned_RoBERTa/
│
├── app.py                        # Model inference script
├── ui.py                         # Gradio web interface
├── README.md                     # Project documentation
├── requirements.txt              # Dependencies
├── .gitignore                    # Ignored files and folders
│
├── final_model/
│   ├── config.json
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── model.safetensors (download separately)
│
├── results/
│   ├── confusion_matrix.png
│   └── results.json
│
├── images/
│   ├── ui_demo.png
│   ├── architecture.png
│   ├── confusion_matrix.png
│   └── app_running.png
│
└── final_dataset.csv
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ViratMalik/Sarcasm_Detection_Using_Fine_Tuned_RoBERTa.git
cd Sarcasm_Detection_Using_Fine_Tuned_RoBERTa
```

### 2. Install Dependencies

It is recommended to create a virtual environment before installing the required packages.

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

### 3. Access Project Resources

The complete project resources, including the trained RoBERTa model weights and supporting files, are hosted separately due to GitHub file size limitations.

🔗 **[Access Project Resources on Google Drive](https://drive.google.com/drive/folders/1hXJH-KGrR6xxzhVTTbQ9DsqeJfxn4X9f?usp=drive_link)**

Resources include:

- Trained RoBERTa model (`model.safetensors`, ~476 MB)
- Tokenizer files
- Configuration files
- Training checkpoints
- Additional project outputs
- Reddit SARC dataset (~243 MB)

After downloading, ensure the files are placed inside the `final_model` directory:

```text
final_model/
├── model.safetensors
├── config.json
├── tokenizer.json
└── tokenizer_config.json
```

### 4. Run the Application

Launch the Gradio interface:

```bash
python ui.py
```

Once the application starts, open the local URL displayed in the terminal (typically `http://127.0.0.1:7860`).

### 5. Start Predicting

- Enter a social media statement.
- Click **Submit**.
- View the predicted class (**Sarcastic** or **Non-Sarcastic**).
- Analyze the confidence score and evaluation metrics.

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Machine Learning & Deep Learning
- PyTorch
- Hugging Face Transformers
- RoBERTa Transformer Model

### Data Processing & Analysis
- Pandas
- NumPy

### Model Evaluation
- Scikit-Learn
- Confusion Matrix Analysis
- Precision, Recall, and F1-Score Metrics

### User Interface
- Gradio

### Development Environment
- Google Colab
- Visual Studio Code

### Dataset Sources
- Twitter/X Sarcasm Dataset
- Reddit SARC Dataset
- Sarcastic News Headlines Dataset

---

## 🚀 Future Enhancements

The current system demonstrates strong sarcasm detection performance; however, several improvements can further enhance its capabilities:

- Support for multilingual sarcasm detection.
- Integration of conversational context from social media threads.
- Deployment on cloud platforms for real-time inference.
- Explainable AI techniques for prediction interpretation.
- Fine-tuning larger transformer architectures such as DeBERTa and LLaMA-based models.
- Real-time social media stream analysis.

---

## 📌 Conclusion

This project demonstrates the effectiveness of Fine-Tuned RoBERTa Transformers for sarcasm detection in social media text. By combining Twitter/X, Reddit SARC, and Sarcastic News Headlines datasets, the model achieves strong performance across multiple domains and writing styles.

The interactive Gradio interface enables real-time sarcasm prediction and provides an accessible way to explore transformer-based NLP applications.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
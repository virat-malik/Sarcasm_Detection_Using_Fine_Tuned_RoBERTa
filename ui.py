import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model
model_path = "final_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# 🔥 Metrics (from your training results)
PRECISION = 0.83
RECALL = 0.87

def predict_sarcasm(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

        probs = torch.softmax(logits, dim=1)
        confidence = probs.max().item() * 100
        predicted_class = torch.argmax(probs, dim=1).item()

    label = "😏 Sarcastic" if predicted_class == 1 else "🙂 Not Sarcastic"

    return label, f"{confidence:.2f}%", f"{PRECISION}", f"{RECALL}"

# UI
interface = gr.Interface(
    fn=predict_sarcasm,
    inputs=gr.Textbox(
        label="📝 Enter Statement for Prediction",
        lines=3,
        placeholder="Try: 'Oh great, another Monday morning...' or 'I enjoy reading books.'"
    ),
    outputs=[
        gr.Text(label="Prediction"),
        gr.Text(label="Confidence"),
        gr.Text(label="Precision (Model)"),
        gr.Text(label="Recall (Model)")
    ],
    title=" Sarcasm Detection System",
    description="This system uses a fine-tuned transformer model to detect sarcasm in text. It performs best on explicit sarcastic expressions.",
    
    # 🔥 Example inputs (great for demo)
    examples=[
        ["Oh great, another Monday morning. Just what I needed."],
        ["Yeah, I love getting stuck in traffic."],
        ["The weather is nice today."],
        ["She completed her assignment before the deadline."]
    ]
)

interface.launch()
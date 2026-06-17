from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "final_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

def predict_sarcasm(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
      outputs = model(**inputs)
      logits = outputs.logits
      score_diff = logits[0][1] - logits[0][0]
      predicted_class = 1 if score_diff > 0.5 else 0

    return "Sarcastic 😏" if predicted_class == 1 else "Not Sarcastic 🙂"

while True:
    text = input("Enter sentence: ")
    print("Prediction:", predict_sarcasm(text))
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class ImprovedBERTClassifier(nn.Module):
    def __init__(self, bert_model, dropout_rate=0.3):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(bert_model.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        return self.classifier(output)

class AiDetector:
    def __init__(self):
        self.max_length = 256

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = "bert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        bert_model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model = ImprovedBERTClassifier(bert_model).to(self.device)

        # Загрузка сохраненных весов
        self.model.load_state_dict(torch.load('final_model.pth', map_location=self.device))
        self.model.eval()  # Переключение в режим оценки


    def predict_text(self, text):
        tokenized = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        input_ids = tokenized['input_ids'].to(self.device)
        attention_mask = tokenized['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)
        print(prediction.item())
        return "AI" if prediction.item() == 1 else "Human", confidence.item()


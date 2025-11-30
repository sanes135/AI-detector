import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from .model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, f1_score
import pandas as pd
import json
from tqdm import tqdm
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# Загрузка и подготовка данных
def load_all_responses(file_path):
    human_texts = []
    ai_texts = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading data"):
            item = json.loads(line)

            # Human ответы
            for answer in item.get('human_answers', []):
                if answer.strip():
                    human_texts.append(answer)

            # AI ответы
            for answer in item.get('chatgpt_answers', []):
                if answer.strip():
                    ai_texts.append(answer)

    min_len = min(len(human_texts), len(ai_texts))
    human_texts = human_texts[:min_len]
    ai_texts = ai_texts[:min_len]

    df = pd.DataFrame({
        'text': human_texts + ai_texts,
        'label': [0] * len(human_texts) + [1] * len(ai_texts)
    })

    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# Определение класса Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels)

    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': self.labels[idx]
        }

    def __len__(self):
        return len(self.labels)


# Архитектура модели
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


# Загрузка данных
file_path = "all.jsonl"
data_df = load_all_responses(file_path)
print(f"Dataset size: {len(data_df)}")
print(f"Class balance:\n{data_df['label'].value_counts()}")

# Разделение данных
train_df, temp_df = train_test_split(data_df, test_size=0.3, stratify=data_df['label'], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)

# Инициализация токенизатора и модели
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
bert_model = AutoModel.from_pretrained(model_name).to(device)

# Создание Dataset и DataLoader
max_length = 256
batch_size = 16

train_dataset = TextDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer, max_length)
val_dataset = TextDataset(val_df['text'].tolist(), val_df['label'].tolist(), tokenizer, max_length)
test_dataset = TextDataset(test_df['text'].tolist(), test_df['label'].tolist(), tokenizer, max_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # Уберите collate_fn
val_loader = DataLoader(val_dataset, batch_size=batch_size)  # И здесь
test_loader = DataLoader(test_dataset, batch_size=batch_size)  # И здесь

# Инициализация модели
model = ImprovedBERTClassifier(bert_model).to(device)

# Вычисление весов классов
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(data_df['label']),
    y=data_df['label']
)
class_weights = torch.FloatTensor(class_weights).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Оптимизатор и планировщик
optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
total_steps = len(train_loader) * 3
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=total_steps // 10,
    num_training_steps=total_steps
)

# Обучение с ранней остановкой
best_f1 = 0
patience = 2
patience_counter = 0

for epoch in range(3):
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}')

    for batch in progress_bar:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})

    model.eval()
    val_preds, val_true = [], []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1)

            val_preds.extend(preds.cpu().numpy())
            val_true.extend(labels.cpu().numpy())

    val_f1 = f1_score(val_true, val_preds, average='weighted')
    print(f'Validation F1: {val_f1:.4f}')

    if val_f1 > best_f1:
        best_f1 = val_f1
        patience_counter = 0
        torch.save(model.state_dict(), 'model.pth')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

# Загрузка лучшей модели
model.load_state_dict(torch.load('model.pth'))

# Оценка на тестовом наборе
model.eval()
test_preds, test_true = [], []
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask)
        preds = torch.argmax(outputs, dim=1)

        test_preds.extend(preds.cpu().numpy())
        test_true.extend(labels.cpu().numpy())

test_accuracy = accuracy_score(test_true, test_preds)
print(f'Test Accuracy: {test_accuracy:.4f}')
print(classification_report(test_true, test_preds, target_names=['Human', 'AI']))


# Функция для предсказания нового текста
def predict_text(text, model, tokenizer, device, max_length=512):
    model.eval()
    tokenized = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )
    input_ids = tokenized['input_ids'].to(device)
    attention_mask = tokenized['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)
    return "AI" if prediction.item() == 1 else "Human", confidence.item()


# Пример предсказания
sample_text = "Определение функции на Python с использованием декоратора."
result, confidence = predict_text(sample_text, model, tokenizer, device)
print(f"Текст: '{sample_text}'")
print(f"Предсказание: {result} (Уверенность: {confidence:.4f})")
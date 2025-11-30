import flask
from flask import Flask, request, render_template, jsonify
import random
import threading
import time
import logging
# from pyngrok import ngrok
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

PUBLIC_URL = None
AI_MODEL = "final_model.pth"
app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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


def load_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Используется устройство: {device}")

        model_name = "bert-base-uncased"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        bert_model = AutoModel.from_pretrained(model_name).to(device)

        model = ImprovedBERTClassifier(bert_model).to(device)
        logger.info("Класс модель успешно загружена")
        # Загрузка сохраненных весов
        model.load_state_dict(torch.load(AI_MODEL, map_location=device))
        logger.info("Файл модели успешно загружена")
        model.eval()  # Переключение в режим оценки

        logger.info("Модель успешно загружена")
        return model, tokenizer, device
    except Exception as e:
        logger.error(f"Ошибка при загрузке модели: {e}")
        return None, None, None


model, tokenizer, device = load_model()


def predict_text(text, model, tokenizer, device, max_length=256):
    try:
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

        ai_confidence = probabilities[0][1].item()
        human_confidence = probabilities[0][0].item()

        predicted_class = "AI" if prediction.item() == 1 else "Human"

        return predicted_class, ai_confidence, human_confidence
    except Exception as e:
        logger.error(f"Ошибка при предсказании: {e}")
        return "Error", 0.5, 0.5


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI-detector</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }

        .header {
            background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }

        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }

        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }

        .content {
            padding: 40px;
        }

        .input-section {
            margin-bottom: 30px;
        }

        textarea {
            width: 100%;
            height: 150px;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
            transition: border-color 0.3s;
        }

        textarea:focus {
            outline: none;
            border-color: #3498db;
        }

        .btn {
            background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            font-size: 16px;
            border-radius: 10px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            margin-top: 15px;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }

        .btn:active {
            transform: translateY(0);
        }

        .result-section {
            display: none;
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border-left: 5px solid #3498db;
            margin-top: 20px;
            animation: fadeIn 0.5s;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .result-label {
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 10px;
            color: #2c3e50;
        }

        .confidence-bars {
            margin: 15px 0;
        }

        .confidence-bar {
            background: #ecf0f1;
            border-radius: 10px;
            height: 20px;
            margin: 10px 0;
            overflow: hidden;
            position: relative;
        }

        .confidence-fill {
            height: 100%;
            border-radius: 10px;
            transition: width 1s ease-in-out;
            position: relative;
        }

        .ai-color { background: linear-gradient(90deg, #e74c3c, #c0392b); }
        .human-color { background: linear-gradient(90deg, #27ae60, #229954); }

        .confidence-text {
            text-align: center;
            font-weight: bold;
            color: #34495e;
            margin-top: 5px;
        }

        .confidence-labels {
            display: flex;
            justify-content: space-between;
            margin-bottom: 5px;
            font-size: 0.9em;
            color: #7f8c8d;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .examples {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }

        .examples h3 {
            margin-bottom: 15px;
            color: #2c3e50;
        }

        .example-btn {
            background: #95a5a6;
            color: white;
            border: none;
            padding: 8px 15px;
            margin: 5px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
            transition: background 0.3s;
        }

        .example-btn:hover {
            background: #7f8c8d;
        }

        .footer {
            text-align: center;
            margin-top: 30px;
            color: #7f8c8d;
            font-size: 0.9em;
        }

        .error {
            color: #e74c3c;
            background: #fadbd8;
            padding: 15px;
            border-radius: 10px;
            border-left: 5px solid #e74c3c;
            margin-top: 20px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>AI vs Human</h1>
            <p>Определяет был текст написан искусственным интеллектом или человеком</p>
        </div>

        <div class="content">
            <div class="input-section">
                <textarea id="textInput" placeholder="Введите текст для анализа..."></textarea>
                <button class="btn" onclick="analyzeText()">Анализировать текст</button>
            </div>

            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Анализируем текст... Это займет несколько секунд</p>
            </div>

            <div class="result-section" id="resultSection">
                <div class="result-label" id="resultLabel"></div>
                <div class="confidence-bars">
                    <div class="confidence-labels">
                        <span>ИИ: <span id="aiPercent">0%</span></span>
                        <span>Человек: <span id="humanPercent">0%</span></span>
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill ai-color" id="aiConfidenceFill" style="width: 0%"></div>
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill human-color" id="humanConfidenceFill" style="width: 0%"></div>
                    </div>
                </div>
                <div class="confidence-text" id="confidenceText"></div>
            </div>

            <div class="examples">
                <h3>Примеры текстов для тестирования:</h3>
                <button class="example-btn" onclick="loadExample(1)">Научный текст</button>
                <button class="example-btn" onclick="loadExample(2)">Личное сообщение</button>
                <button class="example-btn" onclick="loadExample(3)">Новостная статья</button>
                <button class="example-btn" onclick="loadExample(4)">Творческое письмо</button>
            </div>
        </div>

        <div class="footer">
            <p>:Copyright Shamov Alexander (sasiska2022):</p>
        </div>
    </div>

    <script>
        function analyzeText() {
            const text = document.getElementById('textInput').value.trim();
            if (!text) {
                alert('Пожалуйста, введите текст для анализа');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultSection').style.display = 'none';

            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text })
            })
            .then(response => response.json())
            .then(data => {
                document.getElementById('loading').style.display = 'none';
                if (data.error) {
                    alert('Ошибка: ' + data.error);
                } else {
                    displayResult(data);
                }
            })
            .catch(error => {
                console.error('Error:', error);
                document.getElementById('loading').style.display = 'none';
                alert('Произошла ошибка при анализе текста');
            });
        }

        function displayResult(data) {
            const resultSection = document.getElementById('resultSection');
            const resultLabel = document.getElementById('resultLabel');
            const aiConfidenceFill = document.getElementById('aiConfidenceFill');
            const humanConfidenceFill = document.getElementById('humanConfidenceFill');
            const confidenceText = document.getElementById('confidenceText');
            const aiPercent = document.getElementById('aiPercent');
            const humanPercent = document.getElementById('humanPercent');

            resultLabel.textContent = `Результат: ${data.result}`;
            confidenceText.textContent = `Уверенность: ${(Math.max(data.ai_confidence, data.human_confidence) * 100).toFixed(1)}%`;

            aiPercent.textContent = `${(data.ai_confidence * 100).toFixed(1)}%`;
            humanPercent.textContent = `${(data.human_confidence * 100).toFixed(1)}%`;

            setTimeout(() => {
                aiConfidenceFill.style.width = `${data.ai_confidence * 100}%`;
                humanConfidenceFill.style.width = `${data.human_confidence * 100}%`;
            }, 100);

            resultSection.style.display = 'block';
        }

        function loadExample(type) {
            const examples = {
                1: "Квантовая суперпозиция представляет собой фундаментальный принцип квантовой механики, согласно которому квантовая система может существовать в нескольких состояниях одновременно до момента измерения. Этот феномен лежит в основе многих современных технологий, включая квантовые вычисления и квантовую криптографию.",
                2: "Привет! Как твои дела? Я вчера ходил в кино на новый фильм, было довольно интересно, хотя и немного затянуто. Может, сходим вместе в выходные? Там еще пару неплохих картин показывают.",
                3: "Центральный банк объявил о решении повысить ключевую ставку на 0.5 процентных пункта в ответ на растущие инфляционные ожидания. Эксперты отмечают, что данная мера поможет стабилизировать курс национальной валюты и снизить инфляционное давление в среднесрочной перспективе.",
                4: "Закатное солнце окрашивало небо в оттенки багрянца и золота, а легкий ветерок шелестел листьями старого дуба. В воздухе витал аромат цветущей сирени, смешанный с запахом влажной земли после недавнего дождя."
            };

            document.getElementById('textInput').value = examples[type] || '';
        }
    </script>
</body>
</html>
'''


# def start_ngrok():
#     global PUBLIC_URL
#     # Открываем туннель для порта 5000
#     ngrok.set_auth_token('34Ney8r7bkVVsR313TA75S8Gnp3_6tb7VwF6BtNoSVJknwdYm')
#     public_url = ngrok.connect(5000, bind_tls=True)
#     print(f"🚀 Ваш сайт доступен по адресу: {public_url}")
#     PUBLIC_URL = public_url
#     return public_url


@app.route('/')
def index():
    return HTML_TEMPLATE


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text:
            return jsonify({'error': 'Текст не может быть пустым'}), 400

        if model is None:
            return jsonify({'error': 'Модель не загружена'}), 500

        result, ai_confidence, human_confidence = predict_text(text, model, tokenizer, device)

        return jsonify({
            'result': result,
            'ai_confidence': ai_confidence,
            'human_confidence': human_confidence,
            'text_length': len(text)
        })

    except Exception as e:
        logger.error(f"Ошибка в /predict: {e}")
        return jsonify({'error': 'Внутренняя ошибка сервера'}), 500


if __name__ == '__main__':
    try:
        app.run()
    except KeyboardInterrupt:
        print("\n👋 Останавливаем сервер...")
        ngrok.disconnect(PUBLIC_URL)

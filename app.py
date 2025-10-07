from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torch.nn.functional as F

app = Flask(__name__)

# --- Define your model architecture ---
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc = nn.Linear(10, 2)  # Example

    def forward(self, x):
        return F.softmax(self.fc(x), dim=1)

# --- Load your trained model ---
model = MyModel()
model.load_state_dict(torch.load('model.pth', map_location=torch.device('cpu')))
model.eval()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.get('input_data')  # e.g., "1.0,2.3,0.5,4.1,..."
    x = torch.tensor([float(i) for i in data.split(',')]).unsqueeze(0)
    with torch.no_grad():
        output = model(x)
    result = torch.argmax(output, dim=1).item()
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)

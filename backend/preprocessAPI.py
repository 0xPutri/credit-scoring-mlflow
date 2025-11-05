import requests
import json

def prediction(data):
    """
    Fungsi untuk menghubungi API MLflow dan mendapatkan prediksi
    """
    url = "http://localhost:5002/invocations"
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, data=data, headers=headers)
    response = response.json().get("predictions")
    return response
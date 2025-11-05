import mlflow
import mlflow.pyfunc
from flask import Flask, request, jsonify
import pandas as pd
import sys
import os
import glob

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
try:
    print("Memuat model: models:/credit-scoring/1")
    model = mlflow.pyfunc.load_model("models:/credit-scoring/1")
    print("Model berhasil dimuat!")
except Exception as e:
    print(f"Kesalahan saat memuat model: {e}")
    print("Mencoba memuat dengan versi model berbeda...")
    try:
        model_dirs = glob.glob("mlruns/*/719469457276845263/artifacts/model")
        if model_dirs:
            latest_model_path = max(model_dirs, key=os.path.getctime)
            model = mlflow.pyfunc.load_model(latest_model_path)
            print(f"Model dimuat dari path lokal: {latest_model_path}")
        else:
            print("Tidak dapat menemukan model di mlruns")
            sys.exit(1)
    except Exception as e2:
        print(f"Tidak dapat memuat model dengan metode apa pun: {e2}")
        sys.exit(1)

app = Flask(__name__)

@app.route('/invocations', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if 'instances' in data:
            df = pd.DataFrame(data['instances'])
        elif 'inputs' in data:
            df = pd.DataFrame(data['inputs'])
        elif 'dataframe_split' in data:
            split_data = data['dataframe_split']
            df = pd.DataFrame(split_data['data'], columns=split_data['columns'])
        else:
            df = pd.DataFrame(data)

        predictions = model.predict(df)

        if hasattr(predictions, 'tolist'):
            predictions = predictions.tolist()
        elif isinstance(predictions, (int, float)):
            predictions = [predictions]
        else:
            predictions = list(predictions)

        return jsonify({'predictions': predictions})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'sehat'})

if __name__ == '__main__':
    print("Memulai server model di http://127.0.0.1:5002")
    app.run(host='127.0.0.1', port=5002, debug=False)
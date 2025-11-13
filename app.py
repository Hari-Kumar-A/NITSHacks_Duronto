from flask import Flask, render_template, request, jsonify
from predict_utils import predict_single, predict_batch
import os
import pandas as pd
import io
import base64
import matplotlib.pyplot as plt

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files.get('file')
        if not file:
            return jsonify({"error": "No file provided"}), 400
        
        filename = file.filename.lower()
        df = None
        
        # Handle Excel files
        if filename.endswith('.xlsx') or filename.endswith('.xls'):
            try:
                df = pd.read_excel(file)
            except Exception as e:
                return jsonify({"error": f"Error reading Excel file: {str(e)}"}), 400
        
        # Handle CSV files
        elif filename.endswith('.csv'):
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
            for encoding in encodings:
                try:
                    df = pd.read_csv(file, encoding=encoding)
                    break
                except (UnicodeDecodeError, LookupError, pd.errors.ParserError):
                    file.seek(0)
                    continue
        else:
            return jsonify({"error": "Please upload a CSV or Excel file"}), 400
        
        if df is None:
            return jsonify({"error": "Unable to read file"}), 400
        
        # Check for required columns
        required_cols = ["Date", "Time", "Description", "Amount"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return jsonify({"error": f"CSV/Excel must have columns: {', '.join(required_cols)}. Missing: {', '.join(missing_cols)}"}), 400
        
        # Predict batch
        results_df = predict_batch(df)
        
        # Convert to dict for JSON response
        result = results_df.to_dict(orient='records')
        return jsonify(result)
    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500
    
@app.route("/upload", methods=["GET", "POST"])
def upload_csv():
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("file")
    if not file:
        return render_template("upload.html", error="❌ Please upload a CSV file.")

    try:
        df = pd.read_csv(file)
        print("\n===== Uploaded CSV Preview =====")
        print(df.head())
    except Exception as e:
        print("CSV read error:", e)
        return render_template("upload.html", error="❌ Unable to read the CSV file.")

    required_cols = ["Date", "Time", "Description", "Amount"]
    if not all(col in df.columns for col in required_cols):
        print("Missing columns:", df.columns)
        return render_template("upload.html", error="❌ CSV must have columns: Date, Time, Description, Amount")

    try:
        results_df = predict_batch(df)
        print("\n===== Prediction Results Preview =====")
        print(results_df.head())
    except Exception as e:
        print("Prediction error:", e)
        return render_template("upload.html", error=f"❌ Prediction failed: {e}")

    # Create pie chart
    import io, base64, matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    category_counts = results_df["Predicted_Category"].value_counts()

# Enhanced pie chart with % labels and clean layout
    ax.pie(
    category_counts,
    labels=category_counts.index,
    autopct='%1.1f%%',        # Show percentage
    startangle=140,           # Rotate for better view
    shadow=True,              # Add subtle depth
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)
    ax.set_title("Predicted Category Distribution", fontsize=14, fontweight="bold")
    ax.axis('equal')  # Keeps the pie chart circular


    img = io.BytesIO()
    plt.savefig(img, format="png", bbox_inches="tight")
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()

    return render_template(
        "result.html",
        tables=[results_df.to_html(classes="table table-striped", index=False)],
        plot_url=plot_url
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json() or {}
    description = payload.get("description", "")
    amount = float(payload.get("amount", 0.0))
    time_str = payload.get("time")
    date_str = payload.get("date")

    res = predict_single(description, amount, time_str, date_str)
    return jsonify(res)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

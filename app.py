from flask import Flask, render_template, request
import os
from rag_pipeline import run_rag

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def index():
    answer = ""
    filename = ""

    if request.method == "POST":
        query = request.form["question"]    
        file = request.files["file"]

        filename = file.filename
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        answer = run_rag(query, filepath)

    return render_template("index.html", answer=answer, filename=filename)

if __name__ == "__main__":
    app.run(debug=True)

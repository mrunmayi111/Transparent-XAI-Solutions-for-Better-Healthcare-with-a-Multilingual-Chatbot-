from flask import Flask, render_template, request, jsonify
from medical_term_analyzer import analyze_medical_terms

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index_shaplime.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    text = request.json.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    try:
        results = analyze_medical_terms(text)
        return jsonify({'results': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True) 
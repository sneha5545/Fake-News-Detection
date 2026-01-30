from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import time
import requests

app = Flask(__name__)
# Allow CORS for development/testing with a separate frontend
CORS(app)

def clean_json_string(s):
    """Attempt to find and extract a valid JSON object from a string."""
    s = s.strip()
    try:
        # Find the outermost curly braces
        start_index = s.index('{')
        end_index = s.rindex('}') + 1
        return s[start_index:end_index]
    except ValueError:
        return None

def analyze_news_with_gemini(news_text, image_data=None, mime_type=None):
    """
    Analyzes news text (and optional image) for reliability using the Gemini API.
    
    Args:
        news_text (str): The main text of the news article.
        image_data (str, optional): Base64 encoded image data.
        mime_type (str, optional): The MIME type of the image.
    """
    try:
        # --- MODEL & API SETUP ---
        # IMPORTANT: In a real application, load this securely from an environment variable.
        apiKey = "AIzaSyCJpKEiRA13EMaUk2BWI47ObqqhBcCthUw" # Please insert your Gemini API key here for testing or load it securely.
        apiUrl = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={apiKey}"
        
        # --- PROMPT FOR MULTIMODAL ANALYSIS ---
        prompt = (
            f"Act as a research assistant and analyze the content provided (text and/or image). "
            f"Identify specific 'red flags' and 'green flags' that would indicate its reliability. "
            f"For each flag, **provide a detailed explanation** of why it's a flag, citing evidence from the text/image. "
            f"Red flags could be: a sensational headline, emotional language, no sources, or vague facts. "
            f"Green flags could be: citations to specific sources, neutral tone, verifiable data, or references to reputable organizations. "
            f"Your response MUST be a valid JSON object with two keys: 'red_flags' (a list of detailed strings) and 'green_flags' (a list of detailed strings). "
            f"Here is the news text to analyze: \"{news_text}\""
        )
        
        # --- Construct Chat History/Content Parts ---
        content_parts = []
        if image_data and mime_type:
            # Add the image part if data is provided
            content_parts.append({
                "inlineData": {
                    "mimeType": mime_type,
                    "data": image_data
                }
            })
        
        # Add the text prompt part
        content_parts.append({"text": prompt})

        payload = {
            "contents": [{ "parts": content_parts }],
            "generationConfig": {
                "responseMimeType": "application/json",
            }
        }

        # --- API Call with Exponential Backoff ---
        retries = 5
        for i in range(retries):
            try:
                response = requests.post(
                    apiUrl, 
                    headers={'Content-Type': 'application/json'}, 
                    data=json.dumps(payload)
                )
                response.raise_for_status()
                result = response.json()
                
                if result and 'candidates' in result and result['candidates']:
                    raw_text = result['candidates'][0]['content']['parts'][0]['text']
                    cleaned_text = clean_json_string(raw_text)
                    
                    if not cleaned_text:
                        print("Error: Could not find valid JSON in the response.")
                        return {"error": "Invalid JSON response from API."}
                        
                    data = json.loads(cleaned_text)
                    red_flags = data.get('red_flags', [])
                    green_flags = data.get('green_flags', [])

                    # Simple classification logic: Real if green flags are greater than or equal to red flags
                    if len(green_flags) >= len(red_flags):
                        classification = "REAL"
                    else:
                        classification = "FAKE"
                        
                    analysis = "### **Detailed Analysis**\n\n**Green Flags:**\n- " + "\n- ".join(green_flags) + "\n\n**Red Flags:**\n- " + "\n- ".join(red_flags)
                    
                    return {"classification": classification, "analysis": analysis}
                else:
                    return {"error": "No valid candidates returned from API."}
                    
            except requests.exceptions.HTTPError as http_err:
                 print(f"HTTP error occurred: {http_err} - Response: {response.text}")
                 if i == retries - 1:
                     return {"error": f"Failed after {retries} attempts. Last HTTP error: {http_err}"}
            except (requests.exceptions.RequestException, json.JSONDecodeError, ValueError) as e:
                print(f"API call error on attempt {i+1}: {e}")
                
            if i < retries - 1:
                wait_time = 2 ** i
                time.sleep(wait_time)
            else:
                return {"error": f"Failed to get a valid response from the API after multiple retries. Error: {e}"}
    except Exception as e:
        return {"error": f"An unexpected error occurred: {e}"}

# --- The API route ---
@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    news_text = data.get('news_text', '')
    image_data = data.get('image_data') # base64 string
    mime_type = data.get('mime_type')   # image/png, image/jpeg etc.

    if not news_text and not image_data:
        return jsonify({"error": "Please provide news text or an image to analyze."}), 400
    
    result = analyze_news_with_gemini(news_text, image_data, mime_type)
    return jsonify(result)

if __name__ == '__main__':
    # Running on port 8080 for easy testing
    app.run(debug=True, port=8080)


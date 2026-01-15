# utils/ai_explainer.py
# AI-powered explanation for forecast results

import os
from openai import OpenAI
import numpy as np

def get_forecast_explanation(actual_values: np.ndarray, predicted_values: np.ndarray, 
                            model_name: str, horizon: int) -> str:
    """
    Generate AI explanation for forecast performance using Novita AI
    
    Args:
        actual_values: Recent actual load values
        predicted_values: Predicted load values
        model_name: Name of the forecast model used
        horizon: Forecast horizon (days)
    
    Returns:
        AI-generated explanation text
    """
    api_key = os.getenv('NOVITA_API_KEY', '')
    base_url = os.getenv('NOVITA_BASE_URL', 'https://api.novita.ai/openai')
    model = os.getenv('NOVITA_MODEL', 'meta-llama/llama-4-maverick-17b-128e-instruct-fp8')
    max_tokens = int(os.getenv('AI_MAX_TOKENS', 1024))
    temperature = float(os.getenv('AI_TEMPERATURE', 0.7))
    
    if not api_key:
        return "⚠️ AI API key not configured. Please set NOVITA_API_KEY in .env file."
    
    try:
        # Calculate metrics
        mae = np.mean(np.abs(actual_values - predicted_values))
        mape = np.mean(np.abs((actual_values - predicted_values) / (actual_values + 1e-8))) * 100
        rmse = np.sqrt(np.mean((actual_values - predicted_values) ** 2))
        trend = "increasing" if predicted_values[-1] > predicted_values[0] else "decreasing"
        
        # Create prompt
        prompt = f"""Analyze the following submarine cable load forecast performance and provide insights:

Model Used: {model_name}
Forecast Horizon: {horizon} days

Performance Metrics:
- Mean Absolute Error (MAE): {mae:.2f} MW
- Mean Absolute Percentage Error (MAPE): {mape:.2f}%
- Root Mean Squared Error (RMSE): {rmse:.2f} MW

Recent Actual Load Values (MW): {actual_values.tolist()}
Predicted Load Values (MW): {predicted_values.tolist()}

Forecast Trend: {trend}

Please provide:
1. Brief assessment of forecast accuracy
2. Key factors that might explain the predictions
3. Operational recommendations for the submarine cable system
4. Any anomalies or patterns worth noting

Keep the response concise and actionable for cable operators."""

        client = OpenAI(api_key=api_key, base_url=base_url)
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a submarine cable load forecasting expert. Provide practical insights for cable operators."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        return f"❌ AI explanation error: {str(e)}\n\nPlease check your API configuration in .env file."


def get_model_comparison_explanation(model_results: dict) -> str:
    """
    Generate explanation comparing different forecast models
    
    Args:
        model_results: Dict with model names as keys and predictions as values
    
    Returns:
        AI-generated comparison text
    """
    api_key = os.getenv('NOVITA_API_KEY', '')
    base_url = os.getenv('NOVITA_BASE_URL', 'https://api.novita.ai/openai')
    model = os.getenv('NOVITA_MODEL', 'meta-llama/llama-4-maverick-17b-128e-instruct-fp8')
    max_tokens = int(os.getenv('AI_MAX_TOKENS', 1024))
    temperature = float(os.getenv('AI_TEMPERATURE', 0.7))
    
    if not api_key:
        return "⚠️ AI API key not configured."
    
    try:
        results_text = "\n".join([f"- {name}: {values.tolist()}" for name, values in model_results.items()])
        
        prompt = f"""Compare these submarine cable load forecasts from different models:

{results_text}

Provide:
1. Which models agree/disagree and why
2. Recommended model based on forecast consensus
3. Risk assessment if forecasts diverge significantly
4. Operational guidance for the cable system

Keep it concise and technical."""

        client = OpenAI(api_key=api_key, base_url=base_url)
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a submarine cable load forecasting expert."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        return f"❌ Comparison error: {str(e)}"

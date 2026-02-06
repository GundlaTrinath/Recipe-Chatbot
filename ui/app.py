"""
Streamlit Chat UI for Recipe Chatbot
Provides a conversational interface to interact with the recipe suggestion API
"""

import streamlit as st
import requests
from typing import List, Dict
import time

# API Configuration
API_URL = "http://localhost:8000"
CHAT_ENDPOINT = f"{API_URL}/chat"
HEALTH_ENDPOINT = f"{API_URL}/health"

# Page configuration
st.set_page_config(
    page_title="Recipe Chatbot",
    page_icon="🍳",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .user-message {
        background-color: #E3F2FD;
        padding: 10px 15px;
        border-radius: 15px;
        margin: 5px 0;
        text-align: right;
        color: #000000;
    }
    .bot-message {
        background-color: #F5F5F5;
        padding: 10px 15px;
        border-radius: 15px;
        margin: 5px 0;
        color: #000000;
    }
    .stTextInput > div > div > input {
        border-radius: 20px;
    }
    </style>
""", unsafe_allow_html=True)


def check_api_health() -> bool:
    """Check if API server is running and healthy"""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=2)
        if response.status_code == 200:
            data = response.json()
            return data.get("model_loaded", False)
        return False
    except requests.exceptions.RequestException:
        return False


def get_recipe(ingredients: str) -> str:
    """Send request to API and get recipe suggestion"""
    try:
        response = requests.post(
            CHAT_ENDPOINT,
            json={"ingredients": ingredients},
            timeout=30  # Allow time for model inference
        )
        
        if response.status_code == 200:
            data = response.json()
            return data["recipe"]
        elif response.status_code == 400:
            return "❌ Please provide valid ingredients."
        elif response.status_code == 503:
            return "❌ Model not loaded. Please check if the API server is running."
        else:
            return f"❌ Error: {response.status_code} - {response.text}"
            
    except requests.exceptions.Timeout:
        return "⏱️ Request timed out. The model might be taking too long to respond. Please try again."
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to API server. Please ensure the API is running:\n`uvicorn api.app:app --reload`"
    except Exception as e:
        return f"❌ Error: {str(e)}"


def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "api_status" not in st.session_state:
        st.session_state.api_status = False


def display_chat_history():
    """Display chat history in a conversational format"""
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"""
                <div style="text-align: right;">
                    <div class="user-message">
                        <strong>👤 You:</strong> {message["content"]}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="bot-message">
                    <strong>🤖 RecipeBot:</strong><br>{message["content"]}
                </div>
            """, unsafe_allow_html=True)


def main():
    """Main application"""
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.title("🍳 Recipe Chatbot")
    st.markdown("### AI-Powered Recipe Suggestions")
    st.markdown("Enter ingredients you have, and I'll suggest a recipe!")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This chatbot uses a **fine-tuned FLAN-T5** model to suggest recipes based on ingredients you provide.
        
        **How to use:**
        1. Enter ingredients (e.g., "eggs, onions")
        2. Click "Get Recipe" or press Enter
        3. Receive a recipe suggestion!
        
        **Examples:**
        - eggs, onions
        - chicken, garlic, tomatoes
        - flour, eggs, milk
        - potatoes, cheese
        """)
        
        st.divider()
        
        # API Status
        st.header("🔌 API Status")
        status_placeholder = st.empty()
        
        # Check API health
        api_healthy = check_api_health()
        st.session_state.api_status = api_healthy
        
        if api_healthy:
            status_placeholder.success("✅ Connected")
        else:
            status_placeholder.error("❌ Disconnected")
            st.warning("""
            **API Server Not Running**
            
            Please start the API server:
            ```
            uvicorn api.app:app --reload
            ```
            """)
        
        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Main chat area
    st.divider()
    
    # Display chat history
    if st.session_state.messages:
        display_chat_history()
        st.divider()
    else:
        st.info("💬 Start by entering ingredients below!")
    
    # Input area
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_input(
            "Enter ingredients:",
            placeholder="e.g., eggs, onions",
            key="user_input",
            label_visibility="collapsed"
        )
    
    with col2:
        submit_button = st.button("Get Recipe", type="primary", use_container_width=True)
    
    # Process input
    if submit_button and user_input:
        if not st.session_state.api_status:
            st.error("❌ API server is not running. Please start it first.")
        else:
            # Add user message to chat
            st.session_state.messages.append({
                "role": "user",
                "content": user_input
            })
            
            # Show loading spinner
            with st.spinner("🧑‍🍳 Cooking up a recipe..."):
                # Get recipe from API
                recipe = get_recipe(user_input)
                
                # Add bot response to chat
                st.session_state.messages.append({
                    "role": "bot",
                    "content": recipe
                })
            
            # Rerun to display updated chat
            st.rerun()
    
    # Footer
    st.divider()
    st.markdown("""
        <div style="text-align: center; color: gray; font-size: 12px;">
            Recipe Chatbot v1.0 | Powered by FLAN-T5 | Built with FastAPI & Streamlit
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

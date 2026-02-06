"""
FastAPI Backend for Recipe Chatbot
Loads fine-tuned FLAN-T5 model and provides REST API endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Recipe Chatbot API",
    description="AI-powered recipe suggestion based on ingredients using fine-tuned FLAN-T5",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = "cpu"  # Use CPU


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    ingredients: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "ingredients": "eggs, onions"
            }
        }


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    recipe: str
    ingredients_used: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "recipe": "Here is a recipe for Spanish Omelette.\n\n1. Peel and thinly slice potatoes and onions...",
                "ingredients_used": "eggs, onions"
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    device: str


def load_model():
    """Load the fine-tuned model and tokenizer"""
    global model, tokenizer, device
    
    try:
        model_path = Path(__file__).parent.parent / "trained_model"
        
        if not model_path.exists():
            logger.error(f"Model not found at {model_path}")
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. "
                "Please run 'python model/fine_tune.py' first."
            )
        
        logger.info(f"Loading fine-tuned model from {model_path}...")
        
        # Load fine-tuned model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path))
        model.to(device)
        model.eval()
        
        logger.info(f"✓ Fine-tuned model loaded successfully on {device}")
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


@app.on_event("startup")
async def startup_event():
    """Load model when server starts"""
    logger.info("Starting Recipe Chatbot API...")
    load_model()
    logger.info("API ready to serve requests!")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Recipe Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "chat": "/chat (POST)",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint
    Returns server status and model loading state
    """
    return HealthResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        device=device
    )


def handle_small_talk(user_input: str) -> Optional[str]:
    """Handle greetings and common questions with fixed responses"""
    user_input_lower = user_input.lower().strip()
    
    # Greetings - use word boundaries to avoid matching "hi" in "chilli"
    greetings = ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening']
    # Check if input is exactly a greeting or starts/ends with greeting
    words = user_input_lower.split()
    if any(word in greetings for word in words):
        return "Hello! 👋 I'm your recipe assistant. Tell me what ingredients you have, and I'll suggest delicious recipes!"
    
    # Help/About queries
    help_patterns = ['what can you do', 'help', 'how do you work', 'what are you', 'who are you', 'your features']
    if any(pattern in user_input_lower for pattern in help_patterns):
        return "I can suggest recipes based on your ingredients! Just tell me what you have (like 'chicken, onion, garlic') and I'll give you cooking ideas. 🍳"
    
    # Thank you
    if any(word in user_input_lower for word in ['thank', 'thanks', 'appreciate']):
        return "You're welcome! Happy cooking! 😊"
    
    return None


def handle_unknown_query() -> str:
    """Return a polite redirection for unrecognized queries"""
    return (
        "I'm here to help with cooking 🍳\n\n"
        "Please tell me ingredients like:\n"
        "• chicken, onion, garlic\n"
        "• egg, tomato\n"
        "• paneer, capsicum"
    )


def is_single_ingredient(user_input: str) -> bool:
    """Check if input is likely a single ingredient"""
    # Common ingredients list
    common_ingredients = [
        'egg', 'eggs', 'chicken', 'beef', 'pork', 'fish', 'shrimp', 'prawn',
        'onion', 'onions', 'tomato', 'tomatoes', 'potato', 'potatoes',
        'garlic', 'ginger', 'chilli', 'chili', 'pepper', 'capsicum',
        'carrot', 'cabbage', 'spinach', 'paneer', 'cheese', 'butter',
        'rice', 'pasta', 'noodles', 'bread', 'flour', 'milk', 'cream',
        'mushroom', 'mushrooms', 'corn', 'beans', 'lentils', 'dal',
        'oil', 'salt', 'sugar', 'vinegar', 'soy sauce', 'tofu'
    ]
    
    # Check if it's a short input (1-2 words) and matches common ingredients
    words = user_input.lower().strip().split()
    if len(words) <= 2:
        input_lower = user_input.lower().strip()
        return any(ingredient in input_lower for ingredient in common_ingredients)
    
    return False


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Main chat endpoint for recipe suggestions
    
    Uses simple rule-based routing to:
    - Handle greetings and small talk
    - Recognize recipe queries (commas or cooking keywords)
    - Redirect unrecognized queries
    
    Example:
        POST /chat
        {
            "ingredients": "eggs, onions"
        }
    """
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Clean input
        user_input = request.ingredients.strip()
        if not user_input:
            raise HTTPException(
                status_code=400,
                detail="Input cannot be empty"
            )
        
        user_input_lower = user_input.lower()
        
        # Check for small talk (greetings, help, etc.)
        small_talk_response = handle_small_talk(user_input)
        if small_talk_response:
            logger.info(f"Small talk detected: {user_input}")
            return ChatResponse(
                recipe=small_talk_response,
                ingredients_used=user_input
            )
        
        # Check if it's a recipe query FIRST (before single ingredient check)
        # Heuristics: contains comma (ingredient list) OR recipe/cooking keywords
        is_recipe_query = (
            ',' in user_input or
            any(keyword in user_input_lower for keyword in ['recipe', 'cook', 'make', 'prepare', 'ingredient'])
        )
        
        # Check if it's a single ingredient (only if NOT a recipe query)
        if not is_recipe_query and is_single_ingredient(user_input):
            logger.info(f"Single ingredient detected: {user_input}")
            return ChatResponse(
                recipe=(
                    f"I can help with {user_input}! 🍳\n\n"
                    f"For better recipe suggestions, please add more ingredients.\n\n"
                    f"For example:\n"
                    f"• {user_input}, onion, garlic\n"
                    f"• {user_input}, tomato, spices\n"
                    f"• {user_input}, vegetables, rice\n\n"
                    f"Or I can suggest a simple recipe with just {user_input}. Type '{user_input} recipe' to try!"
                ),
                ingredients_used=user_input
            )
        
        if not is_recipe_query:
            # Unknown query - politely redirect
            logger.info(f"Unknown query: {user_input}")
            return ChatResponse(
                recipe=handle_unknown_query(),
                ingredients_used=user_input
            )
        
        # Recipe query - use fine-tuned model
        logger.info(f"Recipe query detected: {user_input}")
        
        # FIX 1: Structured prompt for better formatted output
        input_text = (
            f"You are a cooking assistant.\n"
            f"Suggest a clear recipe using only these ingredients: {user_input}.\n\n"
            f"Format the answer exactly like this:\n\n"
            f"Recipe Name:\n"
            f"Steps:\n"
            f"1.\n"
            f"2.\n"
            f"3.\n"
            f"4."
        )
        
        # Tokenize input
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            max_length=256,
            truncation=True
        ).to(device)
        
        # Generate response
        # FIX 2: Tighter generation parameters for better quality
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=220,
                num_beams=4,
                do_sample=False,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                early_stopping=True
            )
        
        # Decode response
        recipe = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # FIX 3: Output cleaner - ensure steps are numbered
        recipe = recipe.strip()
        if "1." not in recipe:
            recipe = (
                "Recipe:\n"
                "Steps:\n"
                f"1. {recipe}"
            )
        
        # FIX 4: Ingredient guardrail - remove hallucinated ingredients
        allowed_ingredients = set(user_input.lower().replace(",", "").split())
        hallucinated_ingredients = ["beef", "cheese", "tomato", "rice", "potato", "carrot", "peas", "corn"]
        
        lines = recipe.split("\n")
        filtered_lines = []
        
        for line in lines:
            # Keep the line unless it mentions hallucinated ingredients not in user input
            should_keep = True
            for hallucinated in hallucinated_ingredients:
                if hallucinated in line.lower() and hallucinated not in allowed_ingredients:
                    should_keep = False
                    break
            if should_keep:
                filtered_lines.append(line)
        
        recipe = "\n".join(filtered_lines)
        
        logger.info(f"Generated recipe: {recipe[:100]}...")
        
        return ChatResponse(
            recipe=recipe,
            ingredients_used=user_input
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing request: {str(e)}"
        )


@app.post("/chat/simple", tags=["Chat"])
async def chat_simple(request: ChatRequest):
    """
    Simplified chat endpoint that returns just the recipe text
    Useful for quick testing
    """
    response = await chat(request)
    return {"recipe": response.recipe}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

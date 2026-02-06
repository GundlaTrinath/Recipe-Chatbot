"""
Data Preprocessing Script for Recipe Chatbot
Converts raw recipe data into instruction-formatted training examples for FLAN-T5
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple

# Set random seed for reproducibility
random.seed(42)


def load_recipes(json_path: str) -> List[Dict]:
    """Load recipes from JSON file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        recipes = json.load(f)
    print(f"Loaded {len(recipes)} recipes from {json_path}")
    return recipes


def format_recipe_output(recipe: Dict) -> str:
    """Format recipe as conversational output"""
    # More conversational format - just recipe name and instructions
    # Don't repeat ingredients since user already provided them
    output = f"Here is a recipe for {recipe['recipe_name']}.\n\n"
    output += f"{recipe['instructions']}"
    return output


def create_training_examples(recipes: List[Dict]) -> List[Dict]:
    """
    Create multiple training examples from each recipe using data augmentation
    Each recipe generates 3-4 examples with different prompt variations
    """
    training_examples = []
    
    # Different prompt templates for variety
    prompt_templates = [
        "Suggest a recipe using these ingredients: {ingredients}",
        "What can I cook with {ingredients}?",
        "Create a recipe using: {ingredients}",
        "Recipe idea for: {ingredients}",
        "Give me a recipe with {ingredients}",
        "How do I make something with {ingredients}?"
    ]
    
    for recipe in recipes:
        recipe_output = format_recipe_output(recipe)
        ingredients = recipe['ingredients']
        
        # Create examples with different numbers of ingredients mentioned
        # Use random sampling to avoid bias toward first ingredients
        
        # Full ingredient list (up to 5 ingredients)
        num_full = min(len(ingredients), 5)
        full_ingredients_list = random.sample(ingredients, num_full)
        full_ingredients = ", ".join(full_ingredients_list)
        
        # Partial ingredients (2-3 ingredients randomly selected)
        if len(ingredients) >= 2:
            num_partial_2 = min(len(ingredients), 2)
            partial_list_2 = random.sample(ingredients, num_partial_2)
            partial_ingredients_2 = ", ".join(partial_list_2)
        else:
            partial_ingredients_2 = ingredients[0]
        
        if len(ingredients) >= 3:
            num_partial_3 = min(len(ingredients), 3)
            partial_list_3 = random.sample(ingredients, num_partial_3)
            partial_ingredients_3 = ", ".join(partial_list_3)
        else:
            partial_ingredients_3 = ", ".join(ingredients)
        
        # Single random ingredient
        single_ingredient = random.choice(ingredients)
        
        # Generate multiple examples per recipe
        ingredient_variations = [
            full_ingredients,
            partial_ingredients_2,
            partial_ingredients_3,
            single_ingredient
        ]
        
        # Create 4 examples per recipe (one for each ingredient variation)
        for i, ingredients_str in enumerate(ingredient_variations):
            # Use different prompt template for each variation
            prompt_template = prompt_templates[i % len(prompt_templates)]
            input_text = prompt_template.format(ingredients=ingredients_str)
            
            training_examples.append({
                "input": input_text,
                "output": recipe_output
            })
    
    print(f"Created {len(training_examples)} training examples from {len(recipes)} recipes")
    return training_examples


def split_train_val(examples: List[Dict], val_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
    """Split data into training and validation sets"""
    # Shuffle examples
    shuffled = examples.copy()
    random.shuffle(shuffled)
    
    # Calculate split point
    val_size = int(len(shuffled) * val_ratio)
    
    val_data = shuffled[:val_size]
    train_data = shuffled[val_size:]
    
    print(f"Split data: {len(train_data)} training, {len(val_data)} validation")
    return train_data, val_data


def save_jsonl(data: List[Dict], output_path: str):
    """Save data in JSONL format (one JSON object per line)"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in data:
            json.dump(example, f, ensure_ascii=False)
            f.write('\n')
    print(f"Saved {len(data)} examples to {output_path}")


def main():
    """Main preprocessing pipeline"""
    print("=" * 60)
    print("Recipe Data Preprocessing")
    print("=" * 60)
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    recipes_path = base_dir / "data" / "recipes.json"
    train_path = base_dir / "data" / "train.jsonl"
    val_path = base_dir / "data" / "val.jsonl"
    
    # Load recipes
    print("\n[1/4] Loading recipes...")
    recipes = load_recipes(str(recipes_path))
    
    # Create training examples with augmentation
    print("\n[2/4] Creating training examples...")
    training_examples = create_training_examples(recipes)
    
    # Split into train and validation
    print("\n[3/4] Splitting data...")
    train_data, val_data = split_train_val(training_examples, val_ratio=0.2)
    
    # Save to JSONL files
    print("\n[4/4] Saving preprocessed data...")
    save_jsonl(train_data, str(train_path))
    save_jsonl(val_data, str(val_path))
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)
    print(f"Total recipes: {len(recipes)}")
    print(f"Total training examples: {len(training_examples)}")
    print(f"Training set: {len(train_data)} examples")
    print(f"Validation set: {len(val_data)} examples")
    print(f"\nOutput files:")
    print(f"  - {train_path}")
    print(f"  - {val_path}")
    print("\nNext step: Run 'python model/fine_tune.py' to train the model")
    print("=" * 60)


if __name__ == "__main__":
    main()

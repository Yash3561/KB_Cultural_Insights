import os
import json
from dotenv import load_dotenv
import google.generativeai as genai
import textwrap

# --- 1. SECURELY LOAD THE API KEY from .env file ---
load_dotenv() 
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY not found. Please create a .env file and add your key.")
    exit()

genai.configure(api_key=GEMINI_API_KEY)

# --- 2. LOAD THE KNOWLEDGE BASE ---
def load_knowledge_base(filepath="v1_30.json"):
    """Loads the cultural considerations knowledge base from a JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Knowledge Base file not found at {filepath}")
        return None

# --- 3. RETRIEVE RELEVANT CONTEXT (The "R" in RAG) ---
def retrieve_context(knowledge_base, cultural_tags):
    """Retrieves snippets from the KB that match the provided cultural tags."""
    retrieved_snippets = []
    # Normalize input tags to be case-insensitive and stripped of whitespace
    normalized_tags = [tag.strip().lower() for tag in cultural_tags]
    
    for entry in knowledge_base.get("entries", []):
        # Normalize KB tags for comparison
        kb_tag_normalized = entry.get("cultural_context_tag", "").strip().lower()
        if kb_tag_normalized in normalized_tags:
            retrieved_snippets.append(entry.get("consideration_snippet"))
    
    if not retrieved_snippets:
        return "No specific context found in the knowledge base for the given tags."
        
    return "\n\n".join(retrieved_snippets)

# --- 4. GENERATION FUNCTIONS (Standard vs. RAG) ---

def generate_standard_insight(session_summary):
    """Generates an insight using ONLY the session summary (Non-RAG)."""
    model = genai.GenerativeModel('gemini-1.5-flash-latest') # Using the efficient Flash model
    prompt = f"""
    You are an AI clinical assistant. Based on the following session summary, provide a brief (2-3 sentences) "Cultural Consideration" for the therapist to keep in mind.

    **SESSION SUMMARY:**
    {session_summary}
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred with the API call: {e}"

def generate_rag_insight(trusted_context, session_summary):
    """Generates an insight using the trusted context and session summary (RAG)."""
    model = genai.GenerativeModel('gemini-1.5-flash-latest') # Using the efficient Flash model
    prompt = f"""
    You are an expert AI clinical assistant. Your task is to provide a culturally attuned insight based on a session summary and some trusted context from an internal knowledge base.

    **CRITICAL DIRECTIVE:** Base your analysis PRIMARILY on the "TRUSTED CONTEXT" provided below. Use the session summary to apply that context.

    ---
    **TRUSTED CONTEXT FROM KNOWLEDGE BASE:**
    {trusted_context}
    ---
    **SESSION SUMMARY:**
    {session_summary}
    ---

    **YOUR TASK:**
    Based on the trusted context and the session summary, generate a brief (2-3 sentences) "Cultural Consideration" for the therapist to keep in mind. The consideration should be a hypothesis or a question for further exploration, not a definitive statement.
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred with the API call: {e}"

# --- MAIN INTERACTIVE LOOP ---
if __name__ == "__main__":
    print("--- Cymbiose Interactive RAG Demo ---")
    print("Type 'quit' at any time to exit.")

    kb = load_knowledge_base()
    if not kb:
        exit()

    while True:
        print("\n--- NEW DEMO ---")
        session_summary = input("Paste the session summary here:\n> ")
        if session_summary.lower() == 'quit':
            break

        tags_input = input("Enter relevant cultural tags (comma-separated, e.g., Collectivistic, High-Context Communication):\n> ")
        if tags_input.lower() == 'quit':
            break
        
        cultural_tags = [tag.strip() for tag in tags_input.split(',')]

        print("\n[INFO] Retrieving context from your Knowledge Base...")
        retrieved_knowledge = retrieve_context(kb, cultural_tags)
        
        print("\n[INFO] Running two API calls to compare Standard vs. RAG generation...")
        
        # --- Standard (Non-RAG) Call ---
        standard_output = generate_standard_insight(session_summary)
        
        # --- RAG-Powered Call ---
        rag_output = generate_rag_insight(retrieved_knowledge, session_summary)

        print("\n\n" + "="*80)
        print("                           RESULTS SHOWCASE                           ")
        print("="*80)

        print("\n\n--- 👎 STANDARD (NON-RAG) OUTPUT ---")
        print("(This is what a generic LLM generates with no help from our Knowledge Base)")
        print("----------------------------------------------------------------------")
        print(textwrap.fill(standard_output, width=80))
        
        print("\n\n--- ✨ RAG-POWERED OUTPUT (USING YOUR KB) ---")
        print("(This is the smarter, more nuanced output grounded in our trusted data)")
        print("----------------------------------------------------------------------")
        print(textwrap.fill(rag_output, width=80))
        print("="*80)
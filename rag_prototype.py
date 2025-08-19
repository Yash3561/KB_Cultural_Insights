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
        with open(filepath, 'r', encoding='utf-8') as f: # Added encoding for broader compatibility
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Knowledge Base file not found at {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {filepath}")
        return None

# --- 3. RETRIEVE RELEVANT CONTEXT (The "R" in RAG) ---
def retrieve_context(knowledge_base, cultural_tags):
    """Retrieves snippets from the KB that match the provided cultural tags."""
    retrieved_snippets = []
    for entry in knowledge_base.get("entries", []):
        if entry.get("cultural_context_tag") in cultural_tags:
            retrieved_snippets.append(entry.get("consideration_snippet"))
    
    if not retrieved_snippets:
        return "No specific context found in the knowledge base for the given tags."
        
    return "\n\n".join(retrieved_snippets)

# --- 4. AUGMENT & GENERATE (The "AG" in RAG) ---
def generate_culturally_informed_insight(trusted_context, session_summary):
    """Generates an insight by sending the trusted context and session summary to the LLM."""
    
    model = genai.GenerativeModel('gemini-2.0-flash')

    prompt = f"""
    You are an expert AI clinical assistant for a therapist. Your task is to provide a culturally attuned insight based on a session summary and some trusted context from our internal knowledge base.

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

# --- MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    print("--- Starting Cymbiose RAG Prototype (Professional Setup) ---")

    kb = load_knowledge_base()
    if not kb:
        exit()

    # --- DEFINE OUR TEST CASE ---
    cultural_query_tags = ["Collectivistic", "Respect for Elders"]
    session_summary_text = "The client, a young adult named Maria, is struggling with her career choice. She feels immense pressure from her parents, who expect her to join the family business, but she has a passion for digital art. She reports feeling guilty and is hesitant to directly tell her parents 'no' out of fear of disrespecting them."

    print(f"\n[INFO] Simulating a query for cultural tags: {cultural_query_tags}")
    
    retrieved_knowledge = retrieve_context(kb, cultural_query_tags)
    
    print("\n[INFO] Retrieved the following context from our JSON Knowledge Base:")
    print("----------------------------------------------------------------------")
    print(textwrap.fill(retrieved_knowledge, width=80))
    print("----------------------------------------------------------------------")

    print("\n[INFO] Sending augmented prompt to Gemini API...")
    final_insight = generate_culturally_informed_insight(retrieved_knowledge, session_summary_text)

    print("\n[SUCCESS] AI-Generated Cultural Consideration:")
    print("======================================================================")
    print(textwrap.fill(final_insight, width=80))
    print("======================================================================")
    print("\n--- Prototype execution finished ---")
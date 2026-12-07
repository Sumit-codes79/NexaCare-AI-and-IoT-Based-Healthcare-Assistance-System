from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from backend.agent.state import AgentState
from backend.core.config import settings
from backend.agent.tools.hospital_locator import hospital_locator
from backend.agent.tools.pharmacy_locator import pharmacy_locator
import logging

logger = logging.getLogger(__name__)

# Define the tools the agent can use
tools = [hospital_locator, pharmacy_locator]

try:
    # Initialize the LLM and bind the tools to it
    llm = ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=0,
        api_key=settings.GROQ_API_KEY
    )
    llm_with_tools = llm.bind_tools(tools)
except Exception as e:
    logger.warning(f"Failed to initialize Groq client: {e}")
    llm_with_tools = None

def chatbot_node(state: AgentState) -> dict:
    """
    The reasoning engine. Looks at the state (vitals, OCR, RAG context, and chat history)
    and either answers the user or calls a tool.
    """
    if not llm_with_tools:
        return {"messages": [SystemMessage(content="LLM is not configured properly.")]}
        
    # We only want to inject the context on the FIRST turn of a new conversation
    # to save tokens. But for simplicity, we'll build a rich system prompt here.
    
    ml_prediction = state.get("ml_prediction")
    retrieved_context = state.get("retrieved_context", [])
    symptoms = state.get("symptoms_text", "")
    ocr_text = state.get("ocr_text", "")
    user_location = state.get("user_location", "Unknown Location")
    
    patient_profile = state.get("patient_profile", {})
    visit_history = state.get("visit_history", [])
    
    context_str = "\n".join(retrieved_context) if retrieved_context else "No specific guidelines retrieved."
    if isinstance(ml_prediction, dict):
        triage_info = f"Level: {ml_prediction.get('triage_label', 'Unknown')} (Probability: {ml_prediction.get('probability', 'N/A')}%)"
    elif ml_prediction:
        triage_info = f"Level: {ml_prediction.triage_label} (Probability: {ml_prediction.probability}%)"
    else:
        triage_info = "Not provided"
    
    # Format Patient Profile
    profile_str = "No profile available."
    if patient_profile:
        profile_str = f"Name: {patient_profile.get('name', 'Unknown')}, Age: {patient_profile.get('age', 'Unknown')}, Gender: {patient_profile.get('gender', 'Unknown')}\nChronic Conditions: {patient_profile.get('chronic_conditions', 'None')}"
        
    # Format Visit History
    history_str = "No past visits found."
    if visit_history:
        history_str = ""
        for visit in visit_history[-3:]: # Get last 3 visits
            history_str += f"- [Date: {visit.get('timestamp')}] Symptoms: {visit.get('symptoms')}, Triage: {visit.get('triage_label')}\n"

    is_follow_up = state.get("vitals") is None

    if is_follow_up:
        mode_instructions = f"""
**Chat Mode (Conversational Follow-Up):**
- Respond like a helpful, empathetic clinical assistant in a live chatbox — warm, natural, and direct.
- **Keep it SHORT**: 2 to 4 concise sentences (or at most 3 brief bullets, max ~70 words total).
- **NEVER use Markdown tables (`| ... |`)**, multi-section essays, or repeat the whole triage report.
- Ground your answer in the patient's profile, chronic conditions, vitals, OCR text, and clinical guidelines above.
- Only call `hospital_locator` or `pharmacy_locator` if the user explicitly asks for nearby hospitals, pharmacies, or where to buy medicine AND `{user_location}` is a real location (not "Unknown" or "Unknown Location").
- Do not invent medical facts; remind them gently to confirm medication changes with a doctor when relevant.
"""
    else:
        mode_instructions = f"""
**Initial Clinical Assessment Mode:**
1. Tools (`hospital_locator`, `pharmacy_locator`):
   - If `{user_location}` is a real location (NOT "Unknown" or "Unknown Location"), **ALWAYS call BOTH `hospital_locator` AND `pharmacy_locator`** (use any medication from OCR text, or a relevant general medication like `"Paracetamol"` or `"Aspirin"` if none is specified).
   - If `{user_location}` is "Unknown" or "Unknown Location", do NOT call location tools unless a city/area is mentioned.
   - When you call these tools, include their results under `🏥 Nearest Hospitals` and `💊 Nearest Pharmacies`.
2. Format your clinical summary cleanly and concisely for easy scanning (**NO Markdown tables**):
   - **Clinical Impression:** 1-2 short sentences tying together symptoms, vitals, ML triage level, and chronic conditions.
   - **Recommended Next Steps:** 2-3 crisp, practical bullet points.
   - **Warning Signs:** 2 brief red-flag symptoms that require immediate emergency care.
3. Always ground reasoning in the retrieved clinical guidelines. If triage is emergent, strongly advise immediate ER care.
4. Keep the clinical summary crisp (~100-140 words max before hospital/pharmacy lists) — the user can chat for follow-ups.
"""

    system_prompt = f"""
You are NexaCare, an advanced clinical decision-support assistant.

### Patient Details:
{profile_str}

### Current Visit:
- Symptoms / Query: {symptoms}
- Location: {user_location}
- Scanned Document Text: {ocr_text if ocr_text else "None"}

### Past Visit History:
{history_str}

### ML Triage Prediction:
{triage_info}

### Clinical Guidelines Context:
{context_str}

{mode_instructions}
"""

    # We inject the SystemMessage at the start of the message history
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    
    # Run the LLM
    try:
        response = llm_with_tools.invoke(messages)
        # LangGraph expects a dictionary with the state updates. 
        # The 'messages' reducer will append this response to the state.
        return {"messages": [response]}
    except Exception as e:
        logger.error(f"Error during LLM reasoning: {e}")
        return {"messages": [AIMessage(content=f"Error generating response: {e}")]}
